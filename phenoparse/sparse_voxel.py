"""Sparse voxel convolutions in plain PyTorch (no spconv / MinkowskiEngine).

Occupied voxels are rows of a feature matrix with integer coordinates
(batch, x, y, z). Neighbours are found by hashing coordinates to one int64 key
and binary-searching the sorted keys, so every operation is a gather, a matmul
and a scatter (``index_select`` / ``index_add``, whose backward passes are
fast, unlike advanced indexing's):

* ``SubMConv``: submanifold 3x3x3 convolution (outputs only at occupied voxels,
  as in Graham et al.'s submanifold sparse convolution);
* ``Down``: 2x2x2 stride-2 convolution onto the occupied coarse voxels;
* ``Up``: its transpose, back onto the fine voxels;
* ``SparseUNet``: a residual U-Net over those levels.

Slower than CUDA libraries, but exact (see ``test_sparse_voxel.py``, which
checks the convolutions against dense ``conv3d``) and portable.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

BITS = 16                                   # per-axis coordinate range: 0 .. 65535


def _grid(lo: int, hi: int) -> torch.Tensor:
    axis = torch.arange(lo, hi)
    return torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3)


NEIGHBOURS = _grid(-1, 2)                   # 27 offsets of a 3x3x3 kernel
CHILDREN = _grid(0, 2)                      # 8 children of a coarse voxel


def keys(coords: torch.Tensor) -> torch.Tensor:
    """One int64 per (batch, x, y, z); x, y, z must lie in [0, 2**BITS)."""
    return (((coords[:, 0] << BITS) | coords[:, 1]) << BITS | coords[:, 2]) << BITS | coords[:, 3]


class Level:
    """The occupied voxels at one resolution, sorted by key, with their neighbour table."""

    def __init__(self, coords: torch.Tensor):
        self.coords = coords                                   # (M, 4) long, sorted by key
        self.keys = keys(coords)
        self._neighbours = None

    def __len__(self) -> int:
        return len(self.coords)

    def find(self, coords: torch.Tensor) -> torch.Tensor:
        """Row of each coordinate at this level, or -1."""
        inside = ((coords[:, 1:] >= 0) & (coords[:, 1:] < (1 << BITS))).all(1)
        query = keys(coords.clamp(min=0))
        pos = torch.searchsorted(self.keys, query).clamp(max=len(self) - 1)
        return torch.where(inside & (self.keys[pos] == query), pos, torch.full_like(pos, -1))

    def neighbours(self) -> torch.Tensor:
        """(M, 27) rows of each voxel's 3x3x3 neighbours (-1 where empty)."""
        if self._neighbours is None:
            offsets = NEIGHBOURS.to(self.coords.device)
            shifted = self.coords[:, None].repeat(1, 27, 1)
            shifted[..., 1:] += offsets
            self._neighbours = self.find(shifted.reshape(-1, 4)).reshape(len(self), 27)
        return self._neighbours

    def coarser(self) -> tuple["Level", torch.Tensor, torch.Tensor]:
        """The parent level, each voxel's parent row and its child slot (0-7)."""
        parent = self.coords.clone()
        parent[:, 1:] = parent[:, 1:] >> 1
        unique, inverse = torch.unique(keys(parent), sorted=True, return_inverse=True)
        coords = torch.zeros(len(unique), 4, dtype=torch.long, device=parent.device)
        coords[inverse] = parent
        child = self.coords[:, 1:] & 1
        return Level(coords), inverse, child[:, 0] * 4 + child[:, 1] * 2 + child[:, 2]


def voxelize(xyz: torch.Tensor, size: float) -> tuple[Level, torch.Tensor]:
    """(B, N, 3) points to the occupied voxels of each cloud and each point's voxel row.

    Each cloud is shifted to its own minimum corner (plus one voxel of margin).
    """
    b, n, _ = xyz.shape
    grid = torch.floor((xyz - xyz.amin(1, keepdim=True)) / size).long() + 1
    batch = torch.arange(b, device=xyz.device).repeat_interleave(n)
    coords = torch.cat([batch[:, None], grid.reshape(-1, 3)], 1)
    unique, inverse = torch.unique(keys(coords), sorted=True, return_inverse=True)
    voxels = torch.zeros(len(unique), 4, dtype=torch.long, device=xyz.device)
    voxels[inverse] = coords
    return Level(voxels), inverse


def fourier(xyz: torch.Tensor, octaves: int = 6, base: float = .5) -> torch.Tensor:
    """3-D Fourier features of metric coordinates: base .. base * 2**(octaves-1) cycles per metre."""
    freq = base * 2. ** torch.arange(octaves, device=xyz.device, dtype=xyz.dtype)
    angle = 2 * math.pi * xyz[..., None] * freq                   # (..., 3, F)
    return torch.cat([angle.sin(), angle.cos()], -1).flatten(-2)  # (..., 6F)


def scatter_mean(values: torch.Tensor, index: torch.Tensor, rows: int) -> torch.Tensor:
    total = values.new_zeros(rows, values.shape[1]).index_add(0, index, values)
    count = values.new_zeros(rows).index_add_(0, index, torch.ones_like(index, dtype=values.dtype))
    return total / count.clamp(min=1)[:, None]


class SubMConv(nn.Module):
    """3x3x3 submanifold convolution; weight laid out as (27 * cin, cout)."""

    def __init__(self, cin: int, cout: int, bias: bool = False):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(27 * cin, cout) / (27 * cin) ** .5)
        self.bias = nn.Parameter(torch.zeros(cout)) if bias else None

    def forward(self, feats: torch.Tensor, level: Level) -> torch.Tensor:
        padded = torch.cat([feats, feats.new_zeros(1, feats.shape[1])])
        index = level.neighbours().clone()
        index[index < 0] = len(feats)
        out = padded.index_select(0, index.reshape(-1)).reshape(len(feats), -1) @ self.weight
        return out if self.bias is None else out + self.bias


class Down(nn.Module):
    """2x2x2 stride-2 convolution onto the parent level."""

    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(8, cin, cout) / (8 * cin) ** .5)

    def forward(self, feats, parent_rows: torch.Tensor, slot: torch.Tensor, parents: int):
        cin, cout = self.weight.shape[1:]
        every = (feats @ self.weight.permute(1, 0, 2).reshape(cin, 8 * cout)).view(-1, 8, cout)
        per_child = every.reshape(-1, cout).index_select(
            0, torch.arange(len(feats), device=feats.device) * 8 + slot)
        return per_child.new_zeros(parents, cout).index_add_(0, parent_rows, per_child)


class Up(nn.Module):
    """Transpose of ``Down``: each fine voxel reads its parent through its slot's weight."""

    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(8, cin, cout) / cin ** .5)

    def forward(self, coarse, parent_rows: torch.Tensor, slot: torch.Tensor):
        cin, cout = self.weight.shape[1:]
        every = (coarse @ self.weight.permute(1, 0, 2).reshape(cin, 8 * cout)).view(-1, 8, cout)
        return every.reshape(-1, cout).index_select(0, parent_rows * 8 + slot)


class Block(nn.Module):
    """Two submanifold convolutions with batch norm, GELU and a residual."""

    def __init__(self, width: int):
        super().__init__()
        self.c1, self.c2 = SubMConv(width, width), SubMConv(width, width)
        self.n1, self.n2 = nn.BatchNorm1d(width), nn.BatchNorm1d(width)
        self.act = nn.GELU()

    def forward(self, x, level):
        y = self.act(self.n1(self.c1(x, level)))
        return self.act(x + self.n2(self.c2(y, level)))


class SparseUNet(nn.Module):
    """Residual sparse U-Net; returns fine-level features and the coarsest level's."""

    def __init__(self, cin: int, widths=(32, 64, 96, 128, 160)):
        super().__init__()
        self.stem = SubMConv(cin, widths[0], bias=True)
        self.enc = nn.ModuleList([Block(w) for w in widths])
        self.down = nn.ModuleList([Down(a, b) for a, b in zip(widths[:-1], widths[1:])])
        self.down_norm = nn.ModuleList([nn.BatchNorm1d(b) for b in widths[1:]])
        self.up = nn.ModuleList([Up(b, a) for a, b in zip(widths[:-1], widths[1:])])
        self.merge = nn.ModuleList([nn.Linear(2 * a, a) for a in widths[:-1]])
        self.dec = nn.ModuleList([Block(a) for a in widths[:-1]])
        self.act = nn.GELU()
        self.out_width = widths[0]

    def forward(self, feats: torch.Tensor, level: Level):
        levels, links, skips = [level], [], []
        x = self.act(self.stem(feats, level))
        for depth, block in enumerate(self.enc):
            x = block(x, levels[-1])
            if depth == len(self.down):
                break
            skips.append(x)
            parent, rows, slot = levels[-1].coarser()
            links.append((rows, slot))
            x = self.act(self.down_norm[depth](self.down[depth](x, rows, slot, len(parent))))
            levels.append(parent)
        coarsest = (x, levels[-1])
        for depth in reversed(range(len(self.down))):
            rows, slot = links[depth]
            x = self.up[depth](x, rows, slot)
            x = self.act(self.merge[depth](torch.cat([x, skips[depth]], 1)))
            x = self.dec[depth](x, levels[depth])
        return x, coarsest
