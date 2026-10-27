"""Milestone 1: descriptor regression with oracle per-leaf segmentation.

The point of this stage is not the architecture -- it is to prove the data path,
target encoding and loss weighting in isolation, against a benchmark that already
exists. If it cannot reach the Phase 0 floor with segmentation handed to it, the
fault is plumbing, not modelling, and that is worth knowing in a day rather than a
week.

Structure is chosen so nothing is thrown away at milestone 2: the encoder and the
per-leaf heads stay, and only the pooling changes. Here leaf features come from
masked pooling over oracle labels; there they will come from learned queries
cross-attending to the same encoder features.

Feature parity with the floor is deliberate. The Phase 0 regressor saw leaf index,
canopy position and leaf count alongside its geometry, so the model gets them too
-- otherwise the comparison flatters whichever side has more information.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

N_PARAM = 9          # 4 scalars + (sin, cos) azimuth + 2 secondary + insertion height
import os as _os
# Overridable so the leaf-slot count can be raised without editing a
# constant mid-session; model.py and precompute.py must always agree,
# which is why both read the same variable.
MAX_LEAVES = int(_os.environ.get("PHENO_MAX_LEAVES", 24))
SCALAR_COLS = [0, 1, 2, 3, 6, 7, 8]
AZ_COLS = [4, 5]


def mlp(*dims, out_act=True):
    layers = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if out_act or i < len(dims) - 2:
            layers += [nn.LayerNorm(dims[i + 1]), nn.GELU()]
    return nn.Sequential(*layers)


class PointEncoder(nn.Module):
    """Per-point features with global context, PointNet-style.

    Deliberately simple. If milestone 1 falls short specifically on leafTwist --
    the parameter that needs fine local geometry -- that is evidence the encoder
    needs neighbourhood aggregation, which is a finding about the architecture
    rather than a bug.
    """

    def __init__(self, width=256):
        super().__init__()
        self.stem = mlp(6, 64, 128)
        self.mix = mlp(128 + 128, width, width)
        self.width = width

    def forward(self, xyz, centred):
        # centred = xyz minus its own leaf centroid, i.e. local structure, which is
        # what grouping would supply in a hierarchical encoder
        h = self.stem(torch.cat([xyz, centred], dim=-1))     # (B,P,128)
        g = h.max(dim=1, keepdim=True).values                 # (B,1,128)
        return self.mix(torch.cat([h, g.expand_as(h)], dim=-1))


def _morton_order(xyz, bits=16):
    """Return a deterministic spatial ordering for each point cloud.

    Interleaving quantised x/y/z bits gives a Z-order curve: nearby points are
    usually nearby in the resulting sequence.  Sorting is intentionally outside
    autograd because coordinates are observations, not learned parameters.
    """
    with torch.no_grad():
        lo = xyz.amin(dim=1, keepdim=True)
        span = (xyz.amax(dim=1, keepdim=True) - lo).clamp(min=1e-6)
        q = ((xyz - lo) / span * ((1 << bits) - 1)).round().long()
        code = torch.zeros(q.shape[:-1], dtype=torch.long, device=xyz.device)
        for bit in range(bits):
            code |= ((q[..., 0] >> bit) & 1) << (3 * bit)
            code |= ((q[..., 1] >> bit) & 1) << (3 * bit + 1)
            code |= ((q[..., 2] >> bit) & 1) << (3 * bit + 2)
        return code.argsort(dim=1)


class SerializedLocalBlock(nn.Module):
    """Residual local mixing along a spatially ordered point sequence."""

    def __init__(self, width, kernel=9, dilation=1):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        pad = dilation * (kernel // 2)
        self.local = nn.Conv1d(width, width, kernel, padding=pad,
                               dilation=dilation, groups=width)
        self.channel = nn.Linear(width, width)

    def forward(self, x, order):
        idx = order.unsqueeze(-1).expand(-1, -1, x.shape[-1])
        y = torch.gather(self.norm(x), 1, idx)
        y = self.local(y.transpose(1, 2)).transpose(1, 2)
        y = self.channel(F.gelu(y))
        restored = torch.empty_like(y).scatter_(1, idx, y)
        return x + restored


class SerializedPointEncoder(nn.Module):
    """Point encoder with efficient learned local-neighbourhood aggregation.

    The Morton ordering turns an unordered cloud into a locality-preserving
    sequence.  Dilations 1, 2, 4 and 8 expand the receptive field while keeping
    memory linear in point count.  Width 256 plus these four blocks closely
    matches the parameter count of the width-384 PointNet v6 baseline.
    """

    def __init__(self, width=256, dilations=(1, 2, 4, 8)):
        super().__init__()
        self.stem = mlp(6, 64, 128)
        self.mix = mlp(128 + 128, width, width)
        self.blocks = nn.ModuleList(
            [SerializedLocalBlock(width, dilation=d) for d in dilations])
        self.width = width

    def forward(self, xyz, centred, order=None, use_local=True):
        h = self.stem(torch.cat([xyz, centred], dim=-1))
        g = h.max(dim=1, keepdim=True).values
        h = self.mix(torch.cat([h, g.expand_as(h)], dim=-1))
        if use_local:
            order = _morton_order(xyz) if order is None else order
            for block in self.blocks:
                h = block(h, order)
        return h


class SparseVoxelPointEncoder(nn.Module):
    """Per-point features from a sparse voxel U-Net (R368, after PhytoSkel's embedding).

    Points (with their leaf-relative coordinates and a Fourier embedding of
    position) are averaged into 1.5 cm voxels; a residual sparse U-Net over 1.5-24 cm
    voxels mixes them; every point reads its voxel's feature next to its own,
    plus a global max, as ``PointEncoder`` does. Same interface as ``PointEncoder``.
    """

    def __init__(self, width=256, voxel=.015, widths=(32, 64, 96, 128, 160)):
        super().__init__()
        from .sparse_voxel import SparseUNet
        self.voxel = voxel
        self.point = mlp(6 + 36, 64, 64)
        self.unet = SparseUNet(64, widths)
        local = 64 + widths[0]
        self.mix = mlp(2 * local, width, width)
        self.width = width

    def forward(self, xyz, centred):
        # float32 throughout, as trained: the decoders run this frozen under autocast
        with torch.autocast(device_type=xyz.device.type, enabled=False):
            return self._forward(xyz.float(), centred.float())

    def _forward(self, xyz, centred):
        from .sparse_voxel import fourier, scatter_mean, voxelize
        b, n, _ = xyz.shape
        h = self.point(torch.cat([xyz, centred, fourier(xyz)], dim=-1))
        level, inverse = voxelize(xyz.detach(), self.voxel)
        flat = h.reshape(b * n, -1)
        voxels, _ = self.unet(scatter_mean(flat, inverse, len(level)), level)
        local = torch.cat([flat, voxels.index_select(0, inverse)], -1).reshape(b, n, -1)
        g = local.max(dim=1, keepdim=True).values
        return self.mix(torch.cat([local, g.expand_as(local)], dim=-1))


class OracleLeafModel(nn.Module):
    def __init__(self, width=256, hidden=512):
        super().__init__()
        self.enc = PointEncoder(width)
        self.idx_emb = nn.Embedding(MAX_LEAVES, 32)
        self.head = mlp(width * 2 + width + 32 + 2, hidden, hidden, out_act=True)
        self.out = nn.Linear(hidden, N_PARAM)

    def forward(self, xyz, mask):
        """xyz (B,P,3); mask (B,L,P) bool — oracle per-leaf point membership."""
        B, L, P = mask.shape
        m = mask.float()
        cnt = m.sum(-1, keepdim=True).clamp(min=1.0)                    # (B,L,1)
        centroid = (m.unsqueeze(-1) * xyz.unsqueeze(1)).sum(2) / cnt    # (B,L,3)

        # per-point local coordinate w.r.t. its own leaf (stem points get zeros)
        owner = mask.float().argmax(1)                                  # (B,P)
        has = mask.any(1)                                               # (B,P)
        cen_pt = torch.gather(centroid, 1, owner.unsqueeze(-1).expand(-1, -1, 3))
        centred = torch.where(has.unsqueeze(-1), xyz - cen_pt, torch.zeros_like(xyz))

        feat = self.enc(xyz, centred)                                   # (B,P,W)

        # Scatter-pool by owning leaf rather than building a (B,L,P,W) tensor:
        # that intermediate is L times larger than the features themselves and
        # costs ~6 GB at batch 32. Stem points scatter into a dump slot at index L.
        W = feat.shape[-1]
        own = torch.where(has, owner, torch.full_like(owner, L))        # (B,P)
        idx = own.unsqueeze(-1).expand(-1, -1, W)
        acc = feat.new_zeros(B, L + 1, W).scatter_add_(1, idx, feat)
        num = feat.new_zeros(B, L + 1).scatter_add_(1, own, torch.ones_like(own, dtype=feat.dtype))
        pooled_mean = acc[:, :L] / num[:, :L].clamp(min=1.0).unsqueeze(-1)
        pooled_max = feat.new_full((B, L + 1, W), -1e4).scatter_reduce_(
            1, idx, feat, reduce="amax", include_self=True)[:, :L]
        pooled_max = torch.where(mask.any(-1).unsqueeze(-1), pooled_max,
                                 torch.zeros_like(pooled_max))
        glob = feat.max(1).values.unsqueeze(1).expand(-1, L, -1)

        idx = torch.arange(L, device=xyz.device).unsqueeze(0).expand(B, -1)
        nleaf = mask.any(-1).sum(1, keepdim=True).float()               # (B,1)
        t = idx.float() / (nleaf - 1).clamp(min=1)
        extra = torch.stack([t, nleaf.expand(-1, L) / MAX_LEAVES], dim=-1)

        h = torch.cat([pooled_mean, pooled_max, glob, self.idx_emb(idx), extra], -1)
        return self.out(self.head(h))                                   # (B,L,N_PARAM)


class BlindLeafModel(nn.Module):
    """Milestone 2: no oracle. Segmentation is predicted and pooled softly.

    Leaves are canonically ordered by insertion height, so "which leaf does this
    point belong to" is a 25-way classification (stem + 24 slots) rather than a
    generic instance-segmentation problem. That ordering hands us instance
    identity for free, and makes the segmentation head's output directly usable as
    pooling weights.

    Soft pooling is a strict generalisation of milestone 1: replace the oracle's
    hard mask with the softmax and everything downstream is unchanged, so a
    difference in score is attributable to segmentation quality alone. It is also
    differentiable end to end, so regression error can correct the segmentation.

    Self-attention over the 24 leaf tokens is where cross-leaf reasoning lives.
    Phyllotaxy alternates at 180 degrees, coupling every leaf's bearing to its
    neighbours' -- the Phase 0 pipeline could not exploit that and lost 0.265 R^2
    on azimuth to segmentation error.
    """

    def __init__(self, width=256, hidden=512, dim=256, layers=2, use_attn=True,
                 hard_pool=False, encoder_kind="pointnet"):
        super().__init__()
        self.use_attn = use_attn
        self.hard_pool = hard_pool
        self.encoder_kind = encoder_kind
        if encoder_kind == "pointnet":
            self.enc = PointEncoder(width)
        elif encoder_kind == "serialized_local":
            self.enc = SerializedPointEncoder(width)
        elif encoder_kind == "sparse_voxel":
            self.enc = SparseVoxelPointEncoder(width)
        else:
            raise ValueError(f"Unknown encoder_kind={encoder_kind!r}")
        self.seg = nn.Sequential(nn.Linear(width, 256), nn.GELU(),
                                 nn.Linear(256, MAX_LEAVES + 1))   # 0 = stem
        self.proj = mlp(width * 2 + width, dim)
        self.idx_emb = nn.Embedding(MAX_LEAVES, dim)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=8, dim_feedforward=dim * 2,
            batch_first=True, norm_first=True, dropout=0.0)
        # Ablation: with attention off, each leaf token is decoded in isolation.
        # Phyllotaxy couples every leaf's bearing to its neighbours', so this is
        # the direct test of whether cross-leaf reasoning is what recovers azimuth.
        self.attn = (nn.TransformerEncoder(enc_layer, num_layers=layers)
                     if use_attn else nn.Identity())
        self.head = mlp(dim, hidden, out_act=True)
        self.out = nn.Linear(hidden, N_PARAM)
        self.exists = nn.Linear(hidden, 1)
        self.count = nn.Sequential(nn.Linear(width, 128), nn.GELU(),
                                   nn.Linear(128, MAX_LEAVES + 1))

    def forward(self, xyz):
        B, P, _ = xyz.shape
        L = MAX_LEAVES

        # first pass with no local frame; the centroid needs an assignment, and the
        # assignment is what we are predicting
        order = (_morton_order(xyz)
                 if self.encoder_kind == "serialized_local" else None)
        if order is None:
            feat = self.enc(xyz, torch.zeros_like(xyz))
        else:
            # The first pass only supplies coarse leaf centroids.  Local blocks
            # refine the second pass, where leaf-relative coordinates exist.
            feat = self.enc(xyz, torch.zeros_like(xyz), order=order,
                            use_local=False)
        logits = self.seg(feat)                                   # (B,P,L+1)
        w = logits.softmax(-1)[..., 1:]                           # drop stem

        # soft centroid per leaf, then re-encode with local coordinates, so the
        # encoder sees the same relative geometry the oracle model got
        wt = w.transpose(1, 2)                                    # (B,L,P)
        mass = wt.sum(-1, keepdim=True).clamp(min=1e-3)
        centroid = torch.bmm(wt, xyz) / mass                      # (B,L,3)
        owner = w.argmax(-1)                                      # (B,P)
        cen_pt = torch.gather(centroid, 1, owner.unsqueeze(-1).expand(-1, -1, 3))
        if order is None:
            feat = self.enc(xyz, xyz - cen_pt)
        else:
            feat = self.enc(xyz, xyz - cen_pt, order=order, use_local=True)
        logits = self.seg(feat)
        w = logits.softmax(-1)[..., 1:]
        if self.hard_pool:
            # Straight-through: crisp membership forward, soft gradient back.
            # Soft pooling mixes neighbouring leaves' features even where the
            # argmax is right, which blurs edge structure -- and waveFreq is a
            # spatial frequency along the blade EDGE, so it pays for that blur
            # more than any other parameter (segmentation cost 0.481).
            hard = F.one_hot(w.argmax(-1), MAX_LEAVES).to(w.dtype)
            w = hard + w - w.detach()
        wt = w.transpose(1, 2)
        mass = wt.sum(-1, keepdim=True).clamp(min=1e-3)

        pooled_mean = torch.bmm(wt, feat) / mass                  # (B,L,W)
        # sqrt has infinite gradient at 0, and hard assignment makes empty leaf
        # slots give exactly 0 -- so this must be floored or training NaNs out.
        pooled_max = torch.bmm(wt / mass, feat.pow(2)).clamp(min=1e-8).sqrt()
        glob = feat.max(1).values.unsqueeze(1).expand(-1, L, -1)

        idx = torch.arange(L, device=xyz.device).unsqueeze(0).expand(B, -1)
        tok = self.proj(torch.cat([pooled_mean, pooled_max, glob], -1)) + self.idx_emb(idx)
        tok = self.attn(tok)

        h = self.head(tok)
        return {"param": self.out(h),
                "exists": self.exists(h).squeeze(-1),
                "seg": logits,
                "count": self.count(feat.max(1).values)}


def blind_model_from_config(config):
    """Construct a blind model from modern or legacy checkpoint metadata."""
    return BlindLeafModel(
        width=int(config.get("width", 384)),
        hidden=int(config.get("hidden", 512)),
        dim=int(config.get("dim", 256)),
        layers=int(config.get("layers", 2)),
        use_attn=bool(config.get("use_attn", False)),
        hard_pool=bool(config.get("hard_pool", False)),
        encoder_kind=config.get("encoder_kind", "pointnet"),
    )


def blind_loss(out, target, valid, seg_label, nleaf, w_seg=1.0, w_cnt=0.2, w_ex=0.2):
    # w_seg=0 keeps the head (it produces the pooling weights) but removes its
    # supervision, so the assignment is shaped by regression error alone. That is
    # the ablation for 'are the free per-point labels worth using'.
    """Regression + segmentation + count, all in comparable units."""
    loss, parts = loss_fn(out["param"], target, valid)

    # seg_label: -1 stem, 0..L-1 leaf -> shift so stem is class 0
    seg_t = (seg_label.long() + 1).clamp(min=0)
    seg = F.cross_entropy(out["seg"].reshape(-1, MAX_LEAVES + 1), seg_t.reshape(-1))
    cnt = F.cross_entropy(out["count"], nleaf.long().clamp(0, MAX_LEAVES))
    ex = F.binary_cross_entropy_with_logits(out["exists"], valid.float())

    total = loss + w_seg * seg + w_cnt * cnt + w_ex * ex
    parts.update({"seg": seg.item(), "count": cnt.item(), "exists": ex.item()})
    return total, parts


def loss_fn(pred, target, valid):
    """Huber on standardised scalars, angular loss on azimuth.

    Azimuth is never regressed as a raw scalar: even-indexed leaves straddle the
    0/360 wrap, where the MSE-optimal constant sits 180 degrees from the truth
    (92.9 deg mean error against 7.4 deg for circular handling).
    """
    v = valid.unsqueeze(-1)
    ps, pt = pred[..., SCALAR_COLS], target[..., SCALAR_COLS]
    scal = (F.huber_loss(ps, pt, reduction="none", delta=1.0)
            * v).sum() / v.sum().clamp(min=1) / len(SCALAR_COLS)

    pa = F.normalize(pred[..., AZ_COLS], dim=-1)
    ta = target[..., AZ_COLS]
    ang = ((1.0 - (pa * ta).sum(-1)) * valid).sum() / valid.sum().clamp(min=1)
    return scal + ang, {"scalar": scal.item(), "angular": ang.item()}
