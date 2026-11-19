"""Learn a robust inverse from query centerlines to procedural leaf controls."""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .r195_balanced_leaf_refine import leaf_ribbons


class QueryControlMapper(nn.Module):
    def __init__(self, width: int = 192):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(50, width), nn.LayerNorm(width), nn.GELU(),
                                     nn.Linear(width, width), nn.GELU(),
                                     nn.Linear(width, 13))

    def forward(self, curve_normalized: torch.Tensor,
                current: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.network(torch.cat([curve_normalized.flatten(1), current], -1)))


def wrap_angle(value: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(value), torch.cos(value))


def feature_vector(length, elevation, azimuth, attachment, curves, height):
    return torch.cat([(length / height)[:, None], elevation[:, None],
                      azimuth.sin()[:, None], azimuth.cos()[:, None],
                      (attachment / height)[:, None], curves.reshape(len(length), 9)], -1)


def residual_target(true, current, height):
    tl, te, ta, th, tc = true; cl, ce, ca, ch, cc = current
    return torch.cat([((tl-cl) / height / .30)[:, None],
                      ((te-ce) / .50)[:, None],
                      (wrap_angle(ta-ca) / .80)[:, None],
                      ((th-ch) / height / .15)[:, None],
                      ((tc-cc) / .30).reshape(len(tl), 9)], -1).clamp(-1., 1.)


def decode_residual(current, residual, height, strength=1.):
    length, elevation, azimuth, attachment, curves = current
    r = residual * strength
    return ((length + r[:, 0] * .30 * height).clamp(.04, 1.4),
            (elevation + r[:, 1] * .50).clamp(-.2, 1.5),
            azimuth + r[:, 2] * .80,
            torch.minimum(torch.maximum(attachment + r[:, 3] * .15 * height,
                                        torch.zeros_like(height)), height),
            (curves + r[:, 4:].reshape(-1, 3, 3) * .30).clamp(-.8, .8))


def centerlines(controls, height, width=None, taper=None):
    length, elevation, azimuth, attachment, curves = controls
    width = (.08 * length).clamp(.015, .09) if width is None else width
    taper = torch.full_like(length, 3.) if taper is None else taper
    ribbons = leaf_ribbons(length, width, elevation, azimuth, attachment,
                           curves, taper, float(height.max()))
    line = ribbons.reshape(len(length), 24, 5, 3).mean(2)
    index = torch.linspace(0, 23, 12, device=length.device).round().long()
    return line[:, index]


def synthetic_batch(size: int, device, generator):
    height = torch.empty(size, device=device).uniform_(.55, 1.8, generator=generator)
    length = torch.empty(size, device=device).uniform_(.12, .85, generator=generator)
    elevation = torch.empty(size, device=device).uniform_(.10, 1.20, generator=generator)
    azimuth = torch.empty(size, device=device).uniform_(-np.pi, np.pi, generator=generator)
    attachment = height * torch.empty(size, device=device).uniform_(.08, .92, generator=generator)
    curves = torch.randn(size, 3, 3, device=device, generator=generator) * .10
    # Smooth procedural offsets are much more common than alternating controls.
    curves[:, 1] = .5 * (curves[:, 0] + curves[:, 2])
    truth = (length, elevation, azimuth, attachment, curves)
    current = ((length * torch.exp(torch.randn(size, device=device, generator=generator) * .18)).clamp(.04, 1.4),
               elevation + torch.randn(size, device=device, generator=generator) * .20,
               azimuth + torch.randn(size, device=device, generator=generator) * .45,
               torch.minimum(torch.maximum(
                   attachment + torch.randn(size, device=device, generator=generator) * .07 * height,
                   torch.zeros_like(height)), height),
               (curves + torch.randn(size, 3, 3, device=device, generator=generator) * .13).clamp(-.8, .8))
    query = centerlines(truth, height)
    query = query + torch.randn(query.shape, device=device, generator=generator) * .006
    return query, truth, current, height


def control_errors(predicted, truth, height):
    pl, pe, pa, ph, pc = predicted; tl, te, ta, th, tc = truth
    return {"length_mm": float((pl-tl).abs().mean() * 1000),
            "elevation_deg": float(torch.rad2deg((pe-te).abs()).mean()),
            "azimuth_deg": float(torch.rad2deg(wrap_angle(pa-ta).abs()).mean()),
            "attachment_mm": float((ph-th).abs().mean() * 1000),
            "curve_abs": float((pc-tc).abs().mean()),
            "centerline_mm": float(torch.linalg.vector_norm(
                centerlines(predicted, height) - centerlines(truth, height), dim=-1).mean() * 1000)}


def load_control_mapper(path: Path, device) -> QueryControlMapper:
    saved = torch.load(path, map_location=device, weights_only=False)
    model = QueryControlMapper(int(saved.get("width", 192))).to(device)
    model.load_state_dict(saved["state_dict"]); return model.eval()


@torch.no_grad()
def map_query_controls(model: QueryControlMapper, leaves: list[dict], spacing: np.ndarray,
                       curves: np.ndarray, anchors: list, height: float,
                       device, strength: float = .7):
    output_leaves = copy.deepcopy(leaves)
    attachment = np.cumsum(np.asarray(spacing, float))
    output_curves = np.asarray(curves, np.float32).reshape(-1, 3, 3).copy()
    used = 0; diagnostics = []
    for i, anchor in enumerate(anchors):
        if anchor is None: continue
        _indices, target, confidence = anchor
        query = torch.as_tensor(target, dtype=torch.float32, device=device)[None]
        length = torch.tensor([float(leaves[i]["leafLength"])], device=device)
        elevation = torch.tensor([math.radians(float(leaves[i]["leafAngle"]))], device=device)
        azimuth = torch.tensor([math.radians(float(leaves[i]["leafAzimuthDeg"]))], device=device)
        attach = torch.tensor([float(attachment[i])], device=device)
        curve = torch.from_numpy(output_curves[i:i+1]).to(device)
        h = torch.tensor([height], device=device)
        current = (length, elevation, azimuth, attach, curve)
        feature = feature_vector(*current, h)
        residual = model(query / height, feature)
        mapped = decode_residual(current, residual, h,
                                 strength * float(confidence))
        ml, me, ma, mh, mc = mapped
        output_leaves[i]["leafLength"] = float(ml[0])
        output_leaves[i]["leafAngle"] = float(torch.rad2deg(me[0]))
        output_leaves[i]["leafAzimuthDeg"] = float(torch.rad2deg(ma[0]) % 360.)
        attachment[i] = float(mh[0]); output_curves[i] = mc[0].cpu().numpy()
        diagnostics.append({"leaf_index": i, "confidence": float(confidence),
                            "length_change_m": float(ml[0]-length[0]),
                            "attachment_change_m": float(mh[0]-attach[0])})
        used += 1
    attachment = np.maximum.accumulate(attachment + np.arange(len(attachment)) * .002)
    out_spacing = np.maximum(np.diff(np.r_[0., attachment]), .005)
    return output_leaves, out_spacing, output_curves.reshape(-1, 9), used, diagnostics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--steps-per-epoch", type=int, default=80)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--seed", type=int, default=282)
    parser.add_argument("--out", type=Path,
                        default=Path("reports/r282_query_control_mapper.json"))
    parser.add_argument("--out-ckpt", type=Path,
                        default=Path("checkpoints/r282_query_control_mapper.pt"))
    args = parser.parse_args(); torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    generator = torch.Generator(device=device).manual_seed(args.seed)
    model = QueryControlMapper().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-4)
    history = []
    for epoch in range(args.epochs):
        model.train(); losses = []
        for _ in range(args.steps_per_epoch):
            query, truth, current, height = synthetic_batch(args.batch, device, generator)
            feature = feature_vector(*current, height)
            target = residual_target(truth, current, height)
            prediction = model(query / height[:, None, None], feature)
            loss = F.smooth_l1_loss(prediction, target, beta=.08)
            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
            losses.append(float(loss.detach()))
        history.append({"epoch": epoch, "loss": float(np.mean(losses))})
        print(f"epoch {epoch:02d} control loss {np.mean(losses):.4f}", flush=True)
    model.eval(); query, truth, current, height = synthetic_batch(2048, device, generator)
    with torch.no_grad():
        residual = model(query / height[:, None, None], feature_vector(*current, height))
        mapped = decode_residual(current, residual, height)
        baseline = control_errors(current, truth, height)
        final = control_errors(mapped, truth, height)
    result = {"method": "synthetic noisy-query inverse procedural control mapper",
              "training_examples": args.epochs * args.steps_per_epoch * args.batch,
              "baseline_validation": baseline, "mapped_validation": final,
              "history": history, "real_test_evaluated": False}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    args.out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "width": 192,
                "synthetic_validation": final}, args.out_ckpt)
    print(json.dumps(result, indent=2))


if __name__ == "__main__": main()
