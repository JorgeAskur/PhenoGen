"""Train milestone 1 and score it against the Phase 0 floor.

Evaluation deliberately mirrors the gates: R^2 on RAW parameter values, computed
out-of-sample, with azimuth scored circularly. Reporting standardised-space R^2
would look better and mean nothing, because the floor was never measured that way.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .model import (AZ_COLS, MAX_LEAVES, BlindLeafModel, OracleLeafModel,
                    SCALAR_COLS, blind_loss, loss_fn)
from .precompute import MEAN, PARAMS, SIGMA

# Blind-segmentation floor, three views, both populations (reports/3view_validation.md).
# Milestone 1 has the oracle, so it should clear these comfortably; the honest
# comparison arrives at milestone 2.
FLOOR = {"leafLength": 0.974, "leafWidth": 0.765, "leafAngle": 0.946,
         "leafTwist": 0.784, "leafAzimuthDeg": 0.665,
         "waveLAmp": 0.586, "waveLFreq": 0.302}
ORACLE_REF = {"leafLength": 0.998, "leafWidth": 0.928, "leafAngle": 0.995,
              "leafTwist": 0.980, "leafAzimuthDeg": 0.930,
              "waveLAmp": 0.726, "waveLFreq": 0.469}

# ---------------------------------------------------------------------------
# FROZEN ARCHITECTURE (2026-09-04)
#
# Every choice below was decided by an ablation, not by preference:
#   blind          -- no oracle segmentation; the milestone-2 setting, and the
#                     only one that can transfer to real scans.
#   no attention   -- cross-leaf self-attention cost -0.002 mean R^2 and 1.06M
#                     parameters (reports/ablations.md). Removed.
#   soft pooling   -- straight-through hard assignment moved nothing outside the
#                     +-0.015 wave noise floor (reports/m3_hardpool_s*.json).
#   w_seg = 1.0    -- segmentation supervision is worth +0.023.
#   40 epochs, OneCycle, lr 1e-3, batch 32, AdamW wd 1e-4.
#
# --frozen asserts this configuration so a test-split run cannot silently be a
# different model than the one the ablations justified.
FROZEN = {"blind": True, "no_attn": True, "w_seg": 1.0, "hard_pool": False,
          "hard_pool_after": -1, "epochs": 40, "batch": 32, "lr": 1e-3}


class Shards(Dataset):
    def __init__(self, cache: Path, pids: set[int]):
        self.items = []
        for f in sorted(cache.glob("shard_*.npz")):
            d = np.load(f)
            keep = np.array([p in pids for p in d["pid"]])
            if not keep.any():
                continue
            self.items.append({k: d[k][keep] for k in
                               ("xyz", "label", "target", "valid", "pid")})
        self.index = [(i, j) for i, it in enumerate(self.items)
                      for j in range(len(it["pid"]))]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, k):
        i, j = self.index[k]
        it = self.items[i]
        lab = it["label"][j]
        mask = lab[None, :] == np.arange(MAX_LEAVES, dtype=lab.dtype)[:, None]
        val = it["valid"][j] & mask.any(1)
        return (torch.from_numpy(it["xyz"][j]),
                torch.from_numpy(mask),
                torch.from_numpy(it["target"][j]),
                torch.from_numpy(val),
                torch.from_numpy(lab.astype(np.int64)),
                torch.tensor(int(val.sum())),
                torch.tensor(int(it["pid"][j])))


def circular_r2(pred_sc, true_sc):
    """1 - residual circular variance / total, from mean resultant lengths."""
    pa = np.arctan2(pred_sc[:, 0], pred_sc[:, 1])
    ta = np.arctan2(true_sc[:, 0], true_sc[:, 1])
    d = ta - pa
    r_res = np.hypot(np.cos(d).mean(), np.sin(d).mean())
    r_tot = np.hypot(np.cos(ta).mean(), np.sin(ta).mean())
    err = np.degrees(np.abs(np.arctan2(np.sin(d), np.cos(d)))).mean()
    return float(1.0 - (1.0 - r_res) / max(1.0 - r_tot, 1e-9)), float(err)


@torch.no_grad()
def evaluate(model, loader, device, blind=False):
    """Score every ground-truth leaf, including any the model failed to find.

    Stricter than the Phase 0 blind pipeline, which produced 0.85 clusters per
    true leaf and only scored the ones it matched -- roughly 15% of leaves were
    never evaluated there. Comparisons against that floor are therefore
    conservative in the model's disfavour.
    """
    model.eval()
    P, T = [], []
    seg_ok = seg_n = cnt_ok = cnt_n = 0
    pops = []
    for xyz, mask, tgt, val, lab, nl, pid in loader:
        xyz = xyz.to(device)
        if blind:
            o = model(xyz)
            pred = o["param"].cpu()
            seg_ok += (o["seg"].argmax(-1).cpu() == (lab + 1).clamp(min=0)).sum().item()
            seg_n += lab.numel()
            cnt_ok += (o["count"].argmax(-1).cpu() == nl).sum().item()
            cnt_n += nl.numel()
        else:
            pred = model(xyz, mask.to(device)).cpu()
        P.append(pred[val])
        T.append(tgt[val])
        # population tag per scored leaf, so metrics can be split by phenotype
        pops.append(pid.unsqueeze(1).expand_as(val)[val])
    P, T = torch.cat(P).numpy(), torch.cat(T).numpy()
    POP = torch.cat(pops).numpy() >= 32000        # True = small population

    res = {}
    for ci, name in [(0, "leafLength"), (1, "leafWidth"), (2, "leafAngle"),
                     (3, "leafTwist"), (6, "waveLAmp"), (7, "waveLFreq"),
                     (8, "insertionHeight")]:
        if ci >= P.shape[1]:
            continue
        # back to raw units, so the number is comparable with the gates
        p = P[:, ci] * SIGMA[name] + MEAN[name]
        t = T[:, ci] * SIGMA[name] + MEAN[name]
        res[name] = float(1.0 - ((t - p).var() / t.var()))
        # Preserve the historical key for comparisons, but explicitly distinguish
        # explained variance from standard R2, which penalises constant bias.
        res[name + "__explained_variance"] = res[name]
        res[name + "__r2"] = float(1.0 - np.mean((t - p) ** 2) / t.var())
        res[name + "__mae"] = float(np.mean(np.abs(p - t)))
        res[name + "__rmse"] = float(np.sqrt(np.mean((p - t) ** 2)))
        res[name + "__bias"] = float((p - t).mean())
        # The corpus is two phenotypes differing 2.4x in scale; a pooled R2 can
        # hide one of them failing, and pooling also inflates R2 because between
        # -population variance enlarges the denominator.
        for tag, m in (("mature", ~POP), ("small", POP)):
            if m.sum() > 50:
                res[f"{name}__{tag}"] = float(1.0 - ((t[m] - p[m]).var() / t[m].var()))
    pa = P[:, AZ_COLS] / np.linalg.norm(P[:, AZ_COLS], axis=1, keepdims=True)
    r2, err = circular_r2(pa, T[:, AZ_COLS])
    res["leafAzimuthDeg"] = r2
    res["_azimuth_deg_err"] = err
    if seg_n:
        res["_seg_point_acc"] = seg_ok / seg_n
        res["_count_acc"] = cnt_ok / cnt_n
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="data/cache")
    ap.add_argument("--splits", default="splits")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default="reports/m1_oracle.json")
    ap.add_argument("--blind", action="store_true", help="milestone 2: no oracle")
    ap.add_argument("--no-attn", action="store_true", help="ablate cross-leaf attention")
    ap.add_argument("--w-seg", type=float, default=1.0, help="0 ablates seg supervision")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hard-pool", action="store_true",
                    help="straight-through crisp leaf assignment")
    # Enabling crisp assignment from scratch starves the segmentation head of
    # gradient and it collapses to chance (0.107 vs 0.04 random). Sharpening once
    # the assignment is already good is the experiment worth running.
    ap.add_argument("--hard-pool-after", type=int, default=-1,
                    help="switch to crisp leaf assignment at this epoch")
    ap.add_argument("--subset-like", default=None,
                    help="restrict to the plants present in another cache dir, so "
                         "view-count runs compare on identical plants")
    ap.add_argument("--frozen", action="store_true",
                    help="apply the frozen architecture (see FROZEN)")
    ap.add_argument("--test", action="store_true",
                    help="after training, score the best-on-val model on the held-out "
                         "test split. Run this ONCE, on a frozen architecture.")
    ap.add_argument("--ckpt", default=None, help="write best-on-val weights here")
    a = ap.parse_args()

    if a.frozen:
        for k, v in FROZEN.items():
            setattr(a, k, v)
    if a.test and not a.frozen:
        # The test split is a one-shot resource. Spending it on a configuration
        # that is still moving turns it into a second validation set.
        raise SystemExit("--test requires --frozen")

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sp = Path(a.splits)

    keep = None
    if a.subset_like:
        keep = set()
        for f in sorted(Path(a.subset_like).glob("shard_*.npz")):
            keep.update(int(v) for v in np.load(f)["pid"])
        print(f"restricting to {len(keep)} plants from {a.subset_like}")

    def pids(part):
        s = {int(x.split("_")[1]) for x in
             (sp / f"random_{part}.txt").read_text().split() if x}
        return s & keep if keep is not None else s

    t0 = time.time()
    tr = Shards(Path(a.cache), pids("train"))
    va = Shards(Path(a.cache), pids("val"))
    print(f"train {len(tr)}  val {len(va)}  (loaded in {time.time()-t0:.0f}s)")

    dl_tr = DataLoader(tr, batch_size=a.batch, shuffle=True, num_workers=0, drop_last=True)
    dl_va = DataLoader(va, batch_size=64, shuffle=False, num_workers=0)

    model = (BlindLeafModel(use_attn=not a.no_attn, hard_pool=a.hard_pool)
             if a.blind else OracleLeafModel()).to(dev)
    n = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=a.lr, total_steps=a.epochs * len(dl_tr), pct_start=0.15)
    print(f"model {n/1e6:.2f}M params on {dev}")

    best, hist = None, []
    for ep in range(a.epochs):
        if a.hard_pool_after >= 0 and hasattr(model, 'hard_pool'):
            model.hard_pool = ep >= a.hard_pool_after
        model.train()
        tot = k = 0
        te = time.time()
        for xyz, mask, tgt, val, lab, nl, _pid in dl_tr:
            xyz, mask, tgt, val, lab, nl = (x.to(dev, non_blocking=True)
                                            for x in (xyz, mask, tgt, val, lab, nl))
            if a.blind:
                loss, parts = blind_loss(model(xyz), tgt, val, lab, nl, w_seg=a.w_seg)
            else:
                loss, parts = loss_fn(model(xyz, mask), tgt, val)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item()
            k += 1
        res = evaluate(model, dl_va, dev, blind=a.blind)
        mean_r2 = float(np.mean([res[p] for p in FLOOR]))
        hist.append({"epoch": ep, "loss": tot / max(k, 1), **res})
        extra = (f"  seg {res['_seg_point_acc']:.3f}  cnt {res['_count_acc']:.3f}"
                 if "_seg_point_acc" in res else "")
        print(f"ep {ep:2d}  loss {tot/max(k,1):.4f}  mean R2 {mean_r2:.4f}  "
              f"az {res['_azimuth_deg_err']:.1f}deg{extra}  ({time.time()-te:.0f}s)", flush=True)
        if best is None or mean_r2 > best[0]:
            # keep the weights, not just the score: the test evaluation must run
            # on the model that val actually selected, not on the last epoch
            best = (mean_r2, res, {k: v.detach().cpu().clone()
                                   for k, v in model.state_dict().items()})

    res = best[1]
    print(f"\n{'parameter':18s}{'model':>9s}{'floor':>9s}{'oracle ref':>12s}{'vs floor':>10s}")
    for p in FLOOR:
        print(f"{p:18s}{res[p]:9.3f}{FLOOR[p]:9.3f}{ORACLE_REF[p]:12.3f}"
              f"{res[p]-FLOOR[p]:+10.3f}")
    print(f"\nazimuth mean angular error: {res['_azimuth_deg_err']:.2f} deg")

    out = {"best": res, "floor": FLOOR, "oracle_ref": ORACLE_REF,
           "params_millions": n / 1e6, "history": hist,
           "config": {k: getattr(a, k) for k in FROZEN}, "frozen": a.frozen}

    if a.ckpt:
        Path(a.ckpt).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": best[2], "config": out["config"],
                    "val_mean_r2": best[0]}, a.ckpt)
        print(f"wrote {a.ckpt}")

    if a.test:
        model.load_state_dict(best[2])
        te = Shards(Path(a.cache), pids("test"))
        dl_te = DataLoader(te, batch_size=64, shuffle=False, num_workers=0)
        print(f"\ntest split: {len(te)} plants")
        tres = evaluate(model, dl_te, dev, blind=a.blind)
        out["test"] = tres
        print(f"\n{'parameter':18s}{'val':>9s}{'TEST':>9s}{'floor':>9s}"
              f"{'test-val':>10s}{'vs floor':>10s}")
        for p in FLOOR:
            print(f"{p:18s}{res[p]:9.3f}{tres[p]:9.3f}{FLOOR[p]:9.3f}"
                  f"{tres[p]-res[p]:+10.3f}{tres[p]-FLOOR[p]:+10.3f}")
        vm = float(np.mean([res[p] for p in FLOOR]))
        tm = float(np.mean([tres[p] for p in FLOOR]))
        print(f"{'mean R2':18s}{vm:9.3f}{tm:9.3f}{'':9s}{tm-vm:+10.3f}")
        print(f"{'seg point acc':18s}{res['_seg_point_acc']:9.3f}"
              f"{tres['_seg_point_acc']:9.3f}")
        print(f"{'azimuth err deg':18s}{res['_azimuth_deg_err']:9.2f}"
              f"{tres['_azimuth_deg_err']:9.2f}")
        print(f"\nby population (test):")
        for p in FLOOR:
            if f"{p}__mature" in tres:
                print(f"  {p:18s} mature {tres[p+'__mature']:.3f}   "
                      f"small {tres[p+'__small']:.3f}")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
