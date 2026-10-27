"""R8: which corruption reproduces the real-data failure?

Two directions, and the first is the one that matters:

  TRANSFER   train once on clean synthetic, evaluate on each corruption.
             This IS the real-data situation -- a model trained on clean meshes
             meeting scans that contain things it never saw. It answers "what
             breaks the deployed model", and needs one training run.

  ADAPT      train and evaluate on the same corruption. Answers the different
             question "is the information still present if the model is allowed
             to learn the corruption", which bounds what re-training could buy.

The headline column is BIAS, not R^2. The real-data failure is a constant +40 mm
offset on leafWidth, and R^2 is nearly blind to a constant offset once the
variance is right -- a condition can look fine on R^2 and still be the culprit.

`scale` needs no capture: it trains on the small population (~0.35 m) and
evaluates on the mature one (~0.83 m), a 2.4x jump mirroring the real
0.83 -> 2.0 m gap, with ground truth on both sides.

Kept out of train.py on purpose: that file holds the frozen configuration and
the one-shot test gate. Model, dataset and metric are imported from it unchanged,
and the test split is never touched here -- everything below evaluates on val.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .model import BlindLeafModel, blind_loss
from .recapture import SPLIT_INDEX
from .train import FLOOR, Shards, evaluate

PARAMS = list(FLOOR)
MM = {"leafLength", "leafWidth", "waveLAmp"}


def have_pids(cache: Path) -> set[int]:
    out = set()
    for f in sorted(cache.glob("shard_*.npz")):
        out.update(int(v) for v in np.load(f)["pid"])
    return out


def split_pids(splits: Path, keep: set[int], part: str) -> set[int]:
    return {int(x.split("_")[1]) for x in
            (splits / f"random_{part}.txt").read_text().split() if x} & keep


def train_model(ds, epochs: int, seed: int, dev, tag: str):
    torch.manual_seed(seed)
    np.random.seed(seed)
    dl = DataLoader(ds, batch_size=32, shuffle=True, drop_last=True)
    model = BlindLeafModel(use_attn=False, hard_pool=False).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=1e-3, total_steps=epochs * len(dl), pct_start=0.15)
    for ep in range(epochs):
        model.train()
        tot = k = 0
        for xyz, mask, tgt, val, lab, nl, _ in dl:
            xyz, tgt, val, lab, nl = (x.to(dev) for x in (xyz, tgt, val, lab, nl))
            loss, _ = blind_loss(model(xyz), tgt, val, lab, nl, w_seg=1.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item(); k += 1
        if ep % 10 == 0 or ep == epochs - 1:
            print(f"    [{tag}] ep {ep:2d}  loss {tot/max(k,1):.4f}", flush=True)
    return model


def score(model, cache: Path, pids: set[int], dev) -> dict:
    ds = Shards(cache, pids)
    dl = DataLoader(ds, batch_size=64, shuffle=False)
    r = evaluate(model, dl, dev, blind=True)
    r["_n"] = len(ds)
    return r


def table(out: dict, names: list[str], title: str, key=lambda r, p: r[p],
          fmt="{:12.3f}", note=""):
    print(f"\n{title}")
    print(f"{'parameter':16s}" + "".join(f"{n:>12s}" for n in names))
    for p in PARAMS:
        # azimuth is circular and has no signed bias, so it has no __bias key
        try:
            cells = [fmt.format(key(out[n], p)) for n in names]
        except KeyError:
            continue
        print(f"{p:16s}" + "".join(cells))
    if note:
        print(note)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--caches", nargs="+", required=True, help="name=dir")
    ap.add_argument("--baseline", default="baseline")
    ap.add_argument("--splits", default="splits")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--adapt", action="store_true",
                    help="also train a model per corruption")
    ap.add_argument("--scale", action="store_true",
                    help="also run the small->mature scale transfer")
    ap.add_argument("--out", default="reports/r8_conditions.json")
    ap.add_argument("--ckpt-dir", default=None,
                    help="save trained weights here, so a model can be run on "
                         "real scans afterwards")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    caches = {}
    for spec in a.caches:
        n, _, d = spec.partition("=")
        caches[n] = Path(d)

    # every condition must be scored on exactly the same plants
    common = set.intersection(*(have_pids(c) for c in caches.values()))
    tr_p = split_pids(Path(a.splits), common, "train")
    ev_p = split_pids(Path(a.splits), common, "val")
    print(f"{len(common)} plants common to all caches: "
          f"{len(tr_p)} train / {len(ev_p)} eval")

    res = {"transfer": {}, "adapt": {}, "n_train": len(tr_p), "n_eval": len(ev_p)}

    # ---- TRANSFER: one clean model, evaluated everywhere -----------------
    print(f"\n=== TRANSFER: train on '{a.baseline}', evaluate on each")
    clean = train_model(Shards(caches[a.baseline], tr_p), a.epochs, a.seed, dev,
                        a.baseline)
    if a.ckpt_dir:
        p = Path(a.ckpt_dir) / f"{a.baseline}_seed{a.seed}.pt"
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": {k: v.detach().cpu()
                                   for k, v in clean.state_dict().items()},
                    "trained_on": str(caches[a.baseline]), "val_mean_r2": None}, p)
        print(f"  wrote {p}")
    for n, c in caches.items():
        res["transfer"][n] = score(clean, c, ev_p, dev)
        r = res["transfer"][n]
        print(f"  {n:10s} mean R2 {np.mean([r[p] for p in PARAMS]):.4f}  "
              f"width bias {1000*r['leafWidth__bias']:+7.1f} mm  "
              f"seg {r['_seg_point_acc']:.3f}")

    # ---- ADAPT ------------------------------------------------------------
    if a.adapt:
        print(f"\n=== ADAPT: train and evaluate on the same corruption")
        for n, c in caches.items():
            m = train_model(Shards(c, tr_p), a.epochs, a.seed, dev, n)
            res["adapt"][n] = score(m, c, ev_p, dev)
            r = res["adapt"][n]
            print(f"  {n:10s} mean R2 {np.mean([r[p] for p in PARAMS]):.4f}  "
                  f"width bias {1000*r['leafWidth__bias']:+7.1f} mm")

    # ---- SCALE ------------------------------------------------------------
    if a.scale:
        print(f"\n=== SCALE: train small population -> evaluate mature")
        base = caches[a.baseline]
        small = {p for p in common if p >= SPLIT_INDEX}
        mature = {p for p in common if p < SPLIT_INDEX}
        m = train_model(Shards(base, small), a.epochs, a.seed, dev, "small")
        res["scale"] = score(m, base, mature, dev)
        r = res["scale"]
        print(f"  small->mature  mean R2 {np.mean([r[p] for p in PARAMS]):.4f}  "
              f"width bias {1000*r['leafWidth__bias']:+7.1f} mm")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))

    names = list(caches)
    table(res["transfer"], names, "TRANSFER  R2 (clean-trained model)")
    print(f"{'mean':16s}" + "".join(
        f"{np.mean([res['transfer'][n][p] for p in PARAMS]):12.3f}" for n in names))
    table(res["transfer"], names,
          "TRANSFER  BIAS, predicted - true  (mm for length/width/waveAmp, "
          "else native units)",
          key=lambda r, p: 1000 * r[p + "__bias"] if p in MM else r[p + "__bias"],
          fmt="{:+12.2f}",
          note="\nreal data shows leafWidth about +40 mm vs the training mean")
    if res["adapt"]:
        table(res["adapt"], names, "ADAPT  R2 (trained on the same corruption)")


if __name__ == "__main__":
    main()
