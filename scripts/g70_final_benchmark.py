"""The deck's held-out distance (G28 regrowth) on the G70 final run: rep 4 of 20 genotypes, 5 seeds each.

Each held-out plant's generated sequences (data/g70_final/f4/gen_g70/{plant}_s{seed}, read as the reconstruction
would see them: plant_seen.xml) against its own real season, beside the same plant against its genotype's training
plants (reps 1-3: the real-sibling floor) and against the plants of the other genotypes (reps 1-3), all on the same
G28 distance and trait scales as the interim benchmark (scripts/g4d_interim_benchmark.py).

    python scripts/g70_final_benchmark.py      # writes reports/g70_final_benchmark.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from phenoparse import g27_evaluate as g27, g28_benchmark as g28  # noqa: E402
import g70_final as fin  # noqa: E402

GEN = ROOT / "data" / "g70_final" / "f4" / "gen_g70"
OUT = ROOT / "reports" / "g70_final_benchmark.json"
SEEDS = range(5)

_read = g27.read
g27.read = lambda folder: _read(folder) if not (folder / "plant_seen.xml").exists() else _seen(folder)


def _seen(folder: Path) -> list[dict]:
    """g27.read on plant_seen.xml, without tracks.json (it also lists the dropped whorl leaves; G28 uses ranks only)."""
    import shutil
    import tempfile
    with tempfile.TemporaryDirectory() as t:
        shutil.copy(folder / "plant_seen.xml", Path(t) / "plant.xml")
        return _read(Path(t))


def main() -> None:
    training, held = fin.split(None)
    train = sorted(p for ps in training.values() for p in ps)
    genotype = lambda p: p.split("-")[2]
    real = {p: g28.load(g27.real_folders(p)) for p in train + sorted(held.values())}
    sc = g28.scales(list(real.values()))
    rows = []
    for g, h in sorted(held.items()):
        own = []
        for s in SEEDS:
            d = GEN / f"{h}_s{s}"
            if d.exists():
                own.append(g28.distance(real[h], g28.load(g27.generated_folders(str(d), h)), sc))
        sib = [g28.distance(real[h], real[q], sc) for q in training[g]]
        other = [g28.distance(real[h], real[q], sc) for q in train if genotype(q) != g]
        rows.append({"genotype": g, "plant": h, "ours": float(np.mean(own)), "ours_seeds": own,
                     "sibling": float(np.mean(sib)), "siblings": sib, "other": float(np.mean(other))})
        print(f"{g:7s} ours {rows[-1]['ours']:.3f}  sibling {rows[-1]['sibling']:.3f}  other {rows[-1]['other']:.3f}", flush=True)
    m = {k: float(np.mean([r[k] for r in rows])) for k in ("ours", "sibling", "other")}
    per_seed = [float(np.mean([r["ours_seeds"][i] for r in rows if len(r["ours_seeds"]) > i])) for i in SEEDS]
    closer = sum(r["ours"] < r["sibling"] for r in rows)
    print(f"mean: ours {m['ours']:.3f} (seeds {min(per_seed):.3f}-{max(per_seed):.3f})  sibling {m['sibling']:.3f}  "
          f"other {m['other']:.3f};  ours closer than the sibling on {closer}/{len(rows)} plants")
    OUT.write_text(json.dumps({"mean": m, "ours_by_seed": per_seed, "closer_than_sibling": closer, "n": len(rows),
                               "scales": sc.tolist(), "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
