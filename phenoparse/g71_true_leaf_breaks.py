"""G71: G70 (leaves grow into their genotype's real end shape, from the photos) with G63's leaf breaks back.

The user (2026-10-23), after G70's full run (realism 30 of 54, G69 27): "try breaks". G70 had dropped the breaks (the
photo shapes carry the arch and the hang), so none of its leaves break, where ~20-25% of the real visible leaves are
broken by the late stage (the fold reports' break table). G71 adds G69's leaf_breaks step (G63's draws, per genotype
and stage rates measured on the training plants, a fold that deepens over days, not before BREAK_AGE days after the
leaf is first seen, never among the top TOP_FREE) after G70's photo shapes and top pass. The engine's break never lifts
the blade (breakNoLift): past breakPos it heads down to -breakAngle only where the photo shape is not already lower.

    python -m phenoparse.g71_true_leaf_breaks PLANT --genotype G --params ... --photo g70.json (G70's arguments)
"""
import argparse
import json
from pathlib import Path

from phenoparse import g21_consolidate as g21
from phenoparse import g23_growth_fit as g23
from phenoparse import g24_generator as g24
from phenoparse import g31_plant_variation as g31
from phenoparse import g60_genotype_stage as g60
from phenoparse import g62_leaf_spread as g62
from phenoparse import g69_hang_arc as g69
from phenoparse import g70_true_leaf as g70

# the user on G71's fold-1 GIFs: "the breaks happen way to early on the leaves on the top, on the bottom leaves they
# look good". The detector's breaks among the top 4 leaves (69 of 171 confirmed on reps 1-3, 17 on the top leaf, a
# quarter within 3 days of the leaf first seen) read young drooping tips and the whorl as breaks: a leaf breaks only
# once BREAK_TOP_FREE newer seen leaves stand above it (~2 phyllochrons, the median onset age 10 days)
BREAK_TOP_FREE = 4
# then: "the upper-leaf breaks look bad" (the lower ones still good): a leaf breaks only in the lower BREAK_LOWER share of
# the day's seen leaves (rank from the top above (1 - share) x their number), and below the top BREAK_TOP_FREE
BREAK_LOWER = .5


def generate(plant: str, genotype: str, params: dict, days: list[float], seed: int, out: Path, variation: dict,
             model_: dict, breaks: dict, spread: dict, life_model: dict, hang: dict, photo: dict,
             dev: dict | None = None, posture: Path = g24.POSTURE) -> list[Path]:
    from phenoparse.maize_api import get_maize
    written = g60.generate(plant, genotype, params, days, seed, out, variation, model_, dev=dev, posture=posture)
    g62.apply(list(written), spread)
    info_life = g69.life(sorted(written, key=lambda x: float(x.parent.name[4:])), life_model)
    gm = hang["genotype"].get(genotype, {})
    gm = {**gm, "share": 0., "h": 0., "late_hang": 0., "a": gm.get("a", g69.A0) * g69.A_EYE, "lam": g69.LAM_EYE,
          "wave_cap": g69.WAVE_CAP}
    n_capped = g69.cap_late(list(written), gm.get("late_droop"))
    g69.apply(list(written), gm, seed, plant)
    info = g70.apply(list(written), photo.get(genotype, []), seed, plant)
    info["wave_leaf_days"] = g70.waves(list(written), seed, plant)
    info = {**info, **g69.fade(list(written)), "late_capped_leaf_days": n_capped, **g69.whorl(list(written), g70.FUTURE_MAX)}
    info["top_shaped_leaf_days"] = g70.top(list(written), photo.get(genotype, []), seed, plant)
    broken = g69.leaf_breaks(list(written), breaks, genotype, seed, plant, top_free=BREAK_TOP_FREE, lower=1. - BREAK_LOWER)
    g70.seen_view(list(written))
    g21.mesh_all(list(written), get_maize()(str(g69.DLL)))
    (out / "g59.json").write_text(json.dumps({"scale": breaks.get("scale", 1.), "breaks": broken, "n_broken": len(broken)}, indent=1))
    (out / "g71.json").write_text(json.dumps({"genotype": genotype, "n_broken": len(broken), **info_life, **info}, indent=1))
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description="G71 true leaf + breaks")
    ap.add_argument("plant")
    ap.add_argument("--genotype", required=True)
    ap.add_argument("--params", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    for k in ("--breaks", "--spread", "--shape", "--life", "--hang", "--photo"):
        ap.add_argument(k, type=Path, required=True)
    ap.add_argument("--variation", type=Path, default=g31.VARIATION)
    ap.add_argument("--posture", type=Path, default=g24.POSTURE)
    ap.add_argument("--development", type=Path, default=g24.DEVELOPMENT)
    a = ap.parse_args()
    load = lambda p: json.loads(p.read_text())
    days = [d for d, _ in g23.plant_scans(a.plant)]
    xmls = generate(a.plant, a.genotype, load(a.params)["parameters"], days, a.seed, a.out, load(a.variation), load(a.model),
                    load(a.breaks), load(a.spread), load(a.life), load(a.hang), load(a.photo), dev=load(a.development),
                    posture=a.posture)
    print(f"{len(xmls)} days -> {a.out}")


if __name__ == "__main__":
    main()
