"""G56: the development set for the generator (the user's choice, 2026-10-21): leave one plant out within reps 1-3.
Fold r holds out rep r of every genotype and trains on its other two plants; rep 4 is never touched.

Every model the generator uses is refitted on the fold's training plants only:
- growth: G48 (flowering stop, hybrid objective) per genotype on its two training plants;
- posture over time (G25) and development (G26) on all the fold's training plants;
- height spread (G51 estimate on the training plants) and each genotype's growth curve (G52);
- posture by rank and stage and length by stage (G53), calibrated on the training plants pooled.
Shared across folds, by necessity: the plant-variation spreads (G31; refitting them needs generated siblings
from extra growth fits per fold): data/g31_interim_variation.json, a population spread, not any plant's values.

The generator is G53 (on G52, G51's twist and fold, G50's alternation, G48's fit). Each held-out plant grows
from its own first scan over its own pre-tassel days, 5 seeds. The realism bar: per trait and stage, the generated
plant's gap to its real plant against the gap between the fold's two real training plants of each genotype.

    python scripts/g56_dev_folds.py STAGE FOLD [GENOTYPE ...] [--method g53|g57|g58|g58o|g59|g60|g60s|g61|g62|g63|g64|g65|g66|g67|g68|g69|g70|g71]
STAGE: fits | models | prep | calibrate | loss | count | genostage | breaks | generate | realism | all.  FOLD: 1-3.
Methods: g53 (default; generated plants in f<FOLD>/gen) and g57 (G53 + G46's gradual start-leaf loss, schedules
from the fold's training plants by the ``loss`` stage; in f<FOLD>/gen_g57, report g56_dev_f<FOLD>_g57_realism), and
g58 (G53 + each genotype's leaf emission calibrated on the training plants by the ``count`` stage, model_g58.json),
g59 (G58 + leaf breaks learned from the training plants' G55 refinement by the ``breaks`` stage, g59.json; its
realism report adds the share of leaves broken, generated against the held-out real plants as measured), g60 (G58 +
each genotype's length, droop and angle by stage calibrated on its training plants by the ``genostage`` stage,
model_g60.json).
Genotypes whose fold plants are not all consolidated are skipped (run again later; every stage resumes).
Outputs: data/g56_dev/f<FOLD>/, reports/g56_dev_f<FOLD>_realism.{json,md}.
"""
import json
import subprocess
import xml.etree.ElementTree as ET
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import g4d_pipeline as p1  # noqa: E402  (frozen: helpers only)
import growth_realism as gr  # noqa: E402

PY = sys.executable
OUT = ROOT / "data" / "g56_dev"
VARIATION = ROOT / "data" / "g31_interim_variation.json"
SEEDS = (0, 1, 2, 3, 4)
CAL_N, CAL_ROUNDS, COUNT_ROUNDS = 2, 3, 4
METHOD = "g53"
BREAKFILE = {"g62": "g61", "g64": "g63", "g65": "g63", "g66": "g63", "g67": "g63", "g68": "g63", "g69": "g63", "g70": "g63", "g71": "g63"}          # the break model file a method's report reads
MODULES = {"g53": "phenoparse.g53_stage_posture", "g57": "phenoparse.g57_gradual_loss",
           "g58": "phenoparse.g58_count_calibration", "g58o": "phenoparse.g58_count_calibration",
           "g59": "phenoparse.g59_leaf_breaks", "g60": "phenoparse.g60_genotype_stage",
           "g60s": "phenoparse.g60_genotype_stage", "g61": "phenoparse.g61_genotype_breaks",
           "g62": "phenoparse.g62_leaf_spread", "g63": "phenoparse.g63_break_timing",
           "g64": "phenoparse.g64_photo_shape", "g65": "phenoparse.g65_late_look",
           "g66": "phenoparse.g66_leaf_life", "g67": "phenoparse.g67_genotype_hang",
           "g68": "phenoparse.g68_hang_reach", "g69": "phenoparse.g69_hang_arc",
           "g70": "phenoparse.g70_true_leaf", "g71": "phenoparse.g71_true_leaf_breaks"}


def model_file(r: int) -> Path:
    if METHOD in ("g59", "g61", "g62", "g63", "g64", "g65", "g66", "g67", "g68", "g69", "g70", "g71"):   # breaks on the leading base: G60s when calibrated, else G58
        return d(r) / "model_g60s.json" if (d(r) / "model_g60s.json").exists() else d(r) / "model_g58.json"
    return d(r) / (f"model_{METHOD}.json" if METHOD in ("g58", "g58o", "g60", "g60s") else "model.json")


def gen_dir(r: int) -> Path:
    return d(r) / ("gen" if METHOD == "g53" else f"gen_{METHOD}")


def tag() -> str:
    return "" if METHOD == "g53" else f"_{METHOD}"


def split(r: int) -> tuple[dict, dict]:
    by_g = defaultdict(list)
    for p in p1.plants():
        rep = int(p1.replicate(p))
        if rep in (1, 2, 3):
            by_g[p1.genotype(p)].append(p)
    training, held = {}, {}
    for g, ps in sorted(by_g.items()):
        if len(ps) != 3 or not all(p1.consolidated(p) for p in ps):
            continue
        held[g] = next(p for p in ps if int(p1.replicate(p)) == r)
        training[g] = sorted(p for p in ps if int(p1.replicate(p)) != r)
    return training, held


def d(r: int) -> Path:
    out = OUT / f"f{r}"
    out.mkdir(parents=True, exist_ok=True)
    return out


def fit_path(r: int, g: str, training: list[str]) -> Path:
    return d(r) / "growth" / f"{g}_{'+'.join(training)}.json"


def run(cmd: list[str], log: Path) -> int:
    with open(log, "a") as f:
        f.write(" ".join(map(str, cmd)) + "\n")
        f.flush()
        return subprocess.run(list(map(str, cmd)), stdout=f, stderr=subprocess.STDOUT).returncode


def fits(r: int, only: list[str]) -> None:
    training, _ = split(r)
    (d(r) / "growth").mkdir(exist_ok=True)
    for g, t in training.items():
        if only and g not in only or fit_path(r, g, t).exists():
            continue
        code = run([PY, "-m", "phenoparse.g48_flowering_stop", "fit", *t, "--genotype", g, "--hybrid",
                    "--out-dir", d(r) / "growth"], d(r) / "fits.log")
        print(f"fold {r} fit {g}: exit {code}", flush=True)


def models(r: int, only: list[str]) -> None:
    training, _ = split(r)
    plants = sorted(p for t in training.values() for p in t)
    for name, mod in (("g25.json", "phenoparse.g25_posture_model"), ("g26.json", "phenoparse.g26_development")):
        if not (d(r) / name).exists():
            code = run([PY, "-m", mod, *plants, "--out", d(r) / name], d(r) / "models.log")
            print(f"fold {r} {name} on {len(plants)} plants: exit {code}", flush=True)


def prep(r: int, only: list[str]) -> None:
    from phenoparse import g51_height_shape as g51, g52_growth_curve as g52
    training, _ = split(r)
    path = d(r) / "model.json"
    m = json.loads(path.read_text()) if path.exists() else {"genotypes": {}}
    plants = sorted(p for t in training.values() for p in t)
    if "height_sd" not in m:
        e = g51.estimate(only=set(plants))
        m.update({"height_sd": e["height_sd"], "height_df": e["height_df"], "height_plants": plants})
    for g, t in training.items():
        if g not in m["genotypes"]:
            m["genotypes"][g] = {"curve": g52.curve(t)}
    path.write_text(json.dumps(m, indent=1))
    print(f"fold {r}: height spread {m['height_sd']:.3f} (df {m['height_df']}), curves for {len(m['genotypes'])} genotypes")


def calibrate(r: int, only: list[str]) -> None:
    training, _ = split(r)
    sets = [f"{g}:{'+'.join(t)}:{fit_path(r, g, t)}" for g, t in training.items() if fit_path(r, g, t).exists()]
    code = run([PY, "-m", "phenoparse.g53_stage_posture", "calibrate", "--model", d(r) / "model.json", "--work",
                d(r) / "calibration", "--n", CAL_N, "--rounds", CAL_ROUNDS, "--variation", VARIATION,
                "--posture", d(r) / "g25.json", "--development", d(r) / "g26.json", "--set", *sets], d(r) / "calibrate.log")
    print(f"fold {r} calibration on {len(sets)} genotypes: exit {code}", flush=True)


def loss(r: int, only: list[str]) -> None:
    training, _ = split(r)
    plants = sorted(p for t in training.values() for p in t)
    if not (d(r) / "g46.json").exists():
        code = run([PY, "-m", "phenoparse.g46_genotype_calibration", "estimate", "--training", *plants, "--out", d(r) / "g46.json"],
                   d(r) / "loss.log")
        print(f"fold {r} loss schedules on {len(plants)} plants: exit {code}", flush=True)


def count(r: int, only: list[str]) -> None:
    from phenoparse import g58_count_calibration as g58
    training, _ = split(r)
    path = model_file(r)
    if not path.exists():
        m = json.loads((d(r) / "model.json").read_text())
        if METHOD == "g58o":
            m["first_seen"] = g58.first_seen(sorted(p for t in training.values() for p in t))
        path.write_text(json.dumps(m, indent=1))
    sets = [f"{g}:{'+'.join(t)}:{fit_path(r, g, t)}" for g, t in training.items() if fit_path(r, g, t).exists()]
    code = run([PY, "-m", "phenoparse.g58_count_calibration", "calibrate", "--model", path, "--work", d(r) / f"count{tag()}",
                "--n", CAL_N, "--rounds", COUNT_ROUNDS, "--variation", VARIATION, "--posture", d(r) / "g25.json",
                "--development", d(r) / "g26.json", "--set", *sets], d(r) / f"count{tag()}.log")
    print(f"fold {r} emission calibration on {len(sets)} genotypes: exit {code}", flush=True)


def genostage(r: int, only: list[str]) -> None:
    training, _ = split(r)
    path = d(r) / "model_g60.json"
    if not path.exists():
        path.write_text((d(r) / "model_g58.json").read_text())
    sets = [f"{g}:{'+'.join(t)}:{fit_path(r, g, t)}" for g, t in training.items() if fit_path(r, g, t).exists()]
    code = run([PY, "-m", "phenoparse.g60_genotype_stage", "calibrate", "--model", path, "--work", d(r) / "genostage",
                "--n", CAL_N, "--rounds", CAL_ROUNDS, "--variation", VARIATION, "--posture", d(r) / "g25.json",
                "--development", d(r) / "g26.json", "--set", *sets], d(r) / "genostage.log")
    print(f"fold {r} genotype-stage calibration on {len(sets)} genotypes: exit {code}", flush=True)
    code = run([PY, "-m", "phenoparse.g60_genotype_stage", "keep", "--model", path, "--out", d(r) / "model_g60s.json",
                "--set", *sets], d(r) / "genostage.log")
    print(f"fold {r} shrunk genotype-stage model (g60s): exit {code}", flush=True)


def breaks(r: int, only: list[str]) -> None:
    training, _ = split(r)
    plants = sorted(p for t in training.values() for p in t)
    m = METHOD if METHOD in ("g61", "g63") else "g59"
    code = run([PY, "-m", MODULES[m], "estimate", "--plants", *plants, "--out", d(r) / f"{m}.json"],
               d(r) / f"breaks{'' if m == 'g59' else '_' + m}.log")
    print(f"fold {r} break model on {len(plants)} plants: exit {code}", flush=True)


def spread(r: int, only: list[str]) -> None:
    """G62's leaf-spread maps: the training plants' reconstructions against their generated copies (G60's
    genotype-stage calibration rounds, last round)."""
    training, _ = split(r)
    plants = sorted(p for t in training.values() for p in t)
    last = sorted((d(r) / "genostage").glob("round*"))[-1]
    code = run([PY, "-m", MODULES["g62"], "calibrate", "--out", d(r) / "g62.json", "--real", *plants,
                "--generated", *sorted(last.glob("*_0*"))], d(r) / "spread.log")
    print(f"fold {r} G62 spread maps ({last.name}): exit {code}", flush=True)


def photoshape(r: int, only: list[str]) -> None:
    """G64's photo - reconstruction midrib differences, from the training plants' skeleton pairs."""
    training, _ = split(r)
    plants = sorted(p for t in training.values() for p in t)
    gen = sorted((d(r) / "breakcal").glob("*_s*"))          # G63 training plants (G62 applied; breaks left out)
    code = run([PY, "-m", MODULES["g64"], "estimate", "--plants", *plants, "--generated", *gen, "--out", d(r) / "g64.json"],
               d(r) / "photoshape.log")
    print(f"fold {r} G64 photo shape: exit {code}", flush=True)


def life(r: int, only: list[str]) -> None:
    """G66's leaf-life shifts: the training plants grown with G65 (seed 0) against their reconstructions, by leaf age."""
    training, _ = split(r)
    for g, ps in training.items():
        fit = fit_path(r, g, ps)
        if not fit.exists():
            continue
        for p in ps:
            out = d(r) / "lifecal" / f"{p}_s0"
            if not (out / "g65.json").exists():
                run([PY, "-m", MODULES["g65"], p, "--breaks", d(r) / "g63.json", "--spread", d(r) / "g62.json",
                     "--shape", d(r) / "g64.json", "--genotype", g, "--params", fit, "--seed", 0, "--out", out,
                     "--model", d(r) / "model_g60s.json", "--variation", VARIATION, "--posture", d(r) / "g25.json",
                     "--development", d(r) / "g26.json"], d(r) / "lifecal.log")
    plants = sorted(p for t in training.values() for p in t)
    code = run([PY, "-m", MODULES["g66"], "calibrate", "--real", *plants, "--generated",
                *sorted((d(r) / "lifecal").glob("*_s0")), "--out", d(r) / "g66.json"], d(r) / "life.log")
    print(f"fold {r} G66 leaf-life shifts: exit {code}", flush=True)


def hang(r: int, only: list[str]) -> None:
    """G67's per-genotype hang: the training plants grown with G65 (lifecal/, seed 0) + G66, against their photos."""
    training, _ = split(r)
    sets = []
    for g, ps in training.items():
        dirs = [d(r) / "lifecal" / f"{p}_s0" for p in ps]
        if all((x / "g65.json").exists() for x in dirs):
            sets.append(f"{g}:{'+'.join(ps)}:{'+'.join(map(str, dirs))}")
    code = run([PY, "-m", MODULES["g67"], "calibrate", "--set", *sets, "--life", d(r) / "g66.json", "--out", d(r) / "g67.json"],
               d(r) / "hang.log")
    print(f"fold {r} G67 genotype hang: exit {code}", flush=True)


def reach(r: int, only: list[str]) -> None:
    """G68's per-genotype hanging tips: the tips the training plants' photos show beyond their rig skeletons, spread over
    the same plants grown with G65 (lifecal/, seed 0) + G66 by leaf maturity."""
    training, _ = split(r)
    sets = []
    for g, ps in training.items():
        dirs = [d(r) / "lifecal" / f"{p}_s0" for p in ps]
        if all((x / "g65.json").exists() for x in dirs):
            sets.append(f"{g}:{'+'.join(ps)}:{'+'.join(map(str, dirs))}")
    code = run([PY, "-m", MODULES["g68"], "calibrate", "--set", *sets, "--life", d(r) / "g66.json", "--out", d(r) / "g68.json"],
               d(r) / "reach.log")
    print(f"fold {r} G68 hang and reach: exit {code}", flush=True)


def arc(r: int, only: list[str]) -> None:
    """G69's per-genotype hang and edge waves: the training plants grown with G60 + G62 (arccal/, seed 0) + G66 + G69 +
    G63, against their photos' outline (scripts/g69_photo_shape.py)."""
    training, _ = split(r)
    sets = []
    for g, ps in training.items():
        fit = fit_path(r, g, ps)
        if only and g not in only or not fit.exists():
            continue
        dirs = [d(r) / "arccal" / f"{p}_s0" for p in ps]
        for p, x in zip(ps, dirs):
            if not (x / "g69_train.json").exists():
                run([PY, "-m", MODULES["g69"], "train", p, "--genotype", g, "--params", fit, "--spread", d(r) / "g62.json",
                     "--model", d(r) / "model_g60s.json", "--seed", 0, "--out", x, "--variation", VARIATION,
                     "--posture", d(r) / "g25.json", "--development", d(r) / "g26.json"], d(r) / "arccal.log")
        if all((x / "g69_train.json").exists() for x in dirs):
            sets.append(f"{g}:{'+'.join(ps)}:{'+'.join(map(str, dirs))}")
    code = run([PY, "-m", MODULES["g69"], "calibrate", "--set", *sets, "--life", d(r) / "g66.json", "--tips", d(r) / "g68.json",
                "--breaks", d(r) / "g63.json", "--out", d(r) / "g69.json"], d(r) / "arc.log")
    print(f"fold {r} G69 hang arc: exit {code}", flush=True)


def breakcal(r: int, only: list[str]) -> None:
    """G63's overall break rate, on the training plants only: each grown from its own first scan (seeds 0, 1) with
    the fold's models; scale = confirmed breaks on the real training plants / leaves broken on the generated ones
    (the per-genotype and per-stage pattern is G63's; this sets its level)."""
    from phenoparse import g61_genotype_breaks as g61
    training, _ = split(r)
    model = json.loads((d(r) / "g63.json").read_text())
    model["scale"] = 1.
    (d(r) / "g63_cal.json").write_text(json.dumps(model, indent=1))
    real = gen = 0.
    for g, ps in training.items():
        fit = fit_path(r, g, ps)
        if not fit.exists():
            continue
        real += sum(v[3] for v in g61.counts(ps, np.asarray(model["share"])).values())
        for p in ps:
            for s in (0, 1):
                out = d(r) / "breakcal" / f"{p}_s{s}"
                if not (out / "g63.json").exists():
                    run([PY, "-m", MODULES["g63"], p, "--breaks", d(r) / "g63_cal.json", "--spread", d(r) / "g62.json",
                         "--genotype", g, "--params", fit, "--seed", s, "--out", out, "--model", model_file(r),
                         "--variation", VARIATION, "--posture", d(r) / "g25.json", "--development", d(r) / "g26.json"],
                        d(r) / "breakcal.log")
                gen += json.loads((out / "g59.json").read_text())["n_broken"] / 2
    m = json.loads((d(r) / "g63.json").read_text())
    m["scale"] = real / max(gen, 1.)
    m["scale_calibration"] = {"real_confirmed": real, "generated_broken": gen}
    (d(r) / "g63.json").write_text(json.dumps(m, indent=1))
    print(f"fold {r} G63 break level: real {real:.0f} vs generated {gen:.1f} on the training plants -> scale {m['scale']:.2f}", flush=True)


def broken_share(r: int, held: dict) -> list[str]:
    """Share of visible leaves broken by stage: generated (G59) against the held-out real plants as measured."""
    from phenoparse import g59_leaf_breaks as g59
    real = g59.estimate(sorted(held.values()))
    real_by = [sum(a * b for a, b in zip(sh, n)) / max(sum(n), 1) for sh, n in zip(real["share"], real["readings"])]
    gen = [[0, 0] for _ in g59.STAGES]
    for h in held.values():
        for s in SEEDS:
            out = gen_dir(r) / f"{h}_s{s}"
            if not (out / "g59.json").exists():
                continue
            for day_dir in out.glob("day_*"):
                day = float(day_dir.name[4:])
                leaves = list(ET.parse(day_dir / "plant.xml").getroot().iter("leaf"))
                vis = [l for l in leaves if float(l.get("leafLength")) >= g59.MIN_LEN]
                st = g59.stage_of(day)
                gen[st][0] += sum(l.get("breakPos") is not None for l in vis)
                gen[st][1] += len(vis)
    lines = ["", "Leaves broken (share of visible leaves): generated vs the held-out real plants as measured (confirmed, "
             "kept broken; the real share is shrunk toward the stage mean as in the model). The measured share is a lower "
             f"bound (most short hanging ends are missed); the generator uses {json.loads((d(r) / f"{BREAKFILE.get(METHOD, METHOD)}.json").read_text()).get('scale', 1.):g}x it.", "",
             "| stage | real held-out | generated |", "|---|---|---|"]
    for i, name in enumerate(gr.STAGES):
        lines.append(f"| {name} | {real_by[i]:.1%} | {gen[i][0] / max(gen[i][1], 1):.1%} |")
    from phenoparse import g61_genotype_breaks as g61
    c = g61.counts(sorted(held.values()), np.asarray(real["share"]))
    fac = json.loads((d(r) / f"{BREAKFILE.get(METHOD, METHOD)}.json").read_text()).get("genotype", {})
    lines += ["", "Breaks per plant by genotype: confirmed on the held-out real plant (measured, a lower bound) vs "
              "generated (mean over seeds, all leaves broken by its last day)" + ("; factor: the genotype's break-rate "
              "multiplier from its training plants" if fac else ""), "",
              "| genotype | real held-out | generated |" + (" factor |" if fac else ""), "|---|---|---|" + ("---|" if fac else "")]
    for g, h in sorted(held.items(), key=lambda x: -c.get(x[0], [0, 0, 0, 0])[3]):
        n = [json.loads((gen_dir(r) / f"{h}_s{s}" / "g59.json").read_text())["n_broken"] for s in SEEDS
             if (gen_dir(r) / f"{h}_s{s}" / "g59.json").exists()]
        lines.append(f"| {g} | {c.get(g, [0, 0, 0, 0])[3]} | {np.mean(n) if n else float('nan'):.1f} |"
                     + (f" {fac.get(g, 1.):.2f} |" if fac else ""))
    return lines


def generate(r: int, only: list[str]) -> None:
    training, held = split(r)
    for g, h in held.items():
        fit = fit_path(r, g, training[g])
        if only and g not in only or not fit.exists():
            continue
        for s in SEEDS:
            out = gen_dir(r) / f"{h}_s{s}"
            if (out / f"{METHOD}.json").exists():
                continue
            extra = {"g57": ["--loss-model", d(r) / "g46.json"], "g59": ["--breaks", d(r) / "g59.json"],
                     "g61": ["--breaks", d(r) / "g61.json"],
                     "g62": ["--breaks", d(r) / "g61.json", "--spread", d(r) / "g62.json"],
                     "g63": ["--breaks", d(r) / "g63.json", "--spread", d(r) / "g62.json"],
                     "g64": ["--breaks", d(r) / "g63.json", "--spread", d(r) / "g62.json",
                             "--shape", d(r) / "g64.json"],
                     "g65": ["--breaks", d(r) / "g63.json", "--spread", d(r) / "g62.json",
                             "--shape", d(r) / "g64.json"],
                     "g66": ["--breaks", d(r) / "g63.json", "--spread", d(r) / "g62.json",
                             "--shape", d(r) / "g64.json", "--life", d(r) / "g66.json"],
                     "g67": ["--breaks", d(r) / "g63.json", "--spread", d(r) / "g62.json", "--shape", d(r) / "g64.json",
                             "--life", d(r) / "g66.json", "--hang", d(r) / "g67.json"],
                     "g68": ["--breaks", d(r) / "g63.json", "--spread", d(r) / "g62.json", "--shape", d(r) / "g64.json",
                             "--life", d(r) / "g66.json", "--hang", d(r) / "g68.json"],
                     "g69": ["--breaks", d(r) / "g63.json", "--spread", d(r) / "g62.json", "--shape", d(r) / "g64.json",
                             "--life", d(r) / "g66.json", "--hang", d(r) / "g69.json"],
                     "g70": ["--breaks", d(r) / "g63.json", "--spread", d(r) / "g62.json", "--shape", d(r) / "g64.json",
                             "--life", d(r) / "g66.json", "--hang", d(r) / "g69.json", "--photo", d(r) / "g70.json"],
                     "g71": ["--breaks", d(r) / "g63.json", "--spread", d(r) / "g62.json", "--shape", d(r) / "g64.json",
                             "--life", d(r) / "g66.json", "--hang", d(r) / "g69.json", "--photo", d(r) / "g70.json"]}.get(METHOD, [])
            code = run([PY, "-m", MODULES[METHOD], h, *extra, "--genotype", g, "--params", fit, "--seed", s,
                        "--out", out, "--model", model_file(r), "--variation", VARIATION,
                        "--posture", d(r) / "g25.json", "--development", d(r) / "g26.json"], d(r) / f"generate{tag()}.log")
            print(f"fold {r} {h} seed {s}: exit {code}", flush=True)


def realism(r: int, only: list[str]) -> None:
    from phenoparse import g23_growth_fit as g23
    training, held = split(r)
    pairs, rows = [], []
    for g, (a, b) in ((g, t) for g, t in training.items() if len(t) == 2):
        sa = {f.name.split("_")[2]: (x, f) for x, f in g23.plant_scans(a)}
        sb = {f.name.split("_")[2]: (x, f) for x, f in g23.plant_scans(b)}
        dates = sorted(set(sa) & set(sb))
        if len(dates) >= 5:
            pairs.append({"genotype": g, "gaps": gr.stage_gaps([sa[x][0] for x in dates], [gr.traits(sa[x][1] / "plant.xml") for x in dates],
                                                               [gr.traits(sb[x][1] / "plant.xml") for x in dates])})
    for g, h in held.items():
        for s in SEEDS:
            out = gen_dir(r) / f"{h}_s{s}"
            if not (out / "generation.json").exists():
                continue
            days = json.loads((out / "generation.json").read_text())["days"]
            real = [gr.traits(f / "plant.xml") for _, f in g23.plant_scans(h)[:len(days)]]
            # G69 (and G70) write plant_seen.xml: the plant as the reconstruction would read it (no whorl or held dying leaves,
            # no hanging tips, reconstructed width), which is what the yardstick's reconstructions are
            seen = lambda f: f / "plant_seen.xml" if (f / "plant_seen.xml").exists() else f / "plant.xml"
            gen = [gr.traits(seen(out / f"day_{x:05.1f}")) for x in days]
            rows.append({"plant": h, "seed": s, "gaps": gr.stage_gaps(days, gen, real)})
    # the bar's own reference: a real training sibling in place of the generated plant, date-matched to the held-out
    # plant (with one held-out plant per genotype, a real sibling passes only 9-10 of 18 on folds 1-2)
    sib = []
    for g, h in held.items():
        sh = {f.name.split("_")[2]: (x, f) for x, f in g23.plant_scans(h)}
        for t in training[g]:
            st = {f.name.split("_")[2]: (x, f) for x, f in g23.plant_scans(t)}
            dates = sorted(set(sh) & set(st))
            if len(dates) >= 5:
                sib.append({"gaps": gr.stage_gaps([sh[x][0] for x in dates], [gr.traits(st[x][1] / "plant.xml") for x in dates],
                                                  [gr.traits(sh[x][1] / "plant.xml") for x in dates])})
    ref, got, sref = gr.pooled(pairs), gr.pooled(rows), gr.pooled(sib)
    lines = [f"# Fold {r} ({METHOD}): does a generated plant grow like the real one?", "",
             f"Held out: rep {r} of {len(held)} genotypes ({len(rows)} generated sequences). Yardstick: {len(pairs)} pairs of the "
             "fold's two training plants per genotype. **bold** = passes. Real sibling: a training plant in place of the generated "
             "one, against the same held-out plant (the bar's reference; * = generated at or under it).", "",
             "| stage | trait | real pair | generated | real sibling |", "|---|---|---|---|---|"]
    n = ns = ng = 0
    for st in gr.STAGES:
        for k, (name, unit) in gr.TRAITS.items():
            ok = got[st][k] <= ref[st][k]
            n += ok
            sok, gok = sref[st][k] <= ref[st][k], got[st][k] <= sref[st][k]
            ns += sok
            ng += gok
            lines.append(f"| {st} | {name}{f' ({unit})' if unit else ''} | {ref[st][k]:.1f} | {'**' if ok else ''}{got[st][k]:.2f}{'**' if ok else ''}"
                         f"{' *' if gok else ''} | {'**' if sok else ''}{sref[st][k]:.2f}{'**' if sok else ''} |")
    lines += ["", f"Passes: {n}/{len(gr.STAGES) * len(gr.TRAITS)} (a real sibling: {ns}); generated at or under the real "
              f"sibling: {ng}/{len(gr.STAGES) * len(gr.TRAITS)}"]
    if METHOD in ("g59", "g61", "g62", "g63", "g64", "g65", "g66", "g67", "g68", "g69", "g70", "g71"):
        lines += broken_share(r, held)
    (ROOT / "reports" / f"g56_dev_f{r}{tag()}_realism.json").write_text(json.dumps({"yardstick": ref, "generated": got, "pairs": pairs,
                                                                             "rows": rows, "passes": n, "sibling": sref,
                                                                             "sibling_passes": ns, "at_or_under_sibling": ng}, indent=1))
    (ROOT / "reports" / f"g56_dev_f{r}{tag()}_realism.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def photoleaf(r: int, only: list[str]) -> None:
    """G70: the fold's photo-leaf samples (scripts/g70_shape_table.py output) from its training plants only."""
    training, _ = split(r)
    plants = [p for g, t in training.items() if not only or g in only for p in t]
    run([PY, "-m", MODULES["g70"], "model", "--fold-shapes", ROOT / "reports" / "g70_shapes.json", "--plants", *plants,
         "--out", d(r) / "g70.json"], d(r) / "photoleaf.log")


STAGES = {"fits": fits, "models": models, "prep": prep, "calibrate": calibrate, "loss": loss, "count": count,
          "genostage": genostage, "breaks": breaks, "spread": spread, "breakcal": breakcal, "photoshape": photoshape, "life": life, "hang": hang, "reach": reach, "arc": arc, "photoleaf": photoleaf, "generate": generate, "realism": realism}

if __name__ == "__main__":
    args = sys.argv[1:]
    if "--method" in args:
        i = args.index("--method")
        METHOD = args[i + 1]
        del args[i:i + 2]
    stage, r, only = args[0], int(args[1]), args[2:]
    for name in (list(STAGES) if stage == "all" else [stage]):
        STAGES[name](r, only)
