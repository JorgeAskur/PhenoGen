"""The 4D generator's run over all 80 greenhouse plants, stage by stage, as reconstructions arrive.

Replicates 1-3 of each genotype train the generator; replicate 4 is held out and only grown
(from its own first scan) and compared. Every stage skips work already done, so it can be
called again and again (and ``--max`` keeps one call short). Stages:

    status                     what is ready and done, per genotype
    consolidate [PLANT ...]    G21 on every plant whose scans are all reconstructed (or failed)
    growth [GENOTYPE ...]      G23 (hybrid) on a genotype's training plants, once all are consolidated
    models                     G25 posture + G26 development on all consolidated training plants
    generate [PLANT ...]       G24: grow each held-out plant from its first scan, with its genotype's models
    views [PLANT ...]          real vs generated pages for the held-out plants
    synth [SEQUENCE ...]       carve synthetic scans (G19) of generated plants: held-out plants every
                               --every days, new plants every --every-new days
    resynth                    reconstruct the synthetic scans with frozen PhenoFrame (a fit process:
                               refused while the greenhouse run is unfinished, unless --force;
                               --worker K --workers N splits them as the greenhouse run does)
    new [GENOTYPE ...]         new plants of a genotype (--count each): each starts from the first-scan
                               seedling of one of its training plants, in turn, and grows one descriptor
                               a day over the genotype's median days before the tassel

The approved seven-plant models in reports/ are not touched: models, fits and generated
plants of this run go to data/g4d_pipeline/. Each step runs as its own process, one at a
time, logged to data/g4d_pipeline/log.jsonl (stage, item, seconds, exit code).

usage (from the repository root):
    python scripts/g4d_pipeline.py STAGE [ITEMS ...] [--max N] [--seed S] [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
import g4d_reconstruct_all as recon  # noqa: E402

PY = sys.executable
OUT = Path("data/g4d_pipeline")
FITS = OUT / "growth"
POSTURE = OUT / "g25_posture_model.json"
DEVELOPMENT = OUT / "g26_development.json"
GENERATED = OUT / "generated"
NEW = OUT / "new"
SYNTH = OUT / "synth"                  # synthetic scans: SYNTH/<sequence>/day_XXX.X/plant_mesh.obj
SYNTH_RECON = OUT / "synth_recon"      # their reconstructions, same layout
LOG = OUT / "log.jsonl"
HELD_OUT = "4"                         # the replicate kept out of every fit


def replicate(plant: str) -> str:
    return plant.split("-")[-1]


def genotype(plant: str) -> str:
    return plant.split("-")[2]


def plants() -> dict[str, list]:
    """plant -> its scans (realdata sessions), in the reconstruction run's order.
    Without the raw greenhouse folder (REAL_ROOT), the plant list comes from the consolidated reports, with no scans:
    enough for the train / held-out split, which reads only the names."""
    import re
    from phenoparse.r74_real_comparison import REAL_ROOT
    if not Path(REAL_ROOT).is_dir():
        names = (f.stem[len("g21_consolidated_"):] for f in sorted(Path(ROOT / "reports").glob("g21_consolidated_*.json")))
        return {p: [] for p in names if re.fullmatch(r"\d+-\d+-[^-]+-\d+", p)}
    by = defaultdict(list)
    for s in recon.ordered()[0]:
        by[s.plant].append(s)
    return dict(by)


def reconstructed(scans, failed: set[str]) -> tuple[int, int]:
    """(scans reconstructed, scans reconstructed or failed)."""
    done = sum((recon.OUT / s.path.name / "plant.xml").exists() for s in scans)
    return done, done + sum(s.path.name in failed for s in scans)


def consolidated(plant: str) -> bool:
    return Path(f"reports/g21_consolidated_{plant}.json").exists()


SYNTH_SEED = 100000                    # reconstruction seeds of synthetic scans (real scans use 0..4164)


def synth_sources(items: list[str], every: int, every_new: int) -> list[tuple[Path, int]]:
    """Generated sequences to scan: held-out plants and new plants (all, or the named ones)."""
    seqs = [(d, every) for d in sorted(GENERATED.glob("*_seed*"))] + [(d, every_new) for d in sorted(NEW.glob("*_*"))]
    return [(d, e) for d, e in seqs if not items or d.name in items]


def days_before_tassel(plant: str, cut: dict) -> float:
    """Days from the plant's first scan to its last scan before the tassel cut."""
    rep = json.loads(Path(f"reports/g21_consolidated_{plant}.json").read_text())
    days = [r["day"] for r in rep["raw"].values()][:cut[plant]["scans_before_tassel"]]
    return days[-1] - days[0]


def fit_path(g: str, training: list[str]) -> Path:
    return FITS / f"{g}_{'+'.join(training)}.json"


def run(stage: str, item: str, cmd: list[str], dry: bool) -> int:
    print(f"[{stage}] {item}: {' '.join(cmd)}", flush=True)
    if dry:
        return 0
    t = time.time()
    code = subprocess.run(cmd).returncode
    OUT.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as f:
        f.write(json.dumps({"stage": stage, "item": item, "seconds": round(time.time() - t, 1), "exit": code,
                            "when": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")
    if code:
        print(f"[{stage}] {item}: exit {code}", flush=True)
    return code


def training_of(by_plant: dict, g: str) -> list[str]:
    return sorted(p for p in by_plant if genotype(p) == g and replicate(p) != HELD_OUT)


def status(by_plant: dict) -> None:
    failed = recon.failed_names()
    rows = defaultdict(list)
    for p, scans in by_plant.items():
        done, settled = reconstructed(scans, failed)
        mark = "C" if consolidated(p) else ("r" if settled == len(scans) else f"{done}/{len(scans)}")
        rows[genotype(p)].append(f"{replicate(p)}:{mark}")
    print("per genotype, replicate:state (C consolidated, r ready to consolidate, n/m scans reconstructed)")
    for g in sorted(rows):
        training = training_of(by_plant, g)
        fit = "fit" if fit_path(g, training).exists() else "-"
        print(f"  {g:8s} {' '.join(sorted(rows[g]))}   growth {fit}")
    held = [p for p in by_plant if replicate(p) == HELD_OUT]
    print(f"models: posture {'yes' if POSTURE.exists() else 'no'}, development {'yes' if DEVELOPMENT.exists() else 'no'};"
          f" generated {sum((GENERATED / f'{p}_seed0').exists() for p in held)} of {len(held)} held-out plants")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=["status", "consolidate", "growth", "models", "generate", "views", "new",
                                      "synth", "resynth"])
    ap.add_argument("items", nargs="*", help="plants or genotypes (default: all that are due)")
    ap.add_argument("--max", type=int, default=0, help="do at most this many items")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--count", type=int, default=3, help="new plants per genotype")
    ap.add_argument("--every", type=int, default=2, help="synth: every n-th day of a held-out plant")
    ap.add_argument("--every-new", type=int, default=3, help="synth: every n-th day of a new plant")
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    by_plant = plants()
    if a.stage == "status":
        return status(by_plant)
    todo: list[tuple[str, list[str]]] = []
    if a.stage == "consolidate":
        failed = recon.failed_names()
        for p in a.items or sorted(by_plant, key=lambda q: (replicate(q), q)):
            scans = by_plant[p]
            if not consolidated(p) and reconstructed(scans, failed)[1] == len(scans):
                todo.append((p, [PY, "-m", "phenoparse.g21_consolidate", p]))
    elif a.stage == "growth":
        FITS.mkdir(parents=True, exist_ok=True)
        for g in a.items or sorted({genotype(p) for p in by_plant}):
            training = training_of(by_plant, g)
            if fit_path(g, training).exists() or not all(consolidated(p) for p in training):
                continue
            todo.append((g, [PY, str(ROOT / "scripts" / "g4d_pipeline.py"), "_growth", g, *training]))
    elif a.stage == "models":
        training = sorted(p for p in by_plant if replicate(p) != HELD_OUT and consolidated(p))
        missing = len([p for p in by_plant if replicate(p) != HELD_OUT]) - len(training)
        if missing and not a.items:
            sys.exit(f"{missing} training plants not consolidated yet (pass 'now' to fit on the {len(training)} that are)")
        todo.append(("posture", [PY, "-m", "phenoparse.g25_posture_model", *training, "--out", str(POSTURE)]))
        todo.append(("development", [PY, "-m", "phenoparse.g26_development", *training, "--out", str(DEVELOPMENT)]))
    elif a.stage == "generate":
        for p in a.items or sorted(q for q in by_plant if replicate(q) == HELD_OUT):
            g = genotype(p)
            fit = fit_path(g, training_of(by_plant, g))
            out = GENERATED / f"{p}_seed{a.seed}"
            if out.exists() or not (consolidated(p) and fit.exists() and POSTURE.exists() and DEVELOPMENT.exists()):
                continue
            todo.append((p, [PY, "-m", "phenoparse.g24_generator", p, "--genotype", g, "--params", str(fit),
                             "--seed", str(a.seed), "--out", str(out), "--posture", str(POSTURE),
                             "--development", str(DEVELOPMENT)]))
    elif a.stage == "views":
        for p in a.items or sorted(q for q in by_plant if replicate(q) == HELD_OUT):
            gen = GENERATED / f"{p}_seed{a.seed}"
            if not gen.exists() or Path(f"reports/g24_compare_view_{p}.html").exists():
                continue
            todo.append((p, [PY, str(ROOT / "scripts" / "g21_compare_view.py"), p]))
            todo.append((p, [PY, str(ROOT / "scripts" / "g24_compare_view.py"), p, str(gen)]))
    elif a.stage == "new":
        cut = json.loads(Path("data/g4d_tassel.json").read_text())
        for g in a.items or sorted({genotype(p) for p in by_plant}):
            training = training_of(by_plant, g)
            fit = fit_path(g, training)
            if not (fit.exists() and POSTURE.exists() and DEVELOPMENT.exists() and all(consolidated(p) for p in training)):
                continue
            span = sorted(days_before_tassel(p, cut) for p in training)[len(training) // 2]
            for k in range(a.count):
                donor, out = training[k % len(training)], NEW / f"{g}_{a.seed + k:03d}"
                if out.exists():
                    continue
                todo.append((out.name, [PY, "-m", "phenoparse.g24_generator", donor, "--genotype", g, "--params", str(fit),
                                        "--seed", str(1000 + a.seed + k), "--span", f"{span:.0f}", "--out", str(out),
                                        "--posture", str(POSTURE), "--development", str(DEVELOPMENT)]))
    elif a.stage == "synth":
        for seq_dir, every in synth_sources(a.items, a.every, a.every_new):
            for k, day in enumerate(sorted(seq_dir.glob("day_*"))):
                out = SYNTH / seq_dir.name / day.name
                if k % every == 0 and not (out / "plant_mesh.obj").exists() and (day / "plant.obj").exists():
                    todo.append((f"{seq_dir.name}/{day.name}",
                                 [PY, "-m", "phenoparse.g19_synthetic_scan", "make", str(day / "plant.xml"), str(out)]))
    elif a.stage == "resynth":
        scans, _ = recon.ordered()
        done = sum((recon.OUT / sc.path.name / "plant.xml").exists() for sc in scans) + len(recon.failed_names())
        if done < len(scans) and not a.force:
            sys.exit(f"greenhouse run unfinished ({done} of {len(scans)}): the two fit slots are in use (--force to override)")
        synth = sorted(SYNTH.glob("*/day_*"))
        for i, scan in enumerate(synth):
            out = SYNTH_RECON / scan.parent.name / scan.name
            if i % a.workers == a.worker and not (out / "plant.xml").exists():
                todo.append((f"{scan.parent.name}/{scan.name}",
                             [PY, "-m", "phenoparse.reconstruct", str(scan), str(out), "--seed", str(SYNTH_SEED + i)]))
    if a.max:
        todo = todo[:a.max * (2 if a.stage == "views" else 1)]
    if not todo:
        print(f"[{a.stage}] nothing due")
    for item, cmd in todo:
        run(a.stage, item, cmd, a.dry_run)


def growth(g: str, training: list[str]) -> None:
    """G23 (hybrid) on a genotype's training plants, its result kept under data/g4d_pipeline/growth."""
    from phenoparse import g23_growth_fit as g23
    code = subprocess.run([PY, "-m", "phenoparse.g23_growth_fit", *training, "--genotype", g, "--hybrid"]).returncode
    src = g23.OUT / f"{g}_{'+'.join(training)}.json"
    if code or not src.exists():
        sys.exit(code or 1)
    fit_path(g, training).write_text(src.read_text())


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "_growth":
        growth(sys.argv[2], sys.argv[3:])
    else:
        main()
