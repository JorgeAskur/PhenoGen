"""G70 final run: the generator the user kept (2026-10-24: "no, lets keep g70"; G70 approved 10-23, "i think they look
ok now"), trained on replicates 1-3 of every genotype and tested on replicate 4, which no development step has touched.

The same stages as the development folds (scripts/g56_dev_folds.py, imported and run unchanged), with two differences:
- the split: every genotype's three rep 1-3 plants train, its rep-4 plant is held out (a genotype is skipped until all
  four are consolidated);
- the realism yardstick: with three training plants, every pair of them (three per genotype), and as the real-sibling
  reference each of the three in place of the generated plant against the held-out plant.
Outputs: data/g70_final/f4/, reports/g70_final_realism.{json,md}. Frozen before any held-out result:
scripts/g70_freeze.py verify.

    python scripts/g70_final.py STAGE [GENOTYPE ...]
STAGE: one of g56_dev_folds' stages (each run with the method that owns it, below), or "all" for the whole chain.
"""
import json
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import g56_dev_folds as h  # noqa: E402

FOLD = 4
h.OUT = ROOT / "data" / "g70_final"
REPORT = ROOT / "reports" / "g70_final_realism"
# stage -> the method the development folds ran it with (the method picks model files and calibration targets)
CHAIN = [("fits", "g53"), ("models", "g53"), ("prep", "g53"), ("calibrate", "g53"), ("count", "g58"),
         ("genostage", "g60"), ("breaks", "g63"), ("spread", "g63"), ("breakcal", "g63"), ("photoshape", "g64"),
         ("life", "g66"), ("reach", "g68"), ("arc", "g69"), ("photoleaf", "g70"), ("generate", "g70"),
         ("generate", "g70"), ("realism", "g70")]                  # generate twice: a pass retries low-memory failures


def split(r: int) -> tuple[dict, dict]:
    by_g = defaultdict(list)
    for p in h.p1.plants():
        by_g[h.p1.genotype(p)].append(p)
    training, held = {}, {}
    for g, ps in sorted(by_g.items()):
        reps = {int(h.p1.replicate(p)): p for p in ps}
        if sorted(reps) != [1, 2, 3, 4] or not all(h.p1.consolidated(p) for p in ps):
            continue
        held[g] = reps[4]
        training[g] = [reps[1], reps[2], reps[3]]
    return training, held


def realism(r: int, only: list[str]) -> None:
    from phenoparse import g23_growth_fit as g23
    gr = h.gr
    training, held = split(r)

    def by_date(p):
        return {f.name.split("_")[2]: (x, f) for x, f in g23.plant_scans(p)}

    def gaps(a, b):
        """a in place of b, on their shared dates (days from b's first scan)"""
        sa, sb = by_date(a), by_date(b)
        dates = sorted(set(sa) & set(sb))
        if len(dates) < 5:
            return None
        return gr.stage_gaps([sb[x][0] for x in dates], [gr.traits(sa[x][1] / "plant.xml") for x in dates],
                             [gr.traits(sb[x][1] / "plant.xml") for x in dates])
    pairs, rows, sib = [], [], []
    for g, t in training.items():
        for a, b in combinations(t, 2):
            if (x := gaps(a, b)) is not None:
                pairs.append({"genotype": g, "plants": [a, b], "gaps": x})
    for g, p in held.items():
        for s in h.SEEDS:
            out = h.gen_dir(r) / f"{p}_s{s}"
            if not (out / "generation.json").exists():
                continue
            days = json.loads((out / "generation.json").read_text())["days"]
            real = [gr.traits(f / "plant.xml") for _, f in g23.plant_scans(p)[:len(days)]]
            seen = lambda f: f / "plant_seen.xml" if (f / "plant_seen.xml").exists() else f / "plant.xml"
            gen = [gr.traits(seen(out / f"day_{x:05.1f}")) for x in days]
            rows.append({"plant": p, "seed": s, "gaps": gr.stage_gaps(days, gen, real)})
        for t in training[g]:
            if (x := gaps(t, p)) is not None:
                sib.append({"genotype": g, "plant": t, "gaps": x})
    ref, got, sref = gr.pooled(pairs), gr.pooled(rows), gr.pooled(sib)
    lines = ["# G70 final run (rep 4 held out): does a generated plant grow like the real one?", "",
             f"Held out: rep 4 of {len(held)} genotypes ({len(rows)} generated sequences, seeds {h.SEEDS[0]}-{h.SEEDS[-1]}). "
             f"Trained on reps 1-3. Yardstick: {len(pairs)} pairs of training plants of the same genotype. **bold** = passes. "
             "Real sibling: a training plant in place of the generated one, against the same held-out plant (the bar's "
             "reference; * = generated at or under it).", "",
             "| stage | trait | real pair | generated | real sibling |", "|---|---|---|---|---|"]
    n = ns = ng = 0
    for st in gr.STAGES:
        for k, (name, unit) in gr.TRAITS.items():
            ok, sok, gok = got[st][k] <= ref[st][k], sref[st][k] <= ref[st][k], got[st][k] <= sref[st][k]
            n, ns, ng = n + ok, ns + sok, ng + gok
            lines.append(f"| {st} | {name}{f' ({unit})' if unit else ''} | {ref[st][k]:.1f} | {'**' if ok else ''}{got[st][k]:.2f}{'**' if ok else ''}"
                         f"{' *' if gok else ''} | {'**' if sok else ''}{sref[st][k]:.2f}{'**' if sok else ''} |")
    total = len(gr.STAGES) * len(gr.TRAITS)
    lines += ["", f"Passes: {n}/{total} (a real sibling: {ns}); generated at or under the real sibling: {ng}/{total}"]
    lines += h.broken_share(r, held)
    REPORT.with_suffix(".json").write_text(json.dumps({"yardstick": ref, "generated": got, "pairs": pairs, "rows": rows,
                                                      "passes": n, "sibling": sref, "sibling_passes": ns,
                                                      "at_or_under_sibling": ng, "held": held, "training": training}, indent=1))
    REPORT.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


h.split = split
h.STAGES["realism"] = realism

if __name__ == "__main__":
    stage, only = sys.argv[1], sys.argv[2:]
    steps = CHAIN if stage == "all" else [(stage, dict(CHAIN).get(stage, "g70"))]
    for name, method in steps:
        h.METHOD = method
        print(f"== {name} ({method})", flush=True)
        h.STAGES[name](FOLD, only)
