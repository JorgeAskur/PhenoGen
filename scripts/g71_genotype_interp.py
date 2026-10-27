"""G71: growing a plant between two genotypes with the frozen G70 generator (scripts/g70_freeze.py), nothing retrained.

The generator reads a genotype only as a key into its fitted inputs (the final run's models in data/g70_final/f4 and the
genotype's growth fit). For a mix t of genotypes A and B, every entry keyed A in those inputs gets a sibling keyed MIX:
- numbers and equal-length numeric lists: (1 - t) A + t B (so t = 0 gives A's values and t = 1 B's, exactly);
- unequal numeric lists (samples): the quantile functions blended, (1 - t) qA + t qB, on round((1 - t) nA + t nB) points;
- lists of records (the photo leaf samples): a mixture, each A sample kept when its fixed draw u < 1 - t, each B sample
  when u < t (A's in their order, then B's), so the share of B samples grows with t and the endpoints are A's or B's list;
- the growth fit of A and B, and the collaborator's genotype profiles (EvoEngine), blended the same way; the generator
  is run through scripts/g71_run.py, which only points it at the blended profile and a private start-descriptor folder.
The plant's random draws depend on its seedling and seed only (never on the genotype's name), so the strip shares one
plant's randomness and differs only by genotype. Two strips: from A's first training seedling and from B's, seed 3001
(new plant 00 of each genotype in data/g70_final/baselines/new/ours).

Checks (exact, every file of every day): A-seedling t = 0 equals the frozen new plant A_00, B-seedling t = 1 equals B_00;
A-seedling t = 1 equals a direct frozen run of genotype B from A's seedling, and B-seedling t = 0 a direct run of A.

    python scripts/g71_genotype_interp.py run [A B]     # data/g71_interp/ (resumes)
    python scripts/g71_genotype_interp.py check [A B]   # reports/g71_genotype_interp_check.json
"""
import copy
import filecmp
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import g70_final as fin  # noqa: E402
from phenoparse import g23_growth_fit as g23  # noqa: E402

h = fin.h
h.METHOD = "g70"
R = fin.FOLD
OUT = ROOT / "data" / "g71_interp"
FROZEN = ROOT / "data" / "g70_final" / "baselines" / "new" / "ours"
TS = [0., .25, .5, .75, 1.]
SEED = 3001
MIX = "MIX"
INPUTS = ("breaks", "spread", "shape", "life", "hang", "photo", "model", "variation", "posture", "development")


def inputs() -> dict:
    d = h.d(R)
    return {"breaks": d / "g63.json", "spread": d / "g62.json", "shape": d / "g64.json", "life": d / "g66.json",
            "hang": d / "g69.json", "photo": d / "g70.json", "model": Path(h.model_file(R)), "variation": Path(h.VARIATION),
            "posture": d / "g25.json", "development": d / "g26.json"}


def is_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def blend(a, b, t: float, rng: np.random.Generator):
    if t in (0., 1.):                                         # the endpoints are A's and B's entries, untouched
        rng.random(count_samples(a) + count_samples(b))       # (the same draws used as at any other t)
        return copy.deepcopy(a if t == 0. else b)
    if isinstance(a, dict) and isinstance(b, dict) and "days" in a and "days" in b:
        return blend_curve(a, b, t)
    if is_num(a) and is_num(b):
        v = (1 - t) * a + t * b
        return int(round(v)) if isinstance(a, int) and isinstance(b, int) else float(v)
    if isinstance(a, dict) and isinstance(b, dict):
        return {k: (blend(a[k], b[k], t, rng) if k in a and k in b else (a[k] if k in a else b[k]))
                for k in list(a) + [k for k in b if k not in a]}
    if isinstance(a, list) and isinstance(b, list):
        if all(is_num(x) for x in a + b) and a and b:
            if len(a) == len(b):
                return [blend(x, y, t, rng) for x, y in zip(a, b)]
            n = max(int(round((1 - t) * len(a) + t * len(b))), 2)
            q = np.arange(n) / (n - 1)
            return [float((1 - t) * np.quantile(a, x) + t * np.quantile(b, x)) for x in q]
        if all(isinstance(x, dict) for x in a + b):          # samples: a mixture
            ua, ub = rng.random(len(a)), rng.random(len(b))
            return [x for x, u in zip(a, ua) if u < 1 - t] + [x for x, u in zip(b, ub) if u < t]
        if len(a) == len(b):
            return [blend(x, y, t, rng) for x, y in zip(a, b)]
    return a if t < .5 else b


def count_samples(x) -> int:
    """How many draws blend() takes for x (one per record in a list of records)."""
    if isinstance(x, dict):
        return 0 if "days" in x else sum(count_samples(v) for v in x.values())
    if isinstance(x, list):
        if x and all(isinstance(v, dict) for v in x):
            return len(x)
        return sum(count_samples(v) for v in x)
    return 0


def blend_curve(a: dict, b: dict, t: float) -> dict:
    """A curve over days (G52's height curve: a daily grid from day 0 to the training plants' last day): both read on
    a daily grid as long as round((1 - t) nA + t nB) days (each held at its last value past its end), then blended."""
    n = int(round((1 - t) * len(a["days"]) + t * len(b["days"])))
    grid = np.arange(n, dtype=float)
    out = {k: (a[k] if t < .5 else b[k]) for k in a if not isinstance(a[k], list) or len(a[k]) != len(a["days"])}
    out["days"] = grid.tolist()
    for k in a:
        if k != "days" and k in b and isinstance(a[k], list) and len(a[k]) == len(a["days"]) and len(b[k]) == len(b["days"]):
            out[k] = ((1 - t) * np.interp(grid, a["days"], a[k]) + t * np.interp(grid, b["days"], b[k])).tolist()
    return out


def add_mix(x, A: str, B: str, t: float, rng: np.random.Generator) -> int:
    """Give every dict holding both A and B a MIX entry; returns how many."""
    n = 0
    if isinstance(x, dict):
        if A in x and B in x:
            x[MIX] = blend(x[A], x[B], t, rng)
            n += 1
        for k, v in list(x.items()):
            if k not in (A, B, MIX):
                n += add_mix(v, A, B, t, rng)
    elif isinstance(x, list):
        for v in x:
            n += add_mix(v, A, B, t, rng)
    return n


def build(A: str, B: str, t: float) -> dict:
    """The blended inputs for mix t (written once); returns the argument -> path map."""
    folder = OUT / "inputs" / f"{A}-{B}" / f"t{t:.2f}"
    folder.mkdir(parents=True, exist_ok=True)
    training, _ = fin.split(R)
    paths, counts = {}, {}
    for k, src in inputs().items():
        rng = np.random.default_rng([7101, sum(map(ord, k))])   # the same draws at every t: B's samples enter nested
        j = json.loads(src.read_text())
        counts[k] = add_mix(j, A, B, t, rng)
        paths[k] = folder / f"{k}.json"
        paths[k].write_text(json.dumps(j))
    fa, fb = (json.loads(Path(h.fit_path(R, g, training[g])).read_text()) for g in (A, B))
    paths["params"] = folder / "params.json"
    paths["params"].write_text(json.dumps(blend(fa, fb, t, np.random.default_rng(7102))))
    # the collaborator's genotype profile (EvoEngine), blended the same way, in this folder (scripts/g71_run.py)
    prof = folder / "profiles"
    prof.mkdir(exist_ok=True)
    pa, pb = (json.loads((g23.PROFILES / f"{g}.profile.json").read_text()) for g in (A, B))
    (prof / f"{MIX}.profile.json").write_text(json.dumps({**blend(pa, pb, t, np.random.default_rng(7103)), "genotype": MIX}))
    paths["profiles"] = prof
    (folder / "counts.json").write_text(json.dumps(counts, indent=1))
    return paths


def command(start: str, genotype: str, p: dict, out: Path) -> list:
    assert h.MODULES["g70"] == "phenoparse.g70_true_leaf"     # what scripts/g71_run.py runs
    return [sys.executable, ROOT / "scripts" / "g71_run.py", p["profiles"], out / "g23", start, "--breaks", p["breaks"], "--spread", p["spread"],
            "--shape", p["shape"], "--life", p["life"], "--hang", p["hang"], "--photo", p["photo"], "--genotype", genotype,
            "--params", p["params"], "--seed", SEED, "--out", out, "--model", p["model"], "--variation", p["variation"],
            "--posture", p["posture"], "--development", p["development"]]


def generate(start: str, genotype: str, p: dict, out: Path) -> None:
    if (out / "g70.json").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "run.log", "w") as log:
        code = subprocess.run([str(x) for x in command(start, genotype, p, out)], stdout=log, stderr=subprocess.STDOUT,
                              stdin=subprocess.DEVNULL).returncode
    print(f"{out.relative_to(OUT)}: exit {code}", flush=True)
    if code:
        raise SystemExit(code)


def seedlings(A: str, B: str) -> dict:
    training, _ = fin.split(R)
    return {A: training[A][0], B: training[B][0]}


def run(A: str, B: str) -> None:
    for t in TS:
        p = build(A, B, t)
        for g, start in seedlings(A, B).items():
            generate(start, MIX, p, OUT / "plants" / f"{A}-{B}" / f"from_{g}" / f"t{t:.2f}")
    # direct frozen runs for the swap checks: genotype B from A's seedling, A from B's
    training, _ = fin.split(R)
    for g, other in ((A, B), (B, A)):
        p = {**inputs(), "params": Path(h.fit_path(R, other, training[other])), "profiles": g23.PROFILES}
        generate(seedlings(A, B)[g], other, p, OUT / "plants" / f"{A}-{B}" / f"from_{g}" / f"direct_{other}")


def same(x: Path, y: Path) -> dict:
    days = sorted(d.name for d in x.glob("day_*"))
    other = sorted(d.name for d in y.glob("day_*"))
    diff = [] if days == other and days else ["day list"]
    for d in days if not diff else []:
        for f in sorted(p.name for p in (x / d).iterdir()):
            if not filecmp.cmp(x / d / f, y / d / f, shallow=False):
                diff.append(f"{d}/{f}")
    return {"a": str(x.relative_to(ROOT)), "b": str(y.relative_to(ROOT)), "days": len(days), "identical": not diff,
            "differences": diff[:20]}


def check(A: str, B: str) -> None:
    P = OUT / "plants" / f"{A}-{B}"
    rows = [same(P / f"from_{A}" / "t0.00", FROZEN / f"{A}_00"), same(P / f"from_{B}" / "t1.00", FROZEN / f"{B}_00"),
            same(P / f"from_{A}" / "t1.00", P / f"from_{A}" / f"direct_{B}"),
            same(P / f"from_{B}" / "t0.00", P / f"from_{B}" / f"direct_{A}")]
    out = ROOT / "reports" / "g71_genotype_interp_check.json"
    out.write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(("IDENTICAL " if r["identical"] else "DIFFERENT ") + f"{r['a']} vs {r['b']} ({r['days']} days) {r['differences'][:5]}")


def traits(xml: Path) -> dict:
    """What a scan shows of a plant-day (plant_seen.xml): leaves, height (the sum of the leaf distances up the stem) and
    the mean leaf length, width, angle and droop."""
    import xml.etree.ElementTree as ET
    leaves = [l.attrib for l in ET.parse(xml).getroot().iter("leaf")]
    f = lambda k: float(np.mean([float(l[k]) for l in leaves])) if leaves else float("nan")
    return {"leaves": len(leaves), "height_cm": 100 * sum(float(l["distance"]) for l in leaves),
            "length_cm": 100 * f("leafLength"), "width_cm": 100 * f("leafWidth"), "angle_deg": f("leafAngle"),
            "droop": f("droopiness")}


def summary(A: str, B: str) -> None:
    """Traits along each strip on the seedling's day nearest 10, 20 and its last day."""
    rows = []
    for g in (A, B):
        P = OUT / "plants" / f"{A}-{B}" / f"from_{g}"
        days = sorted(float(d.name[4:]) for d in (P / "t0.00").glob("day_*"))
        for want in (10., 20., days[-1]):
            day = min(days, key=lambda d: abs(d - want))
            for t in TS:
                rows.append({"seedling": g, "day": day, "t": t,
                             **traits(P / f"t{t:.2f}" / f"day_{day:05.1f}" / "plant_seen.xml")})
    out = ROOT / "reports" / "g71_genotype_interp.json"
    out.write_text(json.dumps(rows, indent=1))
    keys = ["leaves", "height_cm", "length_cm", "width_cm", "angle_deg", "droop"]
    print("seedling  day    t     " + "  ".join(f"{k:>9s}" for k in keys))
    for r in rows:
        print(f"{r['seedling']:8s} {r['day']:5.1f} {r['t']:5.2f}  " + "  ".join(f"{r[k]:9.2f}" for k in keys))


if __name__ == "__main__":
    what = sys.argv[1]
    A, B = (sys.argv[2], sys.argv[3]) if len(sys.argv) > 3 else ("B73", "CML247")
    {"run": run, "check": check, "summary": summary}[what](A, B)
