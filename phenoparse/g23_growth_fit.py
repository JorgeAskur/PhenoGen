"""G23: refit the collaborator's L-system growth model on PhenoFrame sequences.

The delivered genotype profiles were fitted on the earlier skeleton-based descriptors,
which are about half the size of the PhenoFrame reconstructions and of the real scan
(reports/g22_growth_model.md), so they grow undersized plants. This refits the model's
developmental parameters on the consolidated PhenoFrame sequences (G21), with the model
itself untouched: its own binder (``native_profile_binding.refinement_patch``) turns a
parameter vector into descriptor fields, and its own evaluator (``maize_calibration.exe``)
grows the plant.

What is fitted: timing, counts, lengths, internodes and aging (``FITTED``). Posture
(insertion angle, bending, phyllotaxis, azimuth) keeps the delivered values: the
L-system fits it poorly and our over-time model (G18) carries it. Tassels are off.

Targets, per scan before the tassel cut (G20), measured the same way on the real
consolidated meshes and on the grown plant: the highest leaf attachment, the number of
leaves, leaf length (centerline arc) against attachment height, and the lengths of the
top three leaves by rank (the whorl), and how many of the start plant's leaves are still
present (real plants lose their lowest leaves; B104-1 keeps about 2 of 6 by day 20), and
where leaves attach (each real leaf to the nearest grown one and back, so a bare stretch of
stem counts; the first B104-1 generation had none between 45 and 85 cm), and how far the
next three leaves sit below the top one (real 5, 11, 17 cm; crowded tops fan out). A grown
leaf counts once it is 20 cm long: the reconstruction does not see shorter new leaves.

usage:
    python -m phenoparse.g23_growth_fit PLANT [PLANT ...] --genotype G [--evals N]
"""
from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from . import g22_growth_axiom as g22

EVOENGINE = Path(r"C:\Users\csuser\Documents\EvoEngine-maize")
EXE = Path(r"C:\Users\csuser\Documents\maize-lsystem-growth\install-growth\bin\maize_calibration.exe")
PROFILES = EVOENGINE / "Resources/MaizeProject/growth_share/profiles"
CONS = Path("data/g21_consolidated")
OUT = Path("data/g23_growth_fit")
sys.path.insert(0, str(EVOENGINE / "Scripts/maize"))
import native_profile_binding as npb  # noqa: E402  (the collaborator's binder)

# development parameters fitted here; the rest keep the delivered profile's values
FITTED = ["emission_interval_days", "organ_expansion_days", "internode_length_m", "future_leaf_length_m",
          "observed_stem_duration_days", "observed_stem_factor", "observed_leaf_duration_days",
          "lower_leaf_residual_factor", "upper_leaf_residual_factor", "leaf_curve_power", "internode_curve_power",
          "apex_phase_fraction", "total_phytomers", "leaf_expansion_days", "lower_future_leaf_scale",
          "upper_future_leaf_scale", "flag_leaf_length_scale", "lower_plastochron_scale", "upper_plastochron_scale",
          "leaf_lifespan_days", "senescence_duration_days", "leaf_abscission_delay_days", "start_drop_share", "start_drop_day"]
# the delivered bounds, widened where PhenoFrame plants are larger than the old descriptors
WIDER = {"internode_length_m": (0.008, 0.30), "future_leaf_length_m": (0.05, 1.3), "observed_stem_factor": (1.0, 10.0),
         "lower_future_leaf_scale": (0.3, 2.5), "upper_future_leaf_scale": (0.2, 2.5), "total_phytomers": (6.0, 28.0),
         "flag_leaf_length_scale": (0.3, 1.5), "start_drop_share": (0.0, 1.0), "start_drop_day": (0.0, 40.0)}
SIGMA = {"top": .05, "count": 1.5, "length": .06, "top_length": .06, "survivors": 1., "heights": .05, "top_gaps": .03}
VISIBLE = .20          # the reconstruction first sees a new leaf at 24 cm (p10; median 41 cm): shorter grown leaves don't count
TOP_RANKS = 3          # the youngest visible leaves, compared by rank from the top (the whorl)
HUBER = 2.0
AGING_GRID = [{"start_drop_share": S, "start_drop_day": D} for S in (.2, .4, .6, .8) for D in (3., 8., 14., 20., 30.)]


def bounds() -> dict[str, tuple[float, float]]:
    rows = (EVOENGINE / "Resources/MaizeProject/growth_share/fitting_parameter_bounds.csv").read_text().splitlines()[1:]
    b = {r.split(",")[0]: (float(r.split(",")[1]), float(r.split(",")[2])) for r in rows}
    return {**b, **WIDER}


def plant_scans(plant: str) -> list[tuple[float, Path]]:
    """(day since the first scan, consolidated scan folder), before the plant's tassel cut."""
    rep = json.loads(Path(f"reports/g21_consolidated_{plant}.json").read_text())
    cut = json.loads(Path("data/g4d_tassel.json").read_text())[plant]["scans_before_tassel"]
    return [(r["day"], CONS / name) for name, r in list(rep["raw"].items())[:cut]]


HYBRID_SKIP = ("length", "top_length", "top_gaps", "heights")   # sized and spaced by G26 in the hybrid
HYBRID_SIGMA = {"count": 1.0}                                     # what the L-system still decides counts more


def measure(leaves: list[tuple[float, float]], survivors: int = 0) -> dict:
    """``leaves`` = (attachment height, length) -> the targets. ``survivors``: how many of the
    start plant's leaves are still present (real plants lose their lowest leaves)."""
    h = np.array([a for a, _ in leaves])
    return {"top": float(h.max()) if len(h) else 0., "bottom": float(h.min()) if len(h) else 0., "count": len(leaves),
            "leaves": leaves, "survivors": survivors}


def real_targets(plant: str) -> list[dict]:
    out = []
    scans = plant_scans(plant)
    start = set(json.loads((scans[0][1] / "tracks.json").read_text()))
    for day, folder in scans:
        organ_list, _ = g22.organs(folder / "plant.xml", folder / "plant.obj")
        leaves = [(o["attachment"][1], float(np.linalg.norm(np.diff(np.array(o["centerline"]), axis=0), axis=1).sum()))
                  for o in organ_list if o["kind"] == "leaf"]
        alive = len(start & set(json.loads((folder / "tracks.json").read_text())))
        out.append({"day": float(day), **measure(leaves, alive)})
    return out


def grown_targets(frame: dict, params: dict | None = None, n_start: int = 0) -> dict:
    leaves = [l for l in frame["leaves"] if not (params and dropped(l, frame["day"], params, n_start))]
    return measure([(l["attachment"][1], l["length"]) for l in leaves if l["length"] >= VISIBLE],
                   sum(1 for l in leaves if l["observed"]))


def huber(z):
    z = np.abs(z)
    return np.where(z <= HUBER, .5 * z ** 2, HUBER * (z - .5 * HUBER))


def loss(real: list[dict], grown: list[dict], skip=(), sigma=None) -> tuple[float, dict]:
    """Sum of the mean Huber errors per target; targets in ``skip`` are reported but not summed."""
    sg = {**SIGMA, **(sigma or {})}
    parts = {"top": [], "bottom": [], "count": [], "length": [], "top_length": [], "survivors": [], "heights": [], "top_gaps": []}
    for r, g in zip(real, grown):
        parts["top"].append(huber((g["top"] - r["top"]) / sg["top"]))
        parts["bottom"].append(huber((g["bottom"] - r["bottom"]) / sg["top"]))
        parts["count"].append(huber((g["count"] - r["count"]) / sg["count"]))
        parts["survivors"].append(huber((g["survivors"] - r["survivors"]) / SIGMA["survivors"]))
        if r["leaves"] and g["leaves"]:
            gh = np.array([a for a, _ in g["leaves"]])
            gl = np.array([b for _, b in g["leaves"]])
            for a, b in r["leaves"]:                     # each real leaf against the grown leaf nearest in height
                k = int(np.argmin(np.abs(gh - a)))
                parts["length"].append(huber((gl[k] - b) / SIGMA["length"]))
            # where leaves attach, both ways: no stretch of stem without leaves on one side only
            rh = np.array([a for a, _ in r["leaves"]])
            parts["heights"] += list(huber(np.abs(rh[:, None] - gh[None]).min(1) / SIGMA["heights"]))
            parts["heights"] += list(huber(np.abs(gh[:, None] - rh[None]).min(1) / SIGMA["heights"]))
            # the top leaves by rank: young leaves are still short in the whorl
            rl = [b for _, b in sorted(r["leaves"], reverse=True)][:TOP_RANKS]
            gt = [b for _, b in sorted(g["leaves"], reverse=True)][:TOP_RANKS]
            for x, y in zip(rl, gt):
                parts["top_length"].append(huber((y - x) / SIGMA["top_length"]))
            # how far the next leaves sit below the top one: real 5, 11, 17 cm; crowded grown tops fan out
            rd = np.sort(rh)[::-1]
            gd = np.sort(gh)[::-1]
            for k in range(1, min(TOP_RANKS + 1, len(rd), len(gd))):
                parts["top_gaps"].append(huber(((gd[0] - gd[k]) - (rd[0] - rd[k])) / SIGMA["top_gaps"]))
    total = sum(float(np.mean(v)) for k, v in parts.items() if v and k not in skip)
    return total, {k: float(np.mean(v)) if v else 0. for k, v in parts.items()}


class Evaluator:
    """One ``maize_calibration.exe`` process: load the base descriptors once, then grow them
    under parameter patches."""

    def __init__(self, docs: dict[str, Path]):
        self.docs = docs
        self.start()

    def start(self):
        self.p = subprocess.Popen([str(EXE)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        r = self.send({"op": "load", "files": [{"id": k, "path": str(v.resolve())} for k, v in self.docs.items()]})
        assert r["ok"], r

    def send(self, req: dict) -> dict:
        self.p.stdin.write(json.dumps(req) + "\n")
        self.p.stdin.flush()
        return json.loads(self.p.stdout.readline())

    def ask(self, req: dict, retries=2) -> dict:
        """Send a request; if the evaluator died (e.g. killed under memory pressure), start a new
        one, reload the descriptors and ask again."""
        for attempt in range(retries + 1):
            try:
                return self.send(req)
            except (json.JSONDecodeError, OSError, ValueError):
                if attempt == retries:
                    raise
                try:
                    self.p.kill()
                except OSError:
                    pass
                time.sleep(2)
                self.start()

    def grow(self, plants: dict[str, tuple[dict, list[float]]]) -> dict[str, list[dict]]:
        r = self.ask({"op": "evaluate", "plants": [{"id": k, "patch": patch, "times": times}
                                                   for k, (patch, times) in plants.items()]})
        if not r["ok"]:
            raise RuntimeError(r["error"])
        return {p["id"]: p["frames"] for p in r["plants"]}

    def close(self):
        self.p.stdin.close()
        self.p.wait()


def base_descriptor(plant: str, genotype: str) -> tuple[Path, dict, dict]:
    """The plant's first consolidated scan as an axiom, bound to the delivered genotype
    profile, tassel off. Returns its path, the document and the delivered profile."""
    profile = json.loads((PROFILES / f"{genotype}.profile.json").read_text())
    first = plant_scans(plant)[0][1]
    doc = npb.bind(profile, g22.axiom(first, plant, first.name.split("_")[2]))
    doc["development"]["tassel"]["enabled"] = False      # no tassels in synthetic data
    path = OUT / "base" / f"{plant}.maizelsdescriptor"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc))
    return path, doc, profile


def patch(doc: dict, params: dict) -> dict:
    return npb.refinement_patch(doc, [params[n] for n in npb.NAMES])


def dropped(leaf: dict, day: float, params: dict, n_start: int) -> bool:
    """The start plant's lowest leaves are lost early (B104-1 keeps 2 of 6 by day 14) while the
    later leaves live on. The model's leaf lifespan is the same for every leaf, and aging a leaf
    inside it stops its growth, so the loss is a schedule instead: the lowest ``start_drop_share``
    of the start leaves (by rank) are gone from ``start_drop_day`` on, growing normally until then."""
    return bool(leaf["observed"] and leaf["rank"] < params.get("start_drop_share", 0.) * n_start
                and day >= params.get("start_drop_day", 1e9))


def fit(plants: list[str], genotype: str, evals=1500, every=3, seed=0, log=None, hybrid=False) -> dict:
    """``hybrid``: fit only what the L-system decides in the hybrid generator (G24 + G26): which
    leaves are visible (count, weighted more), the start leaves' loss, and the top and lowest
    visible attachment heights; leaf lengths and spacing come from G26 and are not fitted."""
    base_skip = HYBRID_SKIP if hybrid else ("bottom",)
    sig = HYBRID_SIGMA if hybrid else None
    import cma
    B = bounds()
    lo = np.array([B[n][0] for n in FITTED])
    hi = np.array([B[n][1] for n in FITTED])
    bases, real, times = {}, {}, {}
    profile = None
    for plant in plants:
        path, doc, profile = base_descriptor(plant, genotype)
        bases[plant] = (path, doc)
        targets = real_targets(plant)
        real[plant] = targets[::every]
        times[plant] = [t["day"] for t in real[plant]]
    delivered = {"start_drop_share": 0., "start_drop_day": 40., **profile["parameters"]}
    ev = Evaluator({k: v[0] for k, v in bases.items()})
    n_start = {k: sum(o["kind"] == "leaf" for o in v[1]["axiom"]["organs"]) for k, v in bases.items()}

    def params_of(u):
        x = lo + np.clip(u, 0, 1) * (hi - lo)
        return {**delivered, **dict(zip(FITTED, x.tolist()))}

    def objective(u, skip=()):
        prm = params_of(u)
        grown = ev.grow({k: (patch(bases[k][1], prm), times[k]) for k in plants})
        return float(np.mean([loss(real[k], [grown_targets(f, prm, n_start[k]) for f in grown[k]],
                                   tuple(skip) + tuple(base_skip), sig)[0] for k in plants]))

    def run_cma(start, budget, skip, tag, sigma=.25):
        """CMA-ES from ``start``; the start itself competes (CMA-ES never evaluates its mean)."""
        f_start = objective(start, skip)
        es = cma.CMAEvolutionStrategy(start.tolist(), sigma, {"bounds": [0, 1], "seed": seed + 1, "maxfevals": budget, "verbose": -9})
        t0 = time.time()
        while not es.stop():
            U = es.ask()
            es.tell(U, [objective(np.array(u), skip) for u in U])
            if log:
                print(f"{tag} {es.countevals:5d} evals  best {es.result.fbest:.3f}  {time.time() - t0:.0f} s", file=log, flush=True)
        if es.result.fbest < f_start:
            return np.array(es.result.xbest), float(es.result.fbest)
        return start, f_start

    start = np.clip((np.array([delivered[n] for n in FITTED]) - lo) / (hi - lo), 0, 1)
    f0 = objective(start)
    # Stage 1: everything but the start leaves' survival. Getting that right needs faster leaf
    # emission and early loss of the first leaves together, a valley the optimizer does not find
    # from the delivered values (keeping the old leaves alive hides too slow an emission).
    u1, _ = run_cma(start, evals // 2, ("survivors",), "stage 1")
    # Stage 2: from stage 1, the best point of a coarse aging grid, then all targets.
    best_f, best_u = objective(u1), u1
    for grid in AGING_GRID:
        u = u1.copy()
        for n, v in grid.items():
            k = FITTED.index(n)
            u[k] = np.clip((v - lo[k]) / (hi[k] - lo[k]), 0, 1)
        f = objective(u)
        if f < best_f:
            best_f, best_u = f, u
    if log:
        print(f"stage 2 start: {best_f:.3f} (stage 1 result {objective(u1):.3f}, delivered {f0:.3f})", file=log, flush=True)
    u2, f2 = run_cma(best_u, evals - evals // 2, (), "stage 2", sigma=.1)
    best = params_of(u2)
    ev.close()
    return {"genotype": genotype, "plants": plants, "parameters": best, "fitted": FITTED, "bounds": {n: B[n] for n in FITTED},
            "loss_delivered": f0, "loss_fitted": f2, "evals": evals, "every_nth_scan": every,
            "stages": "1: all targets but survivors from the delivered values; 2: from stage 1 + aging grid, all targets"}


def evaluate(plants: list[str], genotype: str, params: dict) -> dict:
    """All scans before the tassel cut, per plant: the loss parts and the three targets, grown vs real."""
    out = {}
    for plant in plants:
        path, doc, _ = base_descriptor(plant, genotype)
        real = real_targets(plant)
        ev = Evaluator({plant: path})
        frames = ev.grow({plant: (patch(doc, params), [r["day"] for r in real])})[plant]
        ev.close()
        n_start = sum(o["kind"] == "leaf" for o in doc["axiom"]["organs"])
        grown = [grown_targets(f, params, n_start) for f in frames]
        total, parts = loss(real, grown)
        out[plant] = {"loss": total, "parts": parts,
                      "series": [{"day": r["day"], "real_top": r["top"], "grown_top": g["top"], "real_count": r["count"],
                                  "grown_count": g["count"],
                                  "real_median_length": float(np.median([b for _, b in r["leaves"]])) if r["leaves"] else 0.,
                                  "grown_median_length": float(np.median([b for _, b in g["leaves"]])) if g["leaves"] else 0.}
                                 for r, g in zip(real, grown)]}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("plants", nargs="+")
    ap.add_argument("--genotype", required=True)
    ap.add_argument("--evals", type=int, default=1500)
    ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--hybrid", action="store_true", help="fit only what the L-system decides in the hybrid generator")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    result = fit(a.plants, a.genotype, a.evals, a.every, log=sys.stdout, hybrid=a.hybrid)
    result["objective"] = "hybrid" if a.hybrid else "full"
    delivered = json.loads((PROFILES / f"{a.genotype}.profile.json").read_text())["parameters"]
    result["evaluation"] = {"delivered": evaluate(a.plants, a.genotype, delivered),
                            "fitted": evaluate(a.plants, a.genotype, result["parameters"])}
    path = OUT / f"{a.genotype}_{'+'.join(a.plants)}.json"
    path.write_text(json.dumps(result, indent=1))
    print(path)
    for name in ("delivered", "fitted"):
        for plant, e in result["evaluation"][name].items():
            print(name, plant, f"loss {e['loss']:.3f}", {k: round(v, 3) for k, v in e["parts"].items()})


if __name__ == "__main__":
    main()
