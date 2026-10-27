"""G70: each photo leaf (scripts/g70_photo_leaf.py) fitted with the arc engine's native parameters
(phenoparse/g70_leaf_shape.py) and matched to the reconstructed leaf of the same scan (consolidated plant.xml), so the
generator can learn, per genotype, how the real leaf at the end differs from what the reconstruction gives it.

Matching: the photo's attachment heights are above the pot rim, the reconstruction's node heights above its base; one
offset per scan (the median gap between the two height lists, after pairing in height order from the top) aligns
them, then each photo leaf takes the nearest reconstructed node within MATCH_CM (one photo leaf per node).

    python scripts/g70_shape_table.py [--out reports/g70_shapes.json]
"""
import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from phenoparse import g23_growth_fit as g23  # noqa: E402
from phenoparse import g69_hang_arc as g69  # noqa: E402
from phenoparse import g70_leaf_shape as S  # noqa: E402

MATCH_CM = 6.
KEYS = ("leafLength", "leafAngle", "droopiness", "droopExponent")
# the profile: heights do not depend on the view (the cameras circle a vertical axis), so every complete trace of a leaf
# reaches as low; the longest-skeleton view often lost the hanging end (B73: median lowest point 6 cm below the collar
# against 12 in its deepest view; the user, 2026-10-23: B73, R227, CML247 "should arch more", HP301, Mo17 "drop more").
# Of the views reaching at least REACH_MIN of the leaf's widest reach (not seen end-on), the deepest one, its horizontal
# axis stretched to the widest reach (exact for a leaf in a vertical plane)
REACH_MIN = .6


def profile(r: dict) -> tuple[np.ndarray, str]:
    vs = [v for v in r["views"] if v["skel_cm"] >= 10.]
    if not vs:
        return np.array(r["path"], float), r["view"]
    rmax = max(v["reach_cm"] for v in vs)
    deep = min((v for v in vs if v["reach_cm"] >= REACH_MIN * rmax), key=lambda v: min(q[1] for q in v["path"]))
    P = np.array(deep["path"], float)
    P[:, 0] *= rmax / max(deep["reach_cm"], 1e-6)
    return P, deep["view"]


def recon(plant: str, scan: str) -> list[dict]:
    """The reconstructed leaves of SCAN (consolidated): node height (cm) and native parameters, top first."""
    folder = g23.CONS / scan
    if not (folder / "plant.xml").exists():
        return []
    tree = ET.parse(folder / "plant.xml")
    tr = json.loads((folder / "tracks.json").read_text())
    ys = g69.node_heights(tree)
    rows = [{"track": t, "node_cm": y * 100., **{k: float(l.get(k)) for k in KEYS}}
            for t, l, y in zip(tr, tree.getroot().iter("leaf"), ys)]
    return sorted(rows, key=lambda r: -r["node_cm"])


def match(photo: list[dict], rec: list[dict]) -> list[tuple[dict, dict | None]]:
    if not rec:
        return [(p, None) for p in photo]
    k = min(len(photo), len(rec))
    hp = np.array([p["junction_cm"] for p in photo])
    hr = np.array([r["node_cm"] for r in rec])
    # the photo's coloured leaves start below the top (young leaves are drawn black); try each start in the
    # reconstruction's list and keep the offset that pairs the heights best
    best = None
    for s in range(0, len(rec) - k + 1):
        off = float(np.median(hr[s:s + k] - hp[:k]))
        err = float(np.mean(np.min(np.abs(hp[:, None] + off - hr[None, :]), axis=1)))
        if best is None or err < best[0]:
            best = (err, off)
    off = best[1]
    used, out = set(), []
    for p in photo:
        d = np.abs(hr - (p["junction_cm"] + off))
        j = int(np.argmin(d))
        out.append((p, rec[j] if d[j] <= MATCH_CM and j not in used else None))
        used.add(j)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--leaves", type=Path, default=ROOT / "reports" / "g70_photo_leaves.json")
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "g70_shapes.json")
    a = ap.parse_args()
    leaves = json.loads(a.leaves.read_text())
    out = json.loads(a.out.read_text()) if a.out.exists() else {}
    for plant, rows in leaves.items():
        if plant in out:
            continue
        res = []
        for scan in sorted({r["scan"] for r in rows}):
            photo = sorted([r for r in rows if r["scan"] == scan], key=lambda r: -r["junction_cm"])
            rec = recon(plant, scan)
            for p, r in match(photo, rec):
                P, view = profile(p)
                f = S.fit(P)
                res.append({"scan": scan, "day": p["day"], "rank_top": p["rank_top"], "view": view,
                            "junction_cm": p["junction_cm"], "photo_length_cm": float(np.sum(np.hypot(*np.diff(P, axis=0).T))), "skel_cm": p["skel_cm"],
                            "reach_cm": p["reach_cm"], "fit": f,
                            "recon": None if r is None else {**r, "rank_top": rec.index(r) + 1}})
        out[plant] = res
        a.out.write_text(json.dumps(out))
        m = [x for x in res if x["recon"]]
        ratio = np.median([x["fit"]["leafLength"] / (100. * x["recon"]["leafLength"]) for x in m]) if m else float("nan")
        print(f"{plant}: {len(res)} leaves, {len(m)} matched, length photo / reconstruction {ratio:.2f}, "
              f"fit rms {np.median([x['fit']['rms'] for x in res]) if res else 0:.1f} cm", flush=True)


if __name__ == "__main__":
    main()
