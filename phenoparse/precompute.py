"""Cache training tensors: subsampled clouds, oracle per-point leaf labels, targets.

Labelling a cloud requires regenerating its mesh and transferring per-leaf labels
by nearest surface point -- about half a second per plant. Doing that inside the
training loop would dominate every epoch, so it is done once here.

Oracle labels are cached even though milestone 2 discards them: milestone 1 trains
with them to verify the data path and loss weighting in isolation, and the
segmentation head later needs them as its supervision target either way.

Layout, one .npz per shard:
    xyz     (N, P, 3) float32   points, metric, XZ centred on the stem axis
    label   (N, P)    int8      -1 stem, 0..K-1 leaf index
    target  (N, L, T) float32   per-leaf parameters, sigma-normalised
    valid   (N, L)    bool      leaf slot occupied
    nleaf   (N,)      int16
    pid     (N,)      int32     ProcMaize index, so splits can be applied later
"""
from __future__ import annotations

import argparse
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

# 5 headline + 2 secondary. Azimuth is expanded to (sin, cos) at the end, so the
# stored target width is len(PARAMS) + 1.
PARAMS = ["leafLength", "leafWidth", "leafAngle", "leafTwist",
          "leafAzimuthDeg", "waveLAmp", "waveLFreq", "insertionHeight"]

# insertionHeight is not an XML attribute: it is the cumulative sum of per-leaf
# `distance` up the stem. R22 found vertical displacement grows monotonically
# with height (6.5 -> 27.0 mm), the signature of internode error accumulating,
# and the model had no way to express it because it never predicted where up the
# stem a leaf sits.
INSERTION = "insertionHeight"
AZIMUTH = PARAMS.index("leafAzimuthDeg")
import os as _os
# Overridable so the leaf-slot count can be raised without editing a
# constant mid-session; model.py and precompute.py must always agree,
# which is why both read the same variable.
MAX_LEAVES = int(_os.environ.get("PHENO_MAX_LEAVES", 24))
N_POINTS = 8192
REJECT_M = 0.003

# Under a similarity transform these scale with the mesh; leafAngle, leafTwist,
# leafAzimuthDeg and waveLFreq (a cycle COUNT along the blade) do not.
SCALED_LENGTHS = ("leafLength", "leafWidth", "waveLAmp")

# Per-parameter mean and sigma, measured over 29,480 leaves sampled evenly across
# BOTH populations. Targets are standardised by these so every term reaches the
# loss in comparable units without hand-tuned weights. Azimuth is excluded -- its
# sin/cos already live on [-1, 1].
#
# These must be measured on the whole corpus, not carried over from G3: that gate
# sampled 20 plant_export plants (mature only), and its figures are wrong here by
# 31% on leafWidth and more on leafAngle.
SIGMA = {"leafLength": 0.101029, "leafWidth": 0.0126797, "leafAngle": 25.4985,
         "leafTwist": 44.4579, "waveLAmp": 0.00375139, "waveLFreq": 7.00163,
         "insertionHeight": 0.731}
MEAN = {"leafLength": 0.308974, "leafWidth": 0.0621128, "leafAngle": 28.4106,
        "leafTwist": 12.1907, "waveLAmp": 0.00820731, "waveLFreq": 14.1787,
        "insertionHeight": 0.898}


def load_ply(path: Path) -> np.ndarray:
    with open(path, "rb") as fh:
        fields = []
        while True:
            line = fh.readline().decode("ascii", "replace").strip()
            if line.startswith("element vertex"):
                n = int(line.split()[-1])
            elif line.startswith("property"):
                fields.append(line.split()[1:])
            elif line == "end_header":
                break
        dt = np.dtype([(nm, {"double": "f8", "float": "f4"}[t]) for t, nm in fields])
        a = np.frombuffer(fh.read(n * dt.itemsize), dtype=dt, count=n)
    return np.stack([a["x"], a["y"], a["z"]], axis=1).astype(np.float32)


def one_plant(args):
    # n_points travels in the tuple: worker processes import this module fresh,
    # so a global mutated in the parent never reaches them.
    idx, archive, clouds, workdir, n_points, reject_m, scale = args[:7]
    with_confidence = len(args) > 7 and args[7]
    from .maize_api import get_maize
    Maize = get_maize()
    from .geom import load_obj_groups, sample_surface

    xml = Path(archive) / f"ProcMaize_{idx:04d}.xml"
    ply = Path(clouds) / f"ProcMaize_{idx:04d}.ply"
    if not (xml.exists() and ply.exists()):
        return None

    obj = Path(workdir) / f"m_{idx:04d}.obj"
    m = _worker_maize()
    m.load_xml(str(xml))
    m.save_obj(str(obj))
    groups = load_obj_groups(obj)
    obj.unlink(missing_ok=True)
    if "stem_0" not in groups:
        return None

    # dense labelled surface, then nearest-neighbour transfer to the cloud
    pts, labs = [], []
    for name, g in groups.items():
        tri = g.vertices[g.faces]
        area = 0.5 * np.linalg.norm(
            np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum()
        n = max(int(area * 400_000), 200)
        pts.append(sample_surface(g, n, seed=3) * scale)
        labs.append(np.full(n, -1 if name == "stem_0"
                            else int(name.split("_")[1]) if name.startswith("leaf_")
                            else -2, dtype=np.int16))
    surf = np.vstack(pts)
    surf_lab = np.concatenate(labs)

    cloud = load_ply(ply)
    d, j = cKDTree(surf).query(cloud, k=1)
    keep = d <= reject_m
    cloud, lab = cloud[keep], surf_lab[j[keep]]
    cloud, lab = cloud[lab != -2], lab[lab != -2]      # drop tassel-adjacent strays
    if len(cloud) < n_points // 4:
        return None

    rng = np.random.default_rng(idx)
    pick = rng.choice(len(cloud), n_points, replace=len(cloud) < n_points)
    cloud, lab = cloud[pick], lab[pick]

    # The segmentation head has MAX_LEAVES + 1 classes (0 = stem), so a plant
    # carrying more leaves than that overflows its target and trips a device-side
    # assert. The v5 continuum samples leaf counts up to 29. Only the first
    # MAX_LEAVES leaves get regression targets anyway (see `n` below), so points
    # on the leaves beyond that are folded into the last slot rather than
    # dropping the plant -- dropping would bias the corpus against exactly the
    # high leaf counts the continuum was widened to include.
    lab = np.minimum(lab, MAX_LEAVES - 1)

    confidence = None
    if with_confidence:
        # Keep the exact cached input/label construction. These diagnostics only
        # alter the strength of segmentation supervision in the new experiment.
        near_d, near_j = cKDTree(surf).query(cloud, k=16)
        near_lab = np.minimum(surf_lab[near_j], MAX_LEAVES - 1)
        confidence = {"distance": near_d[:, 0].astype(np.float32),
                      "agreement": (near_lab == lab[:, None]).mean(1).astype(np.float32)}

    # centre XZ on the stem axis, Y from ground. Scale is left in metres on
    # purpose: absolute size IS leafLength/leafWidth/height.
    stem = cloud[lab == -1]
    axis = (np.median(stem[:, [0, 2]], axis=0) if len(stem) > 20
            else np.median(cloud[:, [0, 2]], axis=0))
    cloud = cloud - np.array([axis[0], cloud[:, 1].min(), axis[1]], dtype=np.float32)

    leaves = list(ET.parse(xml).getroot().iter("leaf"))
    n = min(len(leaves), MAX_LEAVES)
    # cumulative internode spacing -> where each leaf sits up the stem
    ins = np.cumsum([float(l.attrib.get("distance", 0.0)) for l in leaves])
    tgt = np.zeros((MAX_LEAVES, len(PARAMS) + 1), dtype=np.float32)
    valid = np.zeros(MAX_LEAVES, dtype=bool)
    for i in range(n):
        a = leaves[i].attrib
        row = []
        for p in PARAMS:
            v = float(ins[i]) if p == INSERTION else float(a[p])
            if p in SCALED_LENGTHS:
                v *= scale
            if p == "leafAzimuthDeg":
                r = np.deg2rad(v)
                row.extend([np.sin(r), np.cos(r)])
            else:
                row.append((v - MEAN[p]) / SIGMA[p])
        tgt[i] = row
        valid[i] = True

    result = (cloud.astype(np.float32), lab.astype(np.int8),
              tgt, valid, np.int16(len(leaves)), np.int32(idx))
    return result + (confidence,) if with_confidence else result


_MZ = None


def _worker_maize():
    """One Maize instance per worker process.

    Constructing one per call leaks a Windows DLL-directory slot each time (the
    bug patched in PyMaize); reusing also avoids reloading the DLL.
    """
    global _MZ
    if _MZ is None:
        from .maize_api import get_maize
        _MZ = get_maize()()
    return _MZ


def run(archive: Path, clouds: Path, out: Path, start: int, count: int,
        shard: int, workers: int, n_points: int = N_POINTS,
        reject_m: float = REJECT_M, manifest: Path | None = None) -> None:
    # Per-plant scale factors travel in the job tuple: worker processes import
    # this module fresh and never see a global mutated in the parent.
    scales = {}
    if manifest and Path(manifest).exists():
        import json
        m = json.loads(Path(manifest).read_text())
        scales = {k: v["scale"] for k, v in m["plants"].items()}
        print(f"  scale manifest: {len(scales)} plants")
    out.mkdir(parents=True, exist_ok=True)
    work = out / "_work"
    work.mkdir(exist_ok=True)

    for s0 in range(start, start + count, shard):
        ns = min(shard, start + count - s0)
        dst = out / f"shard_{s0:06d}.npz"
        if dst.exists():
            continue
        jobs = [(i, str(archive), str(clouds), str(work), n_points, reject_m,
                 scales.get(str(i), 1.0)) for i in range(s0, s0 + ns)]
        with ProcessPoolExecutor(max_workers=workers) as ex:
            res = [r for r in ex.map(one_plant, jobs, chunksize=8) if r is not None]
        if not res:
            continue
        np.savez_compressed(
            dst,
            xyz=np.stack([r[0] for r in res]),
            label=np.stack([r[1] for r in res]),
            target=np.stack([r[2] for r in res]),
            valid=np.stack([r[3] for r in res]),
            nleaf=np.array([r[4] for r in res]),
            pid=np.array([r[5] for r in res]),
        )
        print(f"  {dst.name}: {len(res)}/{ns} plants", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", default="data/ProceduralDataWithTassels")
    ap.add_argument("--clouds", default="data/ProcMaize_3view")
    ap.add_argument("--out", default="data/cache")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, default=64000)
    ap.add_argument("--shard", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--manifest", default=None,
                    help="augment_manifest.json; scales targets and the "
                         "labelled surface per plant")
    ap.add_argument("--reject-m", type=float, default=REJECT_M,
                    help="max distance from a cloud point to the labelled "
                         "generator surface. Hull points sit further out than "
                         "true-surface points, so 3 mm would discard most of them.")
    ap.add_argument("--points", type=int, default=N_POINTS,
                    help="point budget; scale with coverage to hold "
                         "local density constant across view counts")
    a = ap.parse_args()
    run(Path(a.archive), Path(a.clouds), Path(a.out),
        a.start, a.count, a.shard, a.workers, a.points, a.reject_m,
        Path(a.manifest) if a.manifest else None)


if __name__ == "__main__":
    main()
