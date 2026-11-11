"""G124: 128,000 synthetic maize plants with tassels, single-view point clouds and per-point labels.

Like Z:/data/vazque81/MaizeData/ProceduralDataWithTassels (descriptor .xml, single-view .ply, _camera_pose.json,
_skeleton.obj, _skeleton.xml per plant), but the plants are the v3.4 genotype generator's (the paper's 20 genotypes),
each cloud carries semantic and instance labels, and every cloud has exactly N_POINTS points. Not used by the paper.

Per plant i (deterministic in i; seed SEED0 + i):
- genotype GENOTYPES[i % 20]; start plant = its training plant (i // 20) % 3; the frozen v3.4 generator
  (g92_final_calibration.command, unchanged) grows a full season from that start with seed SEED0 + i;
- day ~ (T_g + POST_DAYS) * Beta(2, 1) (skewed towards older plants), T_g = the genotype's median tassel day since
  the first scan (g4d_tassel.json). The generated season ends at the tassel cut, 1-2 days before T_g; a later day
  holds the plant at its last generated day (maize stops adding leaves at tasseling);
- day >= T_g: a tassel from the original C++ model (ProceduralModelMaize Maize.exe --from-xml), varied per plant, on a
  peduncle raised EXERTION_M over the first EMERGE_DAYS days after T_g;
- leaves and stem meshed by the render build of the generator's engine (procmaize_render_arc: sheath at its node), as
  g69_remesh.py does for the figures; the stem below the soil is not scanned;
- one camera drawn from the existing set's placement (data/g124_tassel_dataset/existing_cameras.json); the visible
  surface is found by sampling the mesh densely and keeping the nearest sample per sensor pixel, then N_POINTS of the
  visible points are drawn at random.
Labels: semantic 0 stem (with the peduncle), 1 leaf (blade and sheath), 2 tassel; instance 0 stem, k + 1 for leaf id k,
n_leaves + 1 for the tassel.
Also per plant: _mesh.obj, the full textured mesh the cloud was scanned from (objects stem, leaf_<id>, tassel; UVs and
normals; materials in the shard's maize.mtl with textures/ from scripts/g124_textures.py: the figure renders' leaf and
stem maps and a tassel spikelet map), and _meta.json (genotype, day, tassel day, seeds, tassel settings, camera).

Output: Z:/data/vazque81/MaizeData/<OUT_NAME>/shard_XXX.tar.gz, SHARD plants each, files PFT_XXXXXX*.
Workers claim shards (claim files hold the worker's pid; a dead worker's shard is taken over) and build them in a
local staging folder, so any number of workers can run and be restarted.

    python scripts/g124_tassel_dataset.py sample I OUTDIR      # one plant into OUTDIR (for checking)
    python scripts/g124_tassel_dataset.py work                 # claim and build shards until none are left
    python scripts/g124_tassel_dataset.py status
"""
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

N, SHARD, SEED0, N_POINTS = 128_000, 1_000, 10_000_000, 8192
OUT_NAME = "PhenoFrameTassel128k"
DATA = ROOT / "data" / "g124_tassel_dataset"
OUT = Path(os.environ.get("G124_OUT_ROOT", "Z:/data/vazque81/MaizeData")) / OUT_NAME   # where shards are written
if os.environ.get("DATASET_OUT"):                # make_dataset.py --out: the shard folder itself
    OUT = Path(os.environ["DATASET_OUT"])
if os.environ.get("DATASET_PLANTS"):             # make_dataset.py --plants: a smaller or larger set (whole shards)
    N = -(-int(os.environ["DATASET_PLANTS"]) // SHARD) * SHARD
WORK = DATA / "work"
if os.environ.get("G124_TEST"):                  # a tiny run of the shard machinery: 2 shards of 2 plants
    N, SHARD, OUT, WORK = 4, 2, OUT.with_name(OUT_NAME + "_test"), DATA / "work_test"
# ProceduralModelMaize's Maize.exe (branch newgen: headless --from-xml with --export-skeleton), for the tassels
EXE = Path(os.environ.get("MAIZE_EXE", r"C:\Users\csuser\Documents\ProceduralModelMaize\x64\Release\Maize.exe"))
RENDER_DLL = ROOT / "procmaize_render_arc" / "build" / "maize_c_api.dll"
POST_DAYS, EMERGE_DAYS = 14., 5.
EXERTION_M = (.10, .25)                       # final peduncle exertion above the top node
TASSEL_SCALE = (.0130, .0175)                 # 0.0152 gives a 36 cm tassel with the default node counts
SAMPLES_PER_PIXEL = 8.
PIXEL_DEG = .0202                             # the existing scans' pixel pitch (finest neighbour angle)
COARSE = 2                                    # visibility is found on COARSE x COARSE pixels when that still leaves
                                              # 2 x N_POINTS visible points (else at full resolution)
STEM, LEAF, TASSEL = 0, 1, 2


# ---------------------------------------------------------------- plan
_cache = {}


def genotypes() -> tuple[list[str], dict]:
    if "g" not in _cache:
        import g92_final_calibration as g92
        training, _ = g92.fin.split(g92.R)
        _cache["g"] = (sorted(training), training)
    return _cache["g"]


def tassel_days() -> dict:
    """Median tassel day per genotype, days since each plant's first scan (cached)."""
    f = DATA / "tassel_days.json"
    if not f.exists():
        import datetime as dt
        from collections import defaultdict
        from phenoparse import g23_growth_fit as g23
        by = defaultdict(list)
        for p, r in json.loads((ROOT / "data" / "g4d_tassel.json").read_text()).items():
            first = re.search(r"(\d{4}-\d{2}-\d{2})", str(g23.plant_scans(p)[0][1]))[1]
            by[p.split("-")[2]].append((dt.date.fromisoformat(r["tassel_date"]) - dt.date.fromisoformat(first)).days)
        DATA.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({g: float(np.median(v)) for g, v in sorted(by.items())}, indent=1))
    return json.loads(f.read_text())


def cameras() -> list[dict]:
    if "c" not in _cache:
        _cache["c"] = json.loads((DATA / "existing_cameras.json").read_text())
    return _cache["c"]


def plan(i: int) -> dict:
    G, training = genotypes()
    g = G[i % len(G)]
    rng = np.random.default_rng(SEED0 + i)
    T = tassel_days()[g]
    day = float((T + POST_DAYS) * rng.beta(2., 1.))
    p = {"index": i, "name": f"PFT_{i:06d}", "genotype": g, "start_plant": training[g][(i // len(G)) % len(training[g])],
         "seed": SEED0 + i, "day": day, "tassel_day": T, "tassel": day >= T}
    t = {"enabled": 1, "seed": SEED0 + i, "scale": rng.uniform(*TASSEL_SCALE),
         "branchNodeCount": int(rng.integers(5, 15)), "spikeNodeCount": int(rng.integers(18, 31)),
         "secondaryInsertionAngle": rng.uniform(25., 50.), "matureDroopStrength": abs(rng.normal(0., .614))}
    p["tassel_params"] = t
    p["exertion_final_m"] = rng.uniform(*EXERTION_M)
    p["exertion_m"] = p["exertion_final_m"] * min(1., max(0., (day - T) / EMERGE_DAYS)) if p["tassel"] else 0.
    p["camera_source"] = int(rng.integers(len(cameras())))
    p["camera_azimuth_deg"] = float(rng.uniform(0., 360.))
    p["sample_seed"] = int(rng.integers(2 ** 31))
    return p


# ---------------------------------------------------------------- plant
def grow(p: dict, tmp: Path) -> Path:
    """Run the frozen generator; return the plant.xml of the kept day."""
    import g92_final_calibration as g92
    _, training = genotypes()
    cmd = [str(x) for x in g92.command(p["start_plant"], p["genotype"], training[p["genotype"]], p["seed"], tmp)]
    r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if r.returncode:
        raise RuntimeError(f"generator exit {r.returncode}: {r.stderr[-500:]}")
    days = sorted(float(d.name[4:]) for d in tmp.glob("day_*"))
    keep = max([d for d in days if d <= p["day"]] or days[:1])
    p["generated_day"], p["last_generated_day"] = keep, days[-1]
    return tmp / f"day_{keep:05.1f}" / "plant.xml"


def read_obj(path: Path):
    """v, vt, vn and the faces as (object, material, corners[m, 3, 3] of v/vt/vn indices, -1 if absent),
    a new group at every o or usemtl line."""
    V, VT, VN, groups = [], [], [], []
    obj, mtl, cur = "", "", None
    for line in open(path):
        if line.startswith("v "):
            V.append(line.split()[1:4])
        elif line.startswith("vt "):
            VT.append(line.split()[1:3])
        elif line.startswith("vn "):
            VN.append(line.split()[1:4])
        elif line.startswith(("o ", "usemtl ")):
            if line.startswith("o "):
                obj = line.split()[1]
            else:
                mtl = line.split()[1]
            cur = (obj, mtl, [])
            groups.append(cur)
        elif line.startswith("f "):
            corners = []
            for t in line.split()[1:4]:
                ix = (t.split("/") + ["", ""])[:3]
                corners.append([int(x) - 1 if x else -1 for x in ix])
            if cur is None:
                cur = (obj, mtl, [])
                groups.append(cur)
            cur[2].append(corners)
    return (np.array(V, float), np.array(VT, float).reshape(-1, 2), np.array(VN, float).reshape(-1, 3),
            [(o, m, np.array(c, int).reshape(-1, 3, 3)) for o, m, c in groups if c])


def part(name, V, VT, VN, corners, sem, inst, mat) -> dict:
    """One labelled part with its own vertex, UV and normal arrays (one entry per distinct v/vt/vn corner)."""
    flat = corners.reshape(-1, 3)
    uniq, inv = np.unique(flat, axis=0, return_inverse=True)
    uv = VT[uniq[:, 1]] if len(VT) and (uniq[:, 1] >= 0).all() else np.zeros((len(uniq), 2))
    n = VN[uniq[:, 2]] if len(VN) and (uniq[:, 2] >= 0).all() else np.zeros((len(uniq), 3))
    return orient({"name": name, "V": V[uniq[:, 0]], "UV": uv, "N": n, "F": inv.reshape(-1, 3), "sem": sem,
                   "inst": inst, "mat": mat})


def orient(q: dict) -> dict:
    """Wind each face to agree with its corners' normals. Maize.exe winds 79% of tassel faces against their normals,
    and a renderer that sees a face's back shades it with the normal turned away (the tassel renders black)."""
    T = q["V"][q["F"]]
    fn = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    bad = np.sum(fn * q["N"][q["F"]].sum(1), 1) < 0
    q["F"] = np.where(bad[:, None], q["F"][:, ::-1], q["F"])
    return q


def mesh_plant(xml: Path, tmp: Path, maize):
    """Leaves and stem by the render engine (stem moved 5 cm under the soil, as g47_remesh does), with materials
    and leaf normals set as g47_field.fix_obj does for the figures."""
    import g47_field as gf
    import g47_remesh
    tree = ET.parse(xml)
    ctrl = tree.getroot().find("Tiller").find("stemCtrl")
    if ctrl is not None:
        ctrl.set("p0y", f"{min(float(ctrl.get('p0y')), -g47_remesh.BELOW):.8f}")
    x = tmp / "_render.xml"
    tree.write(x)
    maize.load_xml(str(x))
    maize.rebuild()
    maize.save_obj(str(tmp / "_render.obj"))
    gf.fix_obj(tmp / "_render.obj")
    return read_obj(tmp / "_render.obj")


def mesh_tassel(xml: Path, tmp: Path, inst: int):
    """The tassel part from Maize.exe and the y of the stem top it hangs on."""
    subprocess.run([str(EXE), "--headless", "--from-xml", str(xml), "--output", str(tmp / "_tassel"),
                    "--export-skeleton"], capture_output=True, stdin=subprocess.DEVNULL, check=True)
    V, VT, VN, groups = read_obj(tmp / "_tassel.obj")
    tassel = np.concatenate([c for o, m, c in groups if o == "tassel"])
    stem = np.concatenate([c for o, m, c in groups if m == "maize_stem" and o != "tassel"])
    # the skeleton's tassel: the trailing run of two-vertex lines (centerline segments), after the stem and leaf lines
    sv, sl = [], []
    for line in open(tmp / "_tassel_skeleton.obj"):
        if line.startswith("v "):
            sv.append(line.split()[1:4])
        elif line.startswith("l "):
            sl.append([int(a) - 1 for a in line.split()[1:]])
    k = len(sl)
    while k and len(sl[k - 1]) == 2:
        k -= 1
    segments = np.array(sv, float)[np.array(sl[k:], int)] if k < len(sl) else np.zeros((0, 2, 3))
    return (part("tassel", V, VT, VN, tassel, TASSEL, inst, "tassel"), float(V[np.unique(stem[:, :, 0])][:, 1].max()),
            segments)


def cylinder(p0: np.ndarray, p1: np.ndarray, r: float, k: int = 12) -> dict:
    """Peduncle: an open cylinder with UVs (u around, v along) and outward normals; stem material."""
    a = np.linspace(0, 2 * np.pi, k + 1)                      # seam vertex repeated for the UVs
    ring = np.c_[np.cos(a), np.zeros(k + 1), np.sin(a)]
    V = np.r_[ring * r + p0, ring * r + p1]
    UV = np.r_[np.c_[a / (2 * np.pi), np.zeros(k + 1)], np.c_[a / (2 * np.pi), np.ones(k + 1)]]
    F = [[j, j + 1, k + 1 + j] for j in range(k)] + [[j + 1, k + 2 + j, k + 1 + j] for j in range(k)]
    return orient({"name": "stem", "V": V, "UV": UV, "N": np.r_[ring, ring], "F": np.array(F), "sem": STEM,
                   "inst": 0, "mat": "stem"})


def build(p: dict, tmp: Path, maize) -> dict:
    """Parts as (V, F, semantic, instance) plus the descriptor tree and midribs."""
    xml = grow(p, tmp / "gen")
    tree = ET.parse(xml)
    root = tree.getroot()
    t = root.find("Tassel")
    for k, v in {**p["tassel_params"], "enabled": int(p["tassel"])}.items():
        t.set(k, f"{v:.6g}" if isinstance(v, float) else str(v))
    desc = tmp / "plant.xml"
    tree.write(desc, xml_declaration=True, encoding="UTF-8")
    V, VT, VN, groups = mesh_plant(desc, tmp, maize)
    n_leaves = len(root.find("Tiller").find("leaves").findall("leaf"))
    parts, midribs = [], {}
    for name, mtl, c in groups:
        if name.startswith("stem"):
            parts.append(part("stem", V, VT, VN, c, STEM, 0, "stem"))
        elif name.startswith("leaf_"):
            k = int(name[5:])
            parts.append(part(name, V, VT, VN, c, LEAF, k + 1, "leaf"))
            f = c[:, :, 0]                                 # leaf grid: columns run across the blade
            first, cols, n = int(f.min()), int(f[0][2] - f[0][0]), len(np.unique(f))
            if cols > 0 and n % cols == 0:
                midribs[k] = V[first + np.arange(n // cols) * cols + cols // 2]
    sv = next(q["V"] for q in parts if q["name"] == "stem")
    top_y = sv[:, 1].max()
    near = sv[sv[:, 1] > top_y - .02]
    centre = near.mean(0)
    r_top = float(np.median(np.hypot(near[:, 0] - centre[0], near[:, 2] - centre[2])))
    segments, peduncle = np.zeros((0, 2, 3)), None
    if p["tassel"]:
        tp, exe_top, segments = mesh_tassel(desc, tmp, n_leaves + 1)
        lift = np.array([0., (top_y - exe_top) + p["exertion_m"], 0.])
        tp["V"] = tp["V"] + lift
        segments = segments + lift
        peduncle = np.array([centre[0], top_y + p["exertion_m"], centre[2]])
        parts.append(tp)
        if p["exertion_m"] > 1e-4:
            parts.append(cylinder(np.array([centre[0], top_y - .01, centre[2]]),
                                  np.array([centre[0], top_y + p["exertion_m"], centre[2]]), .6 * r_top))
        p["tassel_base_y"] = float(top_y + p["exertion_m"])
    p["stem_top_y"], p["n_leaves"] = float(top_y), n_leaves
    return {"parts": parts, "tree": tree, "midribs": midribs, "n_leaves": n_leaves, "tassel_segments": segments,
            "peduncle_top": peduncle}


# ---------------------------------------------------------------- scan
def camera(p: dict, plant_top: float) -> tuple[np.ndarray, float]:
    """Camera-to-world (OpenGL: looks down -z, y up, no roll). The existing set frames each camera to its plant
    (G124 stats on 600 plants: corr with the plant top 0.96 distance, 0.84 height, 0.99 aim point), so an existing
    camera's distance, height and aim point, each relative to its plant's top, are scaled to this plant's top and
    turned to a new azimuth. Pixel pitch: the existing scans' finest neighbour angle (0.0202 deg)."""
    c = cameras()[p["camera_source"]]
    s = plant_top / c["cloud_ymax"]
    az = math.radians(p["camera_azimuth_deg"])
    pos = np.array([s * c["radius"] * math.cos(az), s * c["height"], s * c["radius"] * math.sin(az)])
    tgt = np.array([0., s * c["target_y"], 0.])
    fwd = (tgt - pos) / np.linalg.norm(tgt - pos)
    right = np.cross(fwd, [0., 1., 0.])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = right, up, -fwd, pos
    p["camera_scale"] = s
    return M, math.radians(PIXEL_DEG)


def sample_surface(parts, n_total: int, rng) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tris, sem, ins = [], [], []
    for q in parts:
        T = q["V"][q["F"]]
        tris.append(T)
        sem.append(np.full(len(T), q["sem"], np.uint8))
        ins.append(np.full(len(T), q["inst"], np.int32))
    T, sem, ins = np.concatenate(tris), np.concatenate(sem), np.concatenate(ins)
    area = .5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
    pick = rng.choice(len(T), n_total, p=area / area.sum())
    u, v = rng.random((2, n_total))
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    P = T[pick, 0] + u[:, None] * (T[pick, 1] - T[pick, 0]) + v[:, None] * (T[pick, 2] - T[pick, 0])
    return P, sem[pick], ins[pick], float(area.sum())


def scan(parts, c2w: np.ndarray, pitch: float, rng) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Visible surface from the camera at the coarse pixel pitch, or the full one if too few points are seen."""
    for k in (COARSE, 1):
        out = visible(parts, c2w, k * pitch, rng)
        if out is not None and (len(out[0]) >= 2 * N_POINTS or k == 1):
            P, sem, ins = out
            if len(P) < N_POINTS:
                raise RuntimeError(f"only {len(P)} visible points")
            pick = rng.choice(len(P), N_POINTS, replace=False)
            return P[pick], sem[pick], ins[pick]


def visible(parts, c2w: np.ndarray, pitch: float, rng):
    """Dense surface samples, the nearest one per pixel of angular size `pitch`."""
    pos = c2w[:3, 3]
    _, _, _, area = sample_surface(parts, 10, rng)
    depth = np.linalg.norm(pos - [0., pos[1], 0.])
    n = int(min(8e6, max(2e5, SAMPLES_PER_PIXEL * area / (depth * pitch) ** 2)))
    P, sem, ins, _ = sample_surface(parts, n, rng)
    keep = P[:, 1] >= 0.                                    # nothing below the soil
    P, sem, ins = P[keep], sem[keep], ins[keep]
    w2c = np.linalg.inv(c2w)
    q = P @ w2c[:3, :3].T + w2c[:3, 3]
    z = -q[:, 2]
    front = z > 1e-3
    P, sem, ins, q, z = P[front], sem[front], ins[front], q[front], z[front]
    px = np.floor(np.arctan2(q[:, 0], z) / pitch).astype(np.int64)
    py = np.floor(np.arctan2(q[:, 1], z) / pitch).astype(np.int64)
    key = (px - px.min()) * (py.max() - py.min() + 1) + (py - py.min())
    order = np.lexsort((z, key))
    first = np.r_[True, key[order][1:] != key[order][:-1]]
    vis = order[first]
    return P[vis], sem[vis], ins[vis]


# ---------------------------------------------------------------- files
def ply_bytes(P, sem, ins) -> bytes:
    head = (f"ply\nformat binary_little_endian 1.0\ncomment PhenoFrameTassel128k (G124)\n"
            "comment semantic: 0 stem (incl. peduncle), 1 leaf (blade and sheath), 2 tassel\n"
            "comment instance: 0 stem, k+1 leaf with descriptor id k, n_leaves+1 tassel\n"
            f"element vertex {len(P)}\n"
            "property double x\nproperty double y\nproperty double z\nproperty uchar semantic\n"
            "property int instance\nend_header\n").encode()
    a = np.empty(len(P), [("x", "<f8"), ("y", "<f8"), ("z", "<f8"), ("semantic", "u1"), ("instance", "<i4")])
    a["x"], a["y"], a["z"], a["semantic"], a["instance"] = P[:, 0], P[:, 1], P[:, 2], sem, ins
    return head + a.tobytes()


def pose_json(c2w) -> str:
    return json.dumps({"position": c2w[:3, 3].tolist(), "rotation": Rotation.from_matrix(c2w[:3, :3]).as_quat().tolist(),
                       "cameraToWorld": c2w.ravel().tolist(), "worldToCamera": np.linalg.inv(c2w).ravel().tolist()},
                      indent=4)


def resample(line: np.ndarray, k: int) -> np.ndarray:
    s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    t = np.linspace(0., s[-1], k)
    return np.c_[[np.interp(t, s, line[:, j]) for j in range(3)]].T


def skeleton_files(tree, midribs: dict, segments: np.ndarray, peduncle_top) -> tuple[str, str]:
    """_skeleton.xml and _skeleton.obj: the stem (stemCtrl, continued up the peduncle to the tassel's base when there
    is one), 40 points along each leaf's midrib, and the tassel's centerline segments (Maize.exe's tassel skeleton,
    moved with the tassel). OBJ: one polyline for the stem, one per leaf (descriptor-id order), then one two-vertex
    line per tassel segment. XML: <stemCtrl>, <peduncle> (if any), <leaves>, <tassel segments=N> of <segment>."""
    root = tree.getroot()
    til = root.find("Tiller")
    ctrl = til.find("stemCtrl")
    stem = np.array([[float(ctrl.get(f"p{j}{a}")) for a in "xyz"] for j in range(int(ctrl.get("count")))])
    if peduncle_top is not None and peduncle_top[1] > stem[-1][1] + 1e-4:
        stem = np.r_[stem, [peduncle_top]]
    sk = ET.Element("plantSkeleton", species=root.get("species", "Maize"), phenotypeId=root.get("phenotypeId", ""))
    t = ET.SubElement(sk, "Tiller", {k: til.get(k) for k in ("type", "radius", "alpha", "stemShrink") if til.get(k)},
                      useStemCtrlOverrides="1")
    t.append(ctrl)
    if len(stem) > int(ctrl.get("count")):
        ET.SubElement(t, "peduncle", {f"p{j}{a}": f"{stem[-2 + j][n]:.8g}" for j in range(2)
                                      for n, a in enumerate("xyz")})
    leaves = ET.SubElement(t, "leaves", number=str(len(midribs)))
    obj = ["# Plant skeleton (leaves connected to stem); leaf lines follow each meshed leaf's midrib"]
    lines = [stem] + [resample(midribs[k], 40) for k in sorted(midribs)]
    for k in sorted(midribs):
        e = ET.SubElement(leaves, "leaf", id=str(k), leafAzimuthDeg=str(
            til.find("leaves").findall("leaf")[k].get("leafAzimuthDeg")))
        pts = resample(midribs[k], 40)
        ET.SubElement(e, "ctrlCenter", {"count": "40", **{f"p{j}{a}": f"{pts[j][n]:.8g}" for j in range(40)
                                                         for n, a in enumerate("xyz")}})
    if len(segments):
        ts = ET.SubElement(t, "tassel", segments=str(len(segments)))
        for a, b in segments:
            ET.SubElement(ts, "segment", {f"{e}{c}": f"{q[n]:.6g}" for e, q in (("p0", a), ("p1", b))
                                          for n, c in enumerate("xyz")})
    lines += [s for s in segments]
    off = 1
    for line in lines:
        obj += [f"v {x:.9g} {y:.9g} {z:.9g}" for x, y, z in line]
        obj.append("l " + " ".join(str(off + j) for j in range(len(line))))
        off += len(line)
    ET.indent(sk)
    return ET.tostring(sk, encoding="unicode", xml_declaration=True), "\n".join(obj) + "\n"


MTL = """# G124 materials: leaf blades and sheaths, stem (and peduncle), tassel
newmtl leaf
Ka 1 1 1
Kd 1 1 1
Ks 0.04 0.04 0.04
Ns 30
illum 2
map_Kd textures/maize_leaf.png
map_Bump textures/maize_leaf_normal.png

newmtl stem
Ka 1 1 1
Kd 1 1 1
Ks 0.03 0.03 0.03
Ns 20
illum 2
map_Kd textures/maize_stem_texture.png
map_Bump textures/maize_stem_normal.png

newmtl tassel
Ka 1 1 1
Kd 1 1 1
Ks 0.02 0.02 0.02
Ns 10
illum 2
map_Kd textures/maize_tassel.png
map_Bump textures/maize_tassel_normal.png
"""


def write_materials(folder: Path) -> None:
    """maize.mtl and textures/ (scripts/g124_textures.py) next to the meshes that use them."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "maize.mtl").write_text(MTL)
    shutil.copytree(DATA / "textures", folder / "textures", dirs_exist_ok=True)


def write_mesh(parts, path: Path) -> None:
    """The scanned mesh as one textured OBJ (maize.mtl), one object per part: stem, leaf_<id>, tassel."""
    lines, off = [f"# {path.stem}: G124 mesh, metres, y up; objects stem, leaf_<descriptor id>, tassel",
                  "mtllib maize.mtl"], 1
    for q in parts:
        lines += [f"o {q['name']}", f"usemtl {q['mat']}"]
        lines += [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in q["V"]]
        lines += [f"vt {u:.5f} {v:.5f}" for u, v in q["UV"]]
        lines += [f"vn {x:.4f} {y:.4f} {z:.4f}" for x, y, z in q["N"]]
        lines += [f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}" for a, b, c in q["F"] + off]
        off += len(q["V"])
    path.write_text("\n".join(lines) + "\n")


def make_plant(i: int, out: Path, maize) -> dict:
    p = plan(i)
    tmp = WORK / "tmp" / f"{p['name']}_{os.getpid()}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    try:
        b = build(p, tmp, maize)
        top = max(float(q["V"][:, 1].max()) for q in b["parts"])
        c2w, pitch = camera(p, top)
        rng = np.random.default_rng(p["sample_seed"])
        P, sem, ins = scan(b["parts"], c2w, pitch, rng)
        sx, so = skeleton_files(b["tree"], b["midribs"], b["tassel_segments"], b["peduncle_top"])
        p["plant_top_y"] = top
        p["points_per_class"] = {k: int((sem == s).sum()) for k, s in (("stem", STEM), ("leaf", LEAF), ("tassel", TASSEL))}
        out.mkdir(parents=True, exist_ok=True)
        n = p["name"]
        shutil.copy(tmp / "plant.xml", out / f"{n}.xml")
        (out / f"{n}.ply").write_bytes(ply_bytes(P, sem, ins))
        (out / f"{n}_camera_pose.json").write_text(pose_json(c2w))
        (out / f"{n}_skeleton.xml").write_text(sx)
        (out / f"{n}_skeleton.obj").write_text(so)
        write_mesh(b["parts"], out / f"{n}_mesh.obj")
        (out / f"{n}_meta.json").write_text(json.dumps(p, indent=1, default=float))      # written last: plant done
        return p
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------- shards
def engine():
    import g47_remesh
    g47_remesh.RENDER_DLL = RENDER_DLL
    return g47_remesh.engine()


def pid_alive(pid: int) -> bool:
    r = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True,
                       stdin=subprocess.DEVNULL)
    return str(pid) in r.stdout


def claim() -> int | None:
    (WORK / "claims").mkdir(parents=True, exist_ok=True)
    for s in range(N // SHARD):
        if (OUT / f"shard_{s:03d}.tar.gz").exists():
            continue
        c = WORK / "claims" / f"shard_{s:03d}"
        try:
            fd = os.open(c, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            return s
        except FileExistsError:
            try:
                owner = int(c.read_text() or 0)
            except (OSError, ValueError):
                continue
            if owner and not pid_alive(owner):
                c.write_text(str(os.getpid()))
                time.sleep(1)
                if c.read_text() == str(os.getpid()):
                    return s
    return None


def pack(s: int, stage: Path) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    part = OUT / f"shard_{s:03d}.tar.gz.part"
    with tarfile.open(part, "w:gz", compresslevel=6) as tf:
        for f in sorted(stage.iterdir()):
            tf.add(f, arcname=f"shard_{s:03d}/{f.name}")              # textures/ goes in recursively
    part.replace(OUT / f"shard_{s:03d}.tar.gz")


def work() -> None:
    maize = engine()
    log = DATA / "work.log"
    while (s := claim()) is not None:
        stage = WORK / "stage" / f"shard_{s:03d}"
        t0 = time.time()
        fails = 0
        for i in range(s * SHARD, (s + 1) * SHARD):
            if (stage / f"PFT_{i:06d}_meta.json").exists():
                continue
            try:
                make_plant(i, stage, maize)
            except Exception as e:                               # noqa: BLE001 - logged, plant skipped
                fails += 1
                with open(log, "a") as fh:
                    fh.write(f"{time.strftime('%F %T')} plant {i} FAILED: {e!r}\n")
        write_materials(stage)
        pack(s, stage)
        shutil.rmtree(stage, ignore_errors=True)
        (WORK / "claims" / f"shard_{s:03d}").unlink(missing_ok=True)
        with open(log, "a") as fh:
            fh.write(f"{time.strftime('%F %T')} shard {s} done in {(time.time() - t0) / 60:.1f} min, {fails} failed\n")


def status() -> None:
    done = sorted(OUT.glob("shard_*.tar.gz")) if OUT.exists() else []
    staged = sum(len(list(d.glob("*_meta.json"))) for d in (WORK / "stage").glob("shard_*")) if (WORK / "stage").exists() else 0
    print(f"{len(done)} of {N // SHARD} shards done in {OUT} ({len(done) * SHARD} plants), {staged} plants in open shards")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "sample":
        m = engine()
        write_materials(Path(sys.argv[3]))
        r = make_plant(int(sys.argv[2]), Path(sys.argv[3]), m)
        print(json.dumps({k: r[k] for k in ("name", "genotype", "day", "tassel", "generated_day", "exertion_m",
                                            "n_leaves", "plant_top_y", "points_per_class")}, default=float))
    elif cmd == "work":
        work()
    elif cmd == "status":
        status()
