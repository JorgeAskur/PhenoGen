"""G47: a 10 x 10 field of generated maize growing over 36 days (generator v3, the main method).

Rows run along x, ROW_GAP apart; plants every PLANT_GAP along a row, with a little placement noise. Each row
is one genotype (the seven with growth fits; rows 8-10 repeat the first three). Every plant is a new v3
plant grown from its genotype's seedling (the interim training plant's first scan) with its own seed, one
descriptor a day (``--span 36``), exactly as the benchmark's new plants. Plants are grown alone, as in the
greenhouse; in the field each is turned about its stem so its leaf plane lies across the row (maize in
rows orients its leaves into the gap between rows), with real spread around that.

    python scripts/g47_field.py grow          # 100 plants -> data/g47_field/plants/r<row>_c<col>_<G>/day_XXX.X/
    python scripts/g47_field.py combine       # textures, layout.json, one field mesh per day (meshes/field_day_XXX.glb)
    python scripts/g47_field.py freeze        # hold each plant at its genotype's last pre-tassel day (then combine again)

Textures: data/g47_field/textures/ (scripts/g47_textures.py: colour and normal maps for leaf and stem; the engine's
flat images, data/ProceduralDataWithTassels, are copied in only when none are there).
The engine's plant.obj carries per-vertex texture coordinates and a maize.mtl naming both images, but no
``usemtl``, so viewers showed it untextured; ``combine`` adds ``usemtl stem`` / ``usemtl leaf`` after each
object line and points every maize.mtl at ../../../textures/ (geometry untouched). The field meshes embed
the textures (two textured meshes per day: leaves and stems).

With G47_FIT=g48 in the environment the plants use the G48 growth fits (the stem stops at a real height)
and everything goes to data/g47_field_g48/ (same seeds and layout). Resumes: finished plants are skipped. Mesh units are metres, y up (as the engine writes them).
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import g31_interim as v2i  # noqa: E402
import g4d_interim_benchmark as ib  # noqa: E402

import os

# G47_FIT=g48: the plants use the growth fits that know when the stem stops (G48), in their own folder
FIT = os.environ.get("G47_FIT", "v3")
OUT = Path("data/g47_field" if FIT == "v3" else f"data/g47_field_{FIT}")
# where the plants, field meshes, textures and layout live: G47_DATA (e.g. the release copy on D:), else OUT
DATA = Path(os.environ["G47_DATA"]) if os.environ.get("G47_DATA") else OUT


def growth_fit(seedling: str) -> Path:
    if FIT == "g48":
        return Path("data/g48_growth_fit") / f"{seedling.split('-')[2]}_{seedling}.json"
    return v2i.fit_of(seedling)
ROWS = COLS = 10
ROW_GAP, PLANT_GAP = .76, .25          # m: 30-inch rows, ~4 plants per metre of row
JITTER_M, PLANE_SD = .03, 15.          # placement noise (m) and leaf-plane spread around "across the row" (deg)
SPAN = 36
SEED0 = 4001
GENOTYPES = ["B73", "B104", "CML247", "DK8", "EP1", "F196", "B65"]
TEXTURES = Path("data/ProceduralDataWithTassels")
MATERIALS = {"leaf": "maize_leaf.png", "stem": "maize_stem_texture.png"}
FIXED = "# g47: materials assigned, leaf normals flipped"


def plan() -> list[dict]:
    train = {p.split("-")[2]: p for p in ib.TRAIN}
    rng = np.random.default_rng(47)
    rows = []
    for r in range(ROWS):
        g = GENOTYPES[r % len(GENOTYPES)]
        for c in range(COLS):
            rows.append({"row": r, "col": c, "genotype": g, "seedling": train[g], "seed": SEED0 + r * COLS + c,
                         "x": c * PLANT_GAP + float(rng.normal(0, JITTER_M)), "z": r * ROW_GAP + float(rng.normal(0, JITTER_M)),
                         "plane_offset_deg": float(rng.normal(0, PLANE_SD)), "folder": f"r{r}_c{c}_{g}"})
    return rows


def grow() -> None:
    for p in plan():
        out = DATA / "plants" / p["folder"]
        if (out / "plant_effects.json").exists():
            continue
        cmd = [sys.executable, "-m", "phenoparse.g38_generator_v3", p["seedling"], "--genotype", p["genotype"],
               "--params", str(growth_fit(p["seedling"])), "--seed", str(p["seed"]), "--out", str(out),
               "--variation", str(v2i.VARIATION), "--hold", "5", "--width-scale", "0.35", "--span", str(SPAN)]
        print(out, "exit", subprocess.run(cmd, stdout=subprocess.DEVNULL).returncode, flush=True)


def read_obj(path: Path, uv: bool = False):
    """Vertices, triangles and, per triangle, whether it belongs to a leaf (else the stem); with ``uv`` also
    the per-vertex texture coordinates (the engine numbers v, vt and vn alike)."""
    verts, faces, leaf, current, tex = [], [], [], False, []
    for line in open(path):
        if line.startswith("v "):
            verts.append(line.split()[1:4])
        elif uv and line.startswith("vt "):
            tex.append(line.split()[1:3])
        elif line.startswith("f "):
            idx = [int(t.split("/")[0]) - 1 for t in line.split()[1:]]
            for k in range(1, len(idx) - 1):           # fan-split any polygon
                faces.append((idx[0], idx[k], idx[k + 1]))
                leaf.append(current)
        elif line.startswith("o "):
            current = line.split()[1].startswith("leaf")
    out = np.array(verts, float), np.array(faces, np.int64), np.array(leaf, bool)
    if uv:
        t = np.array(tex, float)
        assert len(t) == len(out[0]), f"{path}: {len(t)} texture coordinates for {len(out[0])} vertices"
        return (*out, t)
    return out


def leaf_plane(path: Path) -> float:
    """The plant's leaf plane (deg, mod 180, from +x toward +z) from its mesh: each leaf's direction is the
    horizontal direction of its point furthest from the stem axis."""
    v = read_obj(path)[0]
    groups: dict[str, list[int]] = {}
    obj = ""
    for line in open(path):
        if line.startswith("o "):
            obj = line.split()[1]
        elif line.startswith("f ") and obj.startswith("leaf"):
            groups.setdefault(obj, []).extend(int(t.split("/")[0]) - 1 for t in line.split()[1:])
    a = []
    for idx in groups.values():
        p = v[np.unique(idx)]
        far = p[np.argmax(np.hypot(p[:, 0], p[:, 2]))]
        a.append(np.arctan2(far[2], far[0]))
    a = np.array(a)
    return float(np.degrees(np.angle(np.mean(np.exp(2j * a))) / 2) % 180)


def turn(v: np.ndarray, theta_deg: float, x: float, z: float) -> np.ndarray:
    """Rotate about the stem (y) so a direction at azimuth a (from +x toward +z) ends at a + theta, then place."""
    t = np.radians(theta_deg)
    c, s = np.cos(t), np.sin(t)
    out = v.copy()
    out[:, 0] = c * v[:, 0] - s * v[:, 2] + x
    out[:, 2] = s * v[:, 0] + c * v[:, 2] + z
    return out


def days() -> list[str]:
    return [day_name(d) for d in range(SPAN + 1)]


def day_name(d: float) -> str:
    return f"day_{d:05.1f}"


def last_day(seedling: str) -> int:
    """The last generated day the generator has data for: its seedling plant's last scan before the tassel
    (G20). The model is fitted only on scans before it and has no flowering stop, so later days extrapolate
    (EP1 grew to a 2.7 m top leaf by day 36 against 1.5-2.0 m real plants, tassel included)."""
    rep = json.loads(Path(f"reports/g21_consolidated_{seedling}.json").read_text())
    raw = list(rep["raw"].values())
    cut = json.loads(Path("data/g4d_tassel.json").read_text())[seedling]["scans_before_tassel"]
    return int(np.floor(raw[cut - 1]["day"] - raw[0]["day"] + 1e-9))


def folder_for(p: dict, day: str) -> Path:
    """The plant's descriptor for a field day: held at its last pre-tassel day after it."""
    d = float(day[4:])
    return DATA / "plants" / p["folder"] / day_name(min(d, p.get("last_day", SPAN)))


def freeze() -> None:
    """Stop every plant at its genotype's last pre-tassel day: record it in layout.json, move the later
    (extrapolated) day folders to <plant>/after_tassel_extrapolated/, and drop the field meshes that change."""
    import shutil
    path = DATA / "layout.json"
    doc = json.loads(path.read_text())
    first_change = SPAN + 1
    for p in doc["plants"]:
        p["last_day"] = min(last_day(p["seedling"]), SPAN)
        first_change = min(first_change, p["last_day"] + 1)
        keep = DATA / "plants" / p["folder"] / "after_tassel_extrapolated"
        for d in range(p["last_day"] + 1, SPAN + 1):
            src = DATA / "plants" / p["folder"] / day_name(d)
            if src.exists():
                keep.mkdir(exist_ok=True)
                shutil.move(str(src), str(keep / src.name))
    doc["growth_stop"] = ("each plant is held at its genotype's last scan before the tassel (last_day): the generator has "
                          "no data after it and no flowering stop; later field days repeat that day")
    path.write_text(json.dumps(doc, indent=1))
    for d in range(first_change, SPAN + 1):
        (DATA / "meshes" / f"field_{day_name(d)}.glb").unlink(missing_ok=True)
    print({p["genotype"]: p["last_day"] for p in doc["plants"]}, "field meshes from day", first_change, "dropped")


def layout() -> list[dict]:
    """The plan plus each plant's turn: its final-day leaf plane brought across the row (90 deg) + its offset."""
    path = DATA / "layout.json"
    if path.exists():
        return json.loads(path.read_text())["plants"]
    last = days()[-1]
    rows = []
    for p in plan():
        plane = leaf_plane(DATA / "plants" / p["folder"] / last / "plant.obj")
        rows.append({**p, "leaf_plane_deg": plane, "turn_deg": 90. + p["plane_offset_deg"] - plane})
    path.write_text(json.dumps({"rows": ROWS, "cols": COLS, "row_gap_m": ROW_GAP, "plant_gap_m": PLANT_GAP,
                                "span_days": SPAN, "generator": "v3 (G38, hold 5, width 0.35)", "up": "y", "units": "m",
                                "plants": rows}, indent=1))
    return rows


def field_mesh(day: str, plants: list[dict] | None = None) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Every plant of one day, turned and placed, split by material: {"leaf"|"stem": (vertices, triangles, uv)}."""
    parts = {"leaf": ([], [], [], [0]), "stem": ([], [], [], [0])}
    for p in plants or layout():
        f = folder_for(p, day) / "plant.obj"
        if not f.exists():
            continue
        v, tri, leaf, uv = read_obj(f, uv=True)
        v = turn(v, p["turn_deg"], p["x"], p["z"])
        for name, sel in (("leaf", leaf), ("stem", ~leaf)):
            V, F, T, n = parts[name]
            used = np.unique(tri[sel])
            remap = np.full(len(v), -1)
            remap[used] = np.arange(len(used)) + n[0]
            V.append(v[used])
            T.append(uv[used])
            F.append(remap[tri[sel]])
            n[0] += len(used)
    return {k: (np.vstack(V), np.vstack(F), np.vstack(T)) for k, (V, F, T, _) in parts.items() if V}


def texture_plants() -> None:
    """Copy the textures in; give every plant mesh its materials (usemtl after each object) and point every
    maize.mtl at ../../../textures/. Idempotent."""
    import shutil
    (DATA / "textures").mkdir(parents=True, exist_ok=True)
    for f in MATERIALS.values():
        if not (DATA / "textures" / f).exists():      # keep textures already there (g47_textures.py writes better ones)
            shutil.copy(TEXTURES / f, DATA / "textures" / f)
    for folder in sorted((DATA / "plants").glob("*/day_*")):
        mtl = folder / "maize.mtl"
        text = mtl.read_text()
        for f in MATERIALS.values():
            text = text.replace(f"map_Kd {f}", f"map_Kd ../../../textures/{f}")
            bump = f.replace(".png", "_normal.png").replace("_texture", "")
            if (DATA / "textures" / bump).exists() and f"map_Bump ../../../textures/{bump}" not in text:
                kd = f"map_Kd ../../../textures/{f}"
                text = text.replace(kd, kd + f"\nmap_Bump ../../../textures/{bump}")
        mtl.write_text(text)
        fix_obj(folder / "plant.obj")


def fix_obj(obj: Path) -> None:
    """Materials per part (usemtl) and leaf normals turned the right way, once (marked by FIXED). The engine
    writes leaf normals (vn) facing away from the leaf's faces (99.5% of leaf corners on r0_c0_B73 day 36), so
    lit leaves shade black in viewers that use them; v, vt and vn share indices."""
    lines = obj.read_text().splitlines(keepends=True)
    if any(l.startswith(FIXED) for l in lines[:3]):     # done (a re-mesh puts its own mark first)
        return
    leaf_v, name = set(), ""
    for l in lines:
        if l.startswith("o "):
            name = l.split()[1]
        elif l.startswith("f ") and name.startswith("leaf"):
            leaf_v.update(int(t.split("/")[0]) - 1 for t in l.split()[1:])
    has_mtl = any(l.startswith("usemtl") for l in lines)
    out, k = [FIXED + "\n"], 0
    for l in lines:
        if l.startswith("vn "):
            if k in leaf_v:
                x, y, z = (float(c) for c in l.split()[1:4])
                l = f"vn {-x:.6g} {-y:.6g} {-z:.6g}\n"
            k += 1
        out.append(l)
        if l.startswith("o ") and not has_mtl:
            out.append("usemtl leaf\n" if l.split()[1].startswith("leaf") else "usemtl stem\n")
    obj.write_text("".join(out))


def combine() -> None:
    import trimesh
    from PIL import Image
    texture_plants()
    plants = layout()
    (DATA / "meshes").mkdir(parents=True, exist_ok=True)
    images = {k: Image.open(DATA / "textures" / f) for k, f in MATERIALS.items()}
    normals = {k: Image.open(DATA / "textures" / f.replace(".png", "_normal.png").replace("_texture", ""))
               for k, f in MATERIALS.items() if (DATA / "textures" / f.replace(".png", "_normal.png").replace("_texture", "")).exists()}
    for day in days():
        out = DATA / "meshes" / f"field_{day}.glb"
        if out.exists():
            continue
        scene = trimesh.Scene()
        n = 0
        for name, (v, f, uv) in field_mesh(day, plants).items():
            material = trimesh.visual.material.PBRMaterial(name=name, baseColorTexture=images[name], normalTexture=normals.get(name),
                                                           metallicFactor=0., roughnessFactor=.6, doubleSided=True)
            m = trimesh.Trimesh(v, f, visual=trimesh.visual.TextureVisuals(uv=uv, material=material), process=False)
            scene.add_geometry(m, node_name=f"{name}s", geom_name=f"{name}s")
            n += len(f)
        scene.export(out)
        print(out, f"{n:,} triangles", flush=True)


if __name__ == "__main__":
    {"grow": grow, "combine": combine, "freeze": freeze}[sys.argv[1]]()
