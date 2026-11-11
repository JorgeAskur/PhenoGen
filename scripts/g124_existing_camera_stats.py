"""G124: the camera placement and point clouds of ProceduralDataWithTassels (the set the 128k tassel dataset copies).

Streams the tar and keeps only plants whose id is a multiple of EVERY (members are in random order, so a plant's three
files arrive far apart). Each file is reduced to a few numbers as soon as it is read; a cloud keeps only 1,000 random
points and the 1,000 points nearest its centre (a contiguous patch, for the scanner's angular pitch). Per plant:
camera position in cylindrical terms about the plant axis (y up, plant at the origin), the point on the optical axis
nearest the plant axis, the plant's top, the cloud's size, its largest angle off the optical axis, and the median
angle between neighbouring rays in the patch.

    python scripts/g124_existing_camera_stats.py [N]     # -> data/g124_tassel_dataset/existing_cameras.json
"""
import json
import re
import sys
import tarfile
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
TAR = Path("Z:/data/vazque81/MaizeData/ProceduralDataWithTassels.tar")
OUT = ROOT / "data" / "g124_tassel_dataset"
EVERY = 10
KEEP = 1000


def read_ply(b: bytes) -> np.ndarray:
    h = b.index(b"end_header") + len(b"end_header")
    h += 1 if b[h:h + 1] == b"\n" else 2
    head = b[:h].decode()
    n = int(re.search(r"element vertex (\d+)", head)[1])
    props = re.findall(r"property (\w+) (\w+)", head)
    dt = np.dtype([(name, {"double": "<f8", "float": "<f4", "uchar": "u1", "int": "<i4"}[t]) for t, name in props])
    a = np.frombuffer(b, dt, count=n, offset=h)
    return np.c_[a["x"], a["y"], a["z"]]


def summarise(kind: str, data: bytes, rng) -> dict:
    if kind == "_camera_pose.json":
        c2w = np.array(json.loads(data)["cameraToWorld"]).reshape(4, 4)
        return {"pos": c2w[:3, 3], "fwd": -c2w[:3, 2], "up": c2w[:3, 1]}        # OpenGL camera: looks down -z
    if kind == ".ply":
        p = read_ply(data)
        rand = p[rng.choice(len(p), min(KEEP, len(p)), replace=False)].astype(np.float32)
        patch = p[cKDTree(p).query(p.mean(0), min(KEEP, len(p)))[1]].astype(np.float32)
        return {"n": len(p), "ymin": float(p[:, 1].min()), "ymax": float(p[:, 1].max()), "rand": rand, "patch": patch}
    xml = data.decode()
    return {"leaves": int(re.search(r'<leaves number="(\d+)"', xml)[1]),
            "tassel": int(re.search(r'<Tassel enabled="(\d)"', xml)[1]) if "<Tassel" in xml else -1}


def row(pid: int, s: dict) -> dict:
    c, p = s["_camera_pose.json"], s[".ply"]
    pos, fwd = c["pos"], c["fwd"]
    t = -(pos[0] * fwd[0] + pos[2] * fwd[2]) / max(fwd[0] ** 2 + fwd[2] ** 2, 1e-12)
    tgt = pos + t * fwd
    unit = lambda q: (q - pos) / np.linalg.norm(q - pos, axis=1, keepdims=True)
    off = np.degrees(np.arccos(np.clip(unit(p["rand"]) @ fwd, -1, 1)))
    rays = unit(p["patch"])
    pitch = np.degrees(np.arccos(np.clip(np.sum(rays * rays[cKDTree(rays).query(rays, 2)[1][:, 1]], 1), -1, 1)))
    return {"id": pid, "pos": pos.round(4).tolist(), "radius": float(np.hypot(pos[0], pos[2])),
            "height": float(pos[1]), "azimuth_deg": float(np.degrees(np.arctan2(pos[2], pos[0]))),
            "fwd": fwd.round(4).tolist(), "up": c["up"].round(4).tolist(), "target_y": float(tgt[1]),
            "target_xz": float(np.hypot(tgt[0], tgt[2])), "points": p["n"], "cloud_ymin": p["ymin"],
            "cloud_ymax": p["ymax"], "max_off_axis_deg": float(off.max()),
            "ray_pitch_deg": float(np.median(pitch)), **s[".xml"]}


def main(n: int) -> None:
    rng = np.random.default_rng(0)
    pending, rows, seen = {}, [], 0
    with tarfile.open(TAR, "r|*") as tf:
        for m in tf:
            seen += 1
            k = re.match(r"ProcMaize_(\d+)(_camera_pose\.json|\.ply|\.xml)$", m.name.split("/")[-1])
            if not k or not m.isfile() or int(k[1]) % EVERY:
                continue
            pid = int(k[1])
            pending.setdefault(pid, {})[k[2]] = summarise(k[2], tf.extractfile(m).read(), rng)
            if len(pending[pid]) == 3:
                rows.append(row(pid, pending.pop(pid)))
                if len(rows) % 100 == 0:
                    print(f"{len(rows)} plants after {seen} members, {len(pending)} pending", flush=True)
                if len(rows) >= n:
                    break
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "existing_cameras.json").write_text(json.dumps(rows))
    a = lambda key: np.array([r[key] for r in rows], float)
    for key in ("radius", "height", "target_y", "target_xz", "points", "cloud_ymax", "max_off_axis_deg",
                "ray_pitch_deg"):
        q = np.percentile(a(key), [0, 5, 50, 95, 100]).round(4)
        print(f"{key:18s} min/5/50/95/max {q.tolist()}")
    print("up vectors (first 3):", [r["up"] for r in rows[:3]])
    for key in ("height", "radius", "target_y", "max_off_axis_deg"):
        print(f"corr({key}, plant top) = {np.corrcoef(a(key), a('cloud_ymax'))[0, 1]:.3f}")
    print(len(rows), "plants")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 600)
