"""G124: preview sheet of sample plants, all seen from each plant's own camera: the full textured mesh (Blender render
from scripts/g124_render_blender.py, or a flat-shaded fallback coloured by
part), the labelled cloud by semantic class, and by instance.

    python scripts/g124_preview.py SAMPLE_DIR OUT.png      # SAMPLE_DIR from `g124_tassel_dataset.py sample`
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402

SEM = np.array([[.45, .30, .15], [.20, .60, .20], [.95, .75, .10]])
PART = {"stem": 0, "tassel": 2}
HALF = 22.                                                # half field of view of the Blender renders (deg)


def read_ply(ply: Path):
    b = ply.read_bytes()
    h = b.index(b"end_header\n") + len(b"end_header\n")
    n = int(b[:h].decode().split("element vertex ")[1].split()[0])
    a = np.frombuffer(b, [("x", "<f8"), ("y", "<f8"), ("z", "<f8"), ("s", "u1"), ("i", "<i4")], count=n, offset=h)
    return np.c_[a["x"], a["y"], a["z"]], a["s"], a["i"]


def read_mesh(obj: Path):
    V, F, S, cur = [], [], [], 1
    for line in open(obj):
        if line.startswith("v "):
            V.append(line.split()[1:4])
        elif line.startswith("o "):
            cur = PART.get(line.split()[1], 1)
        elif line.startswith("f "):
            F.append([int(t) - 1 for t in line.split()[1:4]])
            S.append(cur)
    return np.array(V, float), np.array(F), np.array(S)


def to_camera(P, c2w):
    q = (P - c2w[:3, 3]) @ c2w[:3, :3]
    return np.c_[q[:, 0] / -q[:, 2], q[:, 1] / -q[:, 2]], -q[:, 2]


def draw_mesh(ax, V, F, S, c2w):
    xy, depth = to_camera(V, c2w)
    T = V[F]
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    view = c2w[:3, 3] - T.mean(1)
    view /= np.linalg.norm(view, axis=1, keepdims=True)
    light = np.array([.4, .8, .45]) / np.linalg.norm([.4, .8, .45])
    shade = .35 + .65 * np.abs(n @ light) * (.6 + .4 * np.abs(np.sum(n * view, 1)))
    col = SEM[S] * shade[:, None]
    order = np.argsort(-depth[F].mean(1))                 # painter's algorithm: far triangles first
    ax.add_collection(PolyCollection(xy[F][order], facecolors=col[order], edgecolors="none", antialiased=False))
    ax.autoscale_view()


src, out = Path(sys.argv[1]), Path(sys.argv[2])
plys = sorted(src.glob("PFT_*.ply"))
fig, axes = plt.subplots(4, len(plys), figsize=(3.2 * len(plys), 16.4), squeeze=False)
tab = plt.get_cmap("tab20")
for c, ply in enumerate(plys):
    P, s, i = read_ply(ply)
    m = json.loads(ply.with_name(ply.stem + "_meta.json").read_text())
    c2w = np.array(json.loads(ply.with_name(ply.stem + "_camera_pose.json").read_text())["cameraToWorld"]).reshape(4, 4)
    render = src / "render" / f"{ply.stem}.png"           # scripts/g124_render_blender.py: same camera, +-HALF deg
    if render.exists():
        img = plt.imread(render)
        white = np.ones_like(img[..., :3])
        img = img[..., :3] * img[..., 3:] + white * (1 - img[..., 3:])
        t = np.tan(np.radians(HALF))
        axes[0][c].imshow(img, extent=[-t, t, -t, t], interpolation="lanczos")
    else:
        V, F, S = read_mesh(ply.with_name(ply.stem + "_mesh.obj"))
        draw_mesh(axes[0][c], V, F, S, c2w)
    # skeleton: the stem polyline, then one per leaf in descriptor-id order (colours as the instance row)
    verts, lines = [], []
    for line in open(ply.with_name(ply.stem + "_skeleton.obj")):
        if line.startswith("v "):
            verts.append([float(a) for a in line.split()[1:4]])
        elif line.startswith("l "):
            lines.append([int(a) - 1 for a in line.split()[1:]])
    sk, _ = to_camera(np.array(verts), c2w)
    for k, ln in enumerate(lines):
        if k > m["n_leaves"]:                                          # tassel segments, after stem + leaf lines
            axes[1][c].plot(sk[ln, 0], sk[ln, 1], color=tab((m["n_leaves"] + 1) % 20), lw=.8)
            continue
        axes[1][c].plot(sk[ln, 0], sk[ln, 1], color=SEM[0] if k == 0 else tab(k % 20), lw=1.6 if k == 0 else 1.2)
        axes[1][c].plot(*sk[ln[0]], "o", ms=2.2, color="k")          # where each line starts
    xy, _ = to_camera(P, c2w)
    for r, col in ((2, SEM[s]), (3, tab(i % 20))):
        axes[r][c].scatter(xy[:, 0], xy[:, 1], s=.6, c=col, linewidths=0)
    lim_x, lim_y = axes[2][c].get_xlim(), axes[2][c].get_ylim()
    for r in range(4):
        axes[r][c].set_xlim(lim_x)
        axes[r][c].set_ylim(lim_y)
        axes[r][c].set_aspect("equal")
        axes[r][c].axis("off")
    stage = (f"tassel +{m['day'] - m['tassel_day']:.0f} d" if m["tassel"] else
             f"{m['tassel_day'] - m['day']:.0f} d before tassel")
    axes[0][c].set_title(f"{m['genotype']}  day {m['day']:.0f}\n{stage}, {m['n_leaves']} leaves", fontsize=9)
for r, label in enumerate(("full mesh (textured)", "skeleton\nstem, leaf midribs, tassel", "cloud: semantic\nstem / leaf / tassel",
                           "cloud: instance")):
    axes[r][0].text(-.05, .5, label, transform=axes[r][0].transAxes, rotation=90, ha="right", va="center", fontsize=9)
plt.tight_layout()
plt.savefig(out, dpi=110)
print("->", out)
