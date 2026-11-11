"""Make a synthetic maize dataset: labelled single-view point clouds, meshes and skeletons of generated plants.

    python make_dataset.py sample INDEX DIR                 # one plant into DIR, to check the setup
    python make_dataset.py work --out DIR [--plants N] [--workers W]
    python make_dataset.py status --out DIR [--plants N]
    python make_dataset.py render DIR [--blender PATH]      # render sample plants from their cameras (Blender)
    python make_dataset.py preview DIR OUT.png              # sheet: mesh, cloud by class, cloud by instance

Plants are built in shards of 1,000 (DIR/shard_XXX.tar.gz); --plants is rounded up to whole shards (default 128,000).
Workers claim shards, so any number can run at once (--workers, or several shells) and be stopped and restarted.
Set MAIZE_EXE to Maize.exe (ProceduralModelMaize, branch newgen), which draws the tassels.
"""
import argparse
import os
import runpy
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "scripts" / "g124_tassel_dataset.py"


def run_builder(args: list[str]) -> None:
    sys.argv = [str(BUILD)] + args
    sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
    os.chdir(ROOT)
    runpy.run_path(str(BUILD), run_name="__main__")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("index", type=int)
    s.add_argument("dir", type=Path)
    for name in ("work", "status"):
        w = sub.add_parser(name)
        w.add_argument("--out", type=Path, required=True, help="folder for the shards")
        w.add_argument("--plants", type=int, default=128_000)
        if name == "work":
            w.add_argument("--workers", type=int, default=1)
    r = sub.add_parser("render")
    r.add_argument("dir", type=Path)
    r.add_argument("--blender", default="C:/Program Files/Blender Foundation/Blender 5.0/blender.exe")
    p = sub.add_parser("preview")
    p.add_argument("dir", type=Path)
    p.add_argument("png", type=Path)
    a = ap.parse_args()

    if a.cmd == "sample":
        run_builder(["sample", str(a.index), str(a.dir.resolve())])
    elif a.cmd in ("work", "status"):
        os.environ["DATASET_OUT"] = str(a.out.resolve())
        os.environ["DATASET_PLANTS"] = str(a.plants)
        if a.cmd == "work" and a.workers > 1:
            procs = [subprocess.Popen([sys.executable, __file__, "work", "--out", str(a.out), "--plants", str(a.plants)],
                                      stdin=subprocess.DEVNULL) for _ in range(a.workers)]
            sys.exit(max(q.wait() for q in procs))
        run_builder([a.cmd])
    elif a.cmd == "render":
        sys.exit(subprocess.call([a.blender, "-b", "--factory-startup", "-P", str(ROOT / "scripts" / "g124_render_blender.py"),
                                  "--", str(a.dir.resolve())], stdin=subprocess.DEVNULL))
    elif a.cmd == "preview":
        sys.exit(subprocess.call([sys.executable, str(ROOT / "scripts" / "g124_preview.py"), str(a.dir.resolve()),
                                  str(a.png.resolve())], cwd=str(ROOT), stdin=subprocess.DEVNULL))


if __name__ == "__main__":
    main()
