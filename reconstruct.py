"""Reconstruct real maize scans as PhenoFrame descriptors, and track a plant's leaves over its season.

    python reconstruct.py scan SCAN_DIR OUT_DIR [--seed N]        # one rig scan (SCAN_DIR/plant_mesh.obj)
    python reconstruct.py cloud CLOUD.ply OUT_DIR [--seed N]      # one raw point cloud (e.g. MaizeField3D)
    python reconstruct.py all --raw RAW_ROOT [--worker K --workers N] [--retry-failed]
    python reconstruct.py status --raw RAW_ROOT
    python reconstruct.py track PLANT [PLANT ...] --raw RAW_ROOT   # e.g. 85-480-B73-1

- scan / cloud: learned networks propose the stem frame, the leaf count, each leaf's attachment and its starting shape;
  the procedural model is then fitted to the scan as the rig sees it, and duplicate leaves are merged. Writes
  plant.xml, plant.obj, program.json and report.json. About 7 minutes and up to 6 GB of memory per scan.
- all: every scan under RAW_ROOT (one folder per scan, as the greenhouse rig writes them) into
  data/g4d_reconstructions/<scan>/. Run N workers (K = 0 .. N-1) side by side; finished scans are skipped, so a
  stopped worker can be restarted. Each scan's seed is its index in time order, so reruns are reproducible.
- track: links the leaves of a plant's reconstructed scans into tracks, repairs identities, fills gaps, smooths
  each trait over the leaf's life and re-anchors to the scans. Writes data/g21_consolidated/<scan>/ (the real plants
  the generator is calibrated on) and reports/g21_consolidated_<plant>.json.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def call(cmd: list, env: dict | None = None) -> int:
    return subprocess.call([str(c) for c in cmd], cwd=str(ROOT), stdin=subprocess.DEVNULL,
                           env={**os.environ, **(env or {})})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=("scan", "cloud", "all", "status", "track"))
    ap.add_argument("items", nargs="*")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--raw", type=Path, help="folder of greenhouse scans (default: env REAL_ROOT)")
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--retry-failed", action="store_true")
    a = ap.parse_args()
    env = {"REAL_ROOT": str(a.raw.resolve())} if a.raw else {}
    py = sys.executable
    if a.command in ("scan", "cloud"):
        if len(a.items) != 2:
            raise SystemExit(f"usage: reconstruct.py {a.command} INPUT OUT_DIR [--seed N]")
        src, out = (Path(x).resolve() for x in a.items)
        cmd = ([py, "-m", "phenoparse.reconstruct"] if a.command == "scan" else [py, ROOT / "scripts" / "reconstruct_cloud.py"])
        sys.exit(call(cmd + [src, out, "--seed", a.seed], env))
    if not (a.raw or os.environ.get("REAL_ROOT")):
        raise SystemExit("pass --raw RAW_ROOT (or set REAL_ROOT): the folder of greenhouse scans")
    if a.command == "status":
        sys.exit(call([py, "scripts/g4d_reconstruct_all.py", "--status"], env))
    if a.command == "all":
        sys.exit(call([py, "scripts/g4d_reconstruct_all.py", a.worker, a.workers,
                       *(["--retry-failed"] if a.retry_failed else [])], env))
    if not a.items:
        raise SystemExit("usage: reconstruct.py track PLANT [PLANT ...] --raw RAW_ROOT")
    codes = [call([py, "-m", "phenoparse.g21_consolidate", p], env) for p in a.items]
    sys.exit(max(codes))


if __name__ == "__main__":
    main()
