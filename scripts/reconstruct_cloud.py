"""Reconstruct a maize plant from a raw point cloud (.ply, z up, metres), e.g. a MaizeField3D plant.

This is the scan reconstruction (phenoparse/reconstruct.py) with a point cloud in place of the rig's carved mesh: the
same fitting configuration, then the same duplicate-leaf merge, scored on what the selection views see of the cloud.
It is how the MaizeField3D plants were reconstructed.

    python scripts/reconstruct_cloud.py CLOUD.ply OUT_DIR [--seed N]

Outputs in OUT_DIR: plant.xml (descriptor), plant.obj (mesh), program.json (the fitted program) and report.json (the
estimated frame and the merge's decisions). The descriptor and mesh are in the estimated plant frame (stem base at the
origin, stem upright); report.json's frame maps the raw cloud (with y and z swapped, y up) into it:
frame = (raw - origin) @ rotation.T.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("RECON_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT))
TEMPLATE = ROOT / "data" / "ProcMaize_v5" / "archive" / "ProcMaize_20000.xml"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cloud", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--seed", type=int, default=0, help="seeds sampling and fitting")
    a = ap.parse_args()
    cloud, out = a.cloud.resolve(), a.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    work = out / "_work"
    for sub in ("programs", "meshes", "tmp"):
        (work / sub).mkdir(parents=True, exist_ok=True)
    os.chdir(ROOT)                 # checkpoints, the shape basis and the template are found relative to the root
    from phenoparse.r91_external_eval import load_ply_points
    from phenoparse.reconstruct import WORKING_CONFIGURATION
    height = float(np.ptp(load_ply_points(cloud)[:, 2]))
    manifest = work / "manifest.json"
    manifest.write_text(json.dumps({"rows": [{
        "id": cloud.name, "source_index": a.seed, "path": str(cloud.parent), "point_cloud": str(cloud),
        "genotype": "unknown", "stage": 0 if height < .9 else 1 if height < 1.55 else 2}]}))
    cmd = [sys.executable, "-m", "phenoparse.r203_locked_exact_eval", "--manifest", str(manifest),
           "--allow-development-manifest", "--source-indices", str(a.seed), *WORKING_CONFIGURATION,
           "--input-frame", "scan", "--save-program-dir", str(work / "programs"),
           "--save-final-dir", str(work / "meshes"), "--tmp", str(work / "tmp"), "--out", str(work / "evaluation.json")]
    env = {**os.environ, "PHENO_MAX_LEAVES": os.environ.get("PHENO_MAX_LEAVES", "32")}
    code = subprocess.run(cmd, cwd=str(ROOT), env=env, stdin=subprocess.DEVNULL).returncode
    if code:
        raise SystemExit(f"fit failed (exit {code})")

    # the duplicate-leaf merge, scored in the fit's frame on the cloud's selection views; leaves on no detected
    # instance are candidates too
    from phenoparse.maize_api import get_maize
    from phenoparse.r106_crossview_eval import SELECT_ANGLES, visible_reference
    from phenoparse.r14_reconstruct import to_hull
    from phenoparse.r313_coverage import coverage
    from phenoparse.r314_scan_frame import to_frame
    from phenoparse.r321_birth_prune import render
    from phenoparse.r342_duplicate_merge import merge_duplicates
    from phenoparse.r360_instance_score import instance_pair_finder
    row = json.loads((work / "evaluation.json").read_text())["rows"][0]
    program = json.loads((work / "programs" / f"source_{a.seed}.json").read_text())
    frame = {k: np.asarray(row["input_frame"][k], float) for k in ("rotation", "origin")}
    seed = int(row["seed"])
    full = to_frame(load_ply_points(cloud)[:, [0, 2, 1]], frame)
    selection = visible_reference(full, SELECT_ANGLES, 120_000, seed + 2000)
    maize = get_maize()()
    template = ET.parse(TEMPLATE)
    tmp = work / "merge"
    tmp.mkdir(exist_ok=True)
    counter = iter(range(10 ** 6))

    def render_score(candidate: dict) -> dict:
        mesh = render(candidate, maize, template, tmp, f"r{next(counter)}")
        return coverage(selection, to_hull(mesh, SELECT_ANGLES, seed=seed, full=False), floor=False)

    baseline = render_score(program)
    if abs(baseline["chamfer_mm"] - program["selection"]["chamfer_mm"]) > .02:
        raise SystemExit("the baseline render does not reproduce the fit")
    merged, score, decisions = merge_duplicates(program, render_score, baseline,
                                                pair_finder=instance_pair_finder(selection, a.seed))
    render(merged, maize, template, tmp, "final")
    shutil.copy2(tmp / "final.obj", out / "plant.obj")
    shutil.copy2(tmp / "final.xml", out / "plant.xml")
    (out / "program.json").write_text(json.dumps(merged, indent=2))
    report = {"cloud": str(cloud), "seed": a.seed, "frame": row.get("input_frame"),
              "leaves_before_merge": len(program["leaves"]), "leaves": len(merged["leaves"]),
              "merge": {"selection_before": baseline, "selection_after": score, "decisions": decisions}}
    (out / "report.json").write_text(json.dumps(report, indent=2, default=float))
    shutil.rmtree(work, ignore_errors=True)
    print(f"wrote {out / 'plant.xml'}, {out / 'plant.obj'}: {report['leaves']} leaves", flush=True)


if __name__ == "__main__":
    main()
