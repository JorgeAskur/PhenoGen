"""Reconstruct a maize plant from a scan, with no annotation (R314, R315).

usage (from the repository root):
    python -m phenoparse.reconstruct SCAN_DIR OUT_DIR [--seed N] [--bend-prior 0.1]

R318 research options: ``--birth-count-weight 0.5``,
``--emergence-angle-mode local3d_confident``, and
``--birth-distinct-whorl``. These do not change the default configuration.

``SCAN_DIR`` needs only ``plant_mesh.obj``: the carved scan as the rig writes
it (z up). No skeleton or other annotation is read. The R315 configuration
(stem line, leaf emergences with angle targets, coverage decisions, droop
capacity, leaf insertion and gated leaf birth) runs in a frame estimated from
the scan's selection views (``--input-frame scan``). On the locked set R315
passed against R313 in this mode (uncovered surface 10.9% -> 6.6%, leaf angle
error 22.1 -> 17.1 deg). ``--bend-prior 0.1`` adds R316's penalty against
S-shaped leaves: without annotations it removed every S-shaped leaf on the
locked set but left 1.3 points more of the surface uncovered (6.6% -> 7.9%),
so it is not the default here, although the annotation-frame working
configuration uses it. After the fit, R342's duplicate merge drops a leaf
lying within 5 cm of another when an exact render shows the scan stays as well
covered. It passed its one validation on 60 untouched MaizeField3D plants
(R343: precision 72.0% -> 76.0%, no matched leaf lost). ``--no-merge``
reproduces the earlier output. Since R346 every fitted leaf is rendered with
its fitted shape (``--render-all-fitted``); before, a leaf in a slot the
learned model called absent was drawn with ProcMaize's default shape. It
passed its one validation on 60 further MaizeField3D plants (recall 93.9% ->
95.2%, precision 75.7% -> 75.9%).

Since R353 (2026-10-01, the user's decision) every leaf is ProcMaize's own leaf:
its midrib comes from ``leafLength``, ``leafAngle`` and ``droopiness`` with no
spline overrides (``--leaf-model native``). PhenoParse's ProcMaize build
(``procmaize/``) adds two leaf attributes, ``droopExponent`` and ``sideBend``.
At their defaults (2 and 0) it renders exactly as upstream ProcMaize. The fit
moves droopiness, droop exponent and sideways bend, each softly inside three
SD of traced real leaves, instead of the R302 shape modes. Native leaves
cannot form an S, so ``--bend-prior`` has no effect.

Since R359 (2026-10-05, the user's decision) the leaves are placed on the leaf
instances R358 v4's seed-and-query detector finds, one emergence per detected
leaf, with the detected attachment heights kept (R357). Each leaf's start shape
is read from its own points (R355), and the whole-plant yaw is refined only
when the emergences support it (R356). On the 36 reviewed scans, over three fit
seeds: 326 ± 11 of 367 leaves matched against 317 ± 9 for the spline-point
model, precision 78.3% against 75.6%. (The tip figures quoted here earlier came
from an extractor that swapped base and tip; see R363's correction.)

Since R360/R361 (2026-10-06, the user's decision; arm n6f with vmerge):
- each leaf matched to a detected instance fits that instance's points;
- every fit decision adds a correspondence score between the rendered leaves
  and the detected instances (the evaluation's rule, with detected leaves for
  reviewed ones);
- the coverage score compares in the fit's frame;
- the merge also tries removing leaves that lie on no detected instance.
On the 36 reviewed scans over three seeds: 323.0 +- 2.6 of 367 leaves matched,
371.7 drawn, precision 86.9%, F1 0.875 (n5: 0.832; spline points: 0.807).
n6f failed its MaizeField3D validation (R364: recall -4.5 points); the instance
score drops leaves the fit cannot place precisely, mostly upper ones (R365).

Since 2026-10-08 (the user's decision; arm n7g with vmerge) the default is n6f
without the instance score. It passed its MaizeField3D validation on 60
untouched plants (R366): recall 94.9% as A4's, precision 81.0% against 77.3%,
F1 0.874 against 0.852. On the reviewed scans over three seeds: 331.7 +- 7.5
of 367 matched, precision 85.2%, F1 0.877. ``N6F_OPTIONS`` restores n6f.
The outputs in ``OUT_DIR`` are:

* ``plant.xml``: the ProcMaize descriptor: native leaf parameters and stem
  control points;
* ``plant.obj``: the mesh ProcMaize generates from it;
* ``program.json``: the fitted program (leaves, spacing, shape, stem line);
* ``report.json``: the estimated frame, leaf count and held-out-view scores
  (coverage and Chamfer on the scan's own held-out views), plus the merge's
  decisions and any scan-yaw correction applied to the exported program. The
  held-out scores search yaw and were measured on the fit before the merge and
  the export-only yaw correction.

The descriptor and mesh are in the estimated plant frame: stem base at the
origin, stem upright. ``report.json`` gives the rotation and origin that map
the raw scan (y up) into that frame: ``frame = (raw - origin) @ rotation.T``.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ.setdefault("PHENO_MAX_LEAVES", "32")

import numpy as np

# The R315 working configuration plus R346's A4, with R353's native leaves in
# place of the R302 shape basis and R313 droop capacity
# (see reports/current_architecture.md).
WORKING_CONFIGURATION = [
    "--render-all-fitted", "--leaf-model", "native",
    "--spacing-frame", "rendered", "--refine-passes", "3",
    "--fit-frame", "given", "--stem-line", "--emergence-anchor",
    "--select-metric", "coverage", "--emergence-insert",
    "--stem-extend-below",
    "--emergence-angle", "0.05", "--leaf-birth", "3", "--birth-sources", "both",
    # R359 (n5, 2026-10-05, the user's decision): R355's local reader, R356's
    # yaw guard, R358 v4's detected leaves as the emergences, R357's kept heights
    "--local-native", "checkpoints/r355_local_native.pt", "--yaw-guard",
    "--instance-emergence", "replace", "--instance-model", "r358",
    "--keep-anchored-heights",
    # R360/R361: each leaf fits its detected instance, and the coverage score
    # compares in the fit's frame. Since 2026-10-08 (the user's decision) this
    # is n7g: R360's instance score is left out (R364-R366).
    "--instance-groups", "--select-metric", "coverage-frame",
]
# n6f, the default from 2026-10-06 to 10-08: n7g plus R360's instance score
N6F_OPTIONS = ["--instance-score", "1"]


def stage_from_scan(scan_dir: Path) -> int:
    """Growth stage from the scan's height, with the R146 thresholds."""
    from .realdata import load_mesh
    height = float(np.ptp(load_mesh(scan_dir / "plant_mesh.obj").vertices[:, 2]))
    return 0 if height < .9 else 1 if height < 1.55 else 2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("scan_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--seed", type=int, default=0,
                        help="source index used to seed sampling and fitting")
    parser.add_argument("--bend-prior", type=float, default=0.,
                        help="R316 penalty against S-shaped leaves (0.1 removes them, "
                             "at some cost in coverage without annotations)")
    parser.add_argument("--birth-count-weight", type=float, default=0.,
                        help="optional count-posterior penalty for added leaves")
    parser.add_argument("--birth-distinct-whorl", action="store_true",
                        help="require a top-whorl birth to have distinct scan support")
    parser.add_argument("--emergence-angle-mode",
                        choices=("mean", "near_if_wide_drops", "local3d_confident"),
                        default="mean",
                        help="optional blade-base angle estimator")
    parser.add_argument("--no-merge", action="store_true",
                        help="skip R342's duplicate-leaf merge (the output before R343)")
    args = parser.parse_args()
    scan_dir, out = args.scan_dir.resolve(), args.out_dir.resolve()
    if not (scan_dir / "plant_mesh.obj").exists():
        raise SystemExit(f"{scan_dir / 'plant_mesh.obj'} not found")
    out.mkdir(parents=True, exist_ok=True)
    work = out / "_work"
    work.mkdir(exist_ok=True)
    manifest = work / "manifest.json"
    manifest.write_text(json.dumps({"rows": [{
        "source_index": args.seed, "path": str(scan_dir), "genotype": "unknown",
        "stage": stage_from_scan(scan_dir)}]}))

    from . import r203_locked_exact_eval as evaluator
    # checkpoints, the shape basis and the template are found relative to the repo
    os.chdir(Path(__file__).resolve().parents[1])
    argv = sys.argv
    sys.argv = ["reconstruct", "--manifest", str(manifest), "--allow-development-manifest",
                *WORKING_CONFIGURATION, "--input-frame", "scan",
                *(["--bend-prior", str(args.bend_prior)] if args.bend_prior > 0 else []),
                *(["--birth-count-weight", str(args.birth_count_weight)]
                  if args.birth_count_weight > 0 else []),
                *(["--birth-distinct-whorl"] if args.birth_distinct_whorl else []),
                *(["--emergence-angle-mode", args.emergence_angle_mode]
                  if args.emergence_angle_mode != "mean" else []),
                "--save-program-dir", str(work / "programs"),
                "--tmp", str(work / "tmp"), "--out", str(work / "evaluation.json")]
    try:
        evaluator.main()
    finally:
        sys.argv = argv

    program = json.loads((work / "programs" / f"source_{args.seed}.json").read_text())
    row = json.loads((work / "evaluation.json").read_text())["rows"][0]
    from .maize_api import get_maize
    from .r155_spline_override_eval import build_override
    from .r309_stem_line import StemLine
    maize = get_maize()()
    template = ET.parse(Path(__file__).resolve().parents[1]
                        / "data/ProcMaize_v5/archive/ProcMaize_20000.xml")
    merge = {"applied": False, "removed": 0, "reason": "--no-merge"}
    if not args.no_merge:
        # R342/R343: after the final fitting stage, before the export yaw.
        # R360 (vmerge): leaves on no detected instance are candidates too;
        # R361: scored in the fit's frame, as the fit was.
        from .r342_duplicate_merge import merge_saved_fit, scan_scorer
        from .r360_instance_score import instance_pair_finder
        scorer = scan_scorer(row, maize, template, work / "merge", floor=False)
        program, merge = merge_saved_fit(
            program, scorer, pair_finder=instance_pair_finder(scorer.selection, args.seed))
    from .scan_yaw_alignment import selection_yaw_decision
    program, yaw_alignment = selection_yaw_decision(
        program, row.get("emergences") or [])
    build_override(maize, template, out / "plant.xml", out / "plant.obj",
                   program["leaves"], np.asarray(program["spacing"]),
                   np.asarray(program["curves"]), program["height"],
                   program["stem_radius"], np.asarray(program["present"]), iters=1,
                   stem_line=(StemLine.from_dict(program["stem_line"])
                              if program.get("stem_line") else None),
                   curve_cap=program.get("curve_cap"))
    (out / "program.json").write_text(json.dumps(program, indent=2))
    report = {"scan": str(scan_dir), "annotation_used": False,
              "bend_prior": args.bend_prior,
              "birth_count_weight": args.birth_count_weight,
              "birth_distinct_whorl": args.birth_distinct_whorl,
              "emergence_angle_mode": args.emergence_angle_mode,
              "leaves": len(program["leaves"]),
              "leaves_before_merge": row["selected_count"],
              "stage_from_height": row["stage"],
              "frame": row.get("input_frame"),
              "duplicate_merge": merge,
              "selection_yaw_alignment": yaw_alignment,
              "heldout_scores_search_yaw": True,
              "heldout_coverage": row["heldout_coverage"]["whorl"],
              "heldout_stem_anchored_chamfer_mm": row["heldout_anchored"]["whorl"]["chamfer_mm"],
              "heldout_chamfer_mm": row["heldout"]["whorl"]["chamfer_mm"],
              "s_rate": row["shape"]["s_fraction_final"]}
    (out / "report.json").write_text(json.dumps(report, indent=2))
    shutil.rmtree(work, ignore_errors=True)
    print(f"wrote {out / 'plant.xml'}, {out / 'plant.obj'}: {report['leaves']} leaves, "
          f"{100 * report['heldout_coverage']['miss_5cm']:.1f}% of held-out scan surface uncovered")


if __name__ == "__main__":
    main()
