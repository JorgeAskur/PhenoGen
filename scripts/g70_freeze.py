"""SHA-256 freeze record for the G70 generator (frozen 2026-10-24, before the rep-4 final run, scripts/g70_final.py).
The user kept G70 over G71 (breaks) on 2026-10-24 ("no, lets keep g70"); its look was approved on 10-23 ("i think they
look ok now"); development folds 1-3 realism 10/10/10 (reports/g56_dev_f{1,2,3}_g70_realism.md). Earlier records:
scripts/generator_freeze.py, v2_freeze.py, v3_freeze.py, run_freeze.py, run_v3_freeze.py, run_v4_freeze.py.

usage (from the repository root):
    python scripts/g70_freeze.py write [OUT]    # default reports/g70_freeze.sha256
    python scripts/g70_freeze.py verify [FILE]  # exit 1 if any file changed or is missing

Covers every module and script the G70 chain imports or runs (the import closure of the development harness, the
final-run wrapper, the G70 generator, its photo-leaf tracing and shape table, and the GIF scripts), the engine builds
it meshes and renders with (procmaize_arc, procmaize_break, procmaize_render_arc), and the shared inputs (plant-variation
spreads, tassel cut). The models the final run fits go to data/g70_final/ and are not covered; the code that fits
them may not change.
"""
import sys
from pathlib import Path

import generator_freeze as gf

DEFAULT = Path("reports/g70_freeze.sha256")
MODULES = ("g19_synthetic_scan", "g21_consolidate", "g23_growth_fit", "g24_generator", "g25_posture_model",
           "g26_development", "g27_evaluate", "g28_benchmark", "g30_tail_metrics", "g31_plant_variation",
           "g38_generator_v3", "g46_genotype_calibration", "g48_flowering_stop", "g50_distichous", "g51_height_shape",
           "g52_growth_curve", "g53_stage_posture", "g57_gradual_loss", "g58_count_calibration", "g59_leaf_breaks",
           "g60_genotype_stage", "g61_genotype_breaks", "g62_leaf_spread", "g63_break_timing", "g64_photo_shape",
           "g65_late_look", "g66_leaf_life", "g67_genotype_hang", "g68_hang_reach", "g69_hang_arc", "g70_leaf_shape",
           "g70_true_leaf", "g71_true_leaf_breaks", "maize_api", "r74_real_comparison", "realdata", "reconstruct")
SCRIPTS = ("facility_growth_gif", "g31_interim", "g47_field", "g47_remesh", "g4d_interim_benchmark", "g4d_pipeline",
           "g4d_reconstruct_all", "g56_dev_folds", "g62_best_view", "g62_photo_gif", "g64_silhouettes", "g68_photo_tips",
           "g69_photo_shape", "g69_remesh", "g70_photo_gif", "g70_photo_leaf", "g70_shape_table", "generated_growth_gif",
           "growth_realism", "g70_final", "growth_gif_blender_photo")
OTHER = ("procmaize_arc/build/maize_c_api.dll", "procmaize_break/build/maize_c_api.dll",
         "procmaize_render_arc/build/maize_c_api.dll", "data/g31_interim_variation.json", "data/g4d_tassel.json",
         "scripts/g62_all_gifs.sh", "scripts/g70_gifs_still.sh")


def files() -> list[Path]:
    out = [Path(f"phenoparse/{m}.py") for m in MODULES] + [Path(f"scripts/{s}.py") for s in SCRIPTS] + [Path(p) for p in OTHER]
    missing = [p for p in out if not p.is_file()]
    if missing:
        sys.exit(f"missing: {missing}")
    return out


if __name__ == "__main__":
    gf.files = files
    gf.DEFAULT = DEFAULT
    if len(sys.argv) == 2:
        sys.argv.append(str(DEFAULT))
    gf.main()
