# Maize 4D generator

This generator grows synthetic maize plants day by day from a real seedling scan. Each day it writes the plant as a PhenoFrame descriptor and a mesh. It combines the EvoEngine L-system growth model with models fitted to reconstructed greenhouse plants: 20 genotypes, replicates 1–3 for training and replicate 4 held out.

It is the generator of the paper *From Real Plants to Synthetic 4D Maize: Reconstructing and Growing Plants by Genotype*. The code is frozen as of 2026-10-24 (G70). The paper uses **v3.4**, which is the same code with four refitted inputs in `data/generator_v34/`.

`python scripts/check_frozen.py` lists the files changed since the freeze. Three files are changed on purpose, and none of the changes affects outputs (plants regrow byte for byte):
- `g23_growth_fit.py` and `r74_real_comparison.py` read their paths from environment variables;
- `g4d_pipeline.py` falls back to a plant list when the raw scans are absent.

## What you need besides this repository

To grow plants, you need only the first four rows. Each seedling's first scan is already in `data/g21_consolidated/`, and the plant list and split come from `reports/`.

| What | Used by | Where to set it |
|---|---|---|
| Python 3.13 and `pip install -r requirements.txt` | everything | |
| **PhenoFrame** (`pymaize`), `pip install -e` from <https://github.com/JorgeAskur/PhenoFrame> | everything | `SEARCH_PATHS` in `phenoparse/maize_api.py` if not installed |
| **EvoEngine-maize**, branch `codex/maize-reconstruction-growth`: `Scripts/maize/native_profile_binding.py`, the genotype profiles `Resources/MaizeProject/growth_share/profiles/<genotype>.profile.json` and `.../growth_share/fitting_parameter_bounds.csv` | every generated plant | env `EVOENGINE` (the checkout's root) |
| **L-system growth build** (handoff `maize-lsystem-growth-2026-10-15`): `maize_calibration.exe`, which runs on every generated plant, and the axiom template `Resources/MaizeProject/growth_share/axioms/85-493-B104-1.maizelsdescriptor` | every generated plant | env `MAIZE_CALIBRATION_EXE` (the exe), `LSYSTEM_HANDOFF` (the handoff root) |
| The full **consolidated real plants**, copied into `data/g21_consolidated/` (7.3 GB; ignored by git) | calibration only | |
| **Raw greenhouse folder** (20 genotypes, voxels and skeletons) | calibration only | env `REAL_ROOT` |
| **Maize.exe** from <https://github.com/JorgeAskur/ProceduralModelMaize>, branch `newgen` | dataset tassels only | env `MAIZE_EXE` |
| **Blender 5**, and ffmpeg for MP4s | GIFs and dataset renders only | `--blender`, or `blender=` in the shell scripts |
| **Facility photos** | only to remeasure the photo targets or to composite over real photos | `RAW` in `scripts/g62_best_view.py`, `scripts/facility_growth_gif.py` |

The EvoEngine and L-system files are not included because EvoEngine's license does not allow copying them into another repository. Get them from the EvoEngine maintainers.

Run every command from the repository root.

## Grow a plant (v3.4)

```sh
python -m phenoparse.g70_true_leaf 85-480-B73-1 --genotype B73 \
  --params "data/g70_final/f4/growth/B73_85-480-B73-1+85-504-B73-2+85-523-B73-3.json" \
  --model data/generator_v34/model.json --posture data/generator_v34/posture.json \
  --hang data/generator_v34/hang.json --variation data/generator_v34/variation.json \
  --breaks data/g70_final/f4/g63.json --spread data/g70_final/f4/g62.json --shape data/g70_final/f4/g64.json \
  --life data/g70_final/f4/g66.json --photo data/g70_final/f4/g70.json --development data/g70_final/f4/g26.json \
  --seed 3001 --out out/B73_new
```

- **Arguments.** The first argument is the seedling, a real training plant. The plant grows over that seedling's scan days, and `--seed` fixes every random draw.
- **Output.** One `day_XXX.X/` folder per day, holding:
  - `plant.xml`: the descriptor;
  - `plant_seen.xml`: what a scan would show;
  - `plant.obj`: the mesh;
  - `tracks.json`: leaf identities across days.
- **Frozen G70 inputs.** Use `data/g70_final/f4/{model,g25,g69}.json` and `data/g31_interim_variation.json` in place of the four v3.4 files.
- **Many plants.** `python scripts/g70_final_baselines.py new 4` grows 20 new plants per genotype on 4 workers.
  - Plant k starts from training seedling k mod 3, with seed 3001 + k.
  - For distribution tests, give each genotype its own seeds: the paper uses 20000 + 100·(genotype index) + k.

## Virtual scans

`scripts/scan_plant.py` scans a generated plant on every day, or on chosen days (`--days`):

```sh
python scripts/scan_plant.py out/B73_new out/B73_new_scans [--mode rig|carve|both] [--days 10 20 30]
```

- **`rig`** writes `plant_mesh.obj`, the rig's carved hull. The plant is carved at the 10 side angles on the rig's 512³ grid, as a real scan is delivered.
- **`carve`** writes `carved.ply`, a carved point cloud on a 1.96 mm grid, as used for the paper's scan realism.

## Synthetic dataset: 128k plants with tassels

`scripts/g124_tassel_dataset.py` builds PhenoFrameTassel128k: 128,000 v3.4 plants. It is not used in the paper.

- **Plant `i`:** genotype `i mod 20`, seed 10,000,000 + `i`, grown on one random day, skewed toward older plants.
- **Tassel:** added past the genotype's tassel day, so about half of the plants have one.
- **Files per plant:**
  - `.ply`: 8,192 single-view points with `semantic` labels (0 stem, 1 leaf, 2 tassel) and `instance` labels;
  - `.xml`: the descriptor;
  - `_camera_pose.json`;
  - `_skeleton.obj` and `_skeleton.xml`;
  - `_mesh.obj`: the textured mesh;
  - `_meta.json`.
- **Storage:** shards of 1,000 plants (`shard_XXX.tar.gz`, about 1.85 GB each; about 235 GB in total).

```sh
python scripts/g124_tassel_dataset.py sample 7 out/g124_check     # one plant, to check the setup (~15 s)
G124_TEST=1 python scripts/g124_tassel_dataset.py work             # 2 tiny shards, to test the shard machinery
python scripts/g124_tassel_dataset.py work                         # full set: one per worker, any number of workers
python scripts/g124_tassel_dataset.py status
```

- **Output folder:** set `G124_OUT_ROOT`; shards go to `$G124_OUT_ROOT/PhenoFrameTassel128k/`.
- **Workers:** they claim shards, can be stopped and restarted at any time, and retry failed plants. Each plant takes 13–30 s, and a worker needs about 1 GB.
- **Checking:** `scripts/g124_preview.py` and `scripts/g124_render_blender.py` show sample plants.

## GIFs

```sh
python scripts/plant_gif.py out/B73_new --label "New B73 plant" --out out/gifs/B73_new
```

- **What it makes:** a Blender render of every day, saved as `.gif`, `.mp4` and `_last.png`. Use `--samples 32 --width 400` for a quick look.
- **Over the real photos:** `scripts/g70_final_gifs.sh` and `scripts/g70_final_newgifs.sh` composite generated plants into the facility photos, next to the real plant. They need the photos and write to `reports/deck_media/`.

## Calibrate

`python scripts/g70_final.py all` refits every model on the training plants and writes `data/g70_final/f4/`. Back that folder up first. `python scripts/g56_dev_folds.py STAGE FOLD --method g70` runs the development folds 1–3.

The stages, in order, are `fits`, `models`, `prep`, `calibrate`, `count`, `genostage`, `breaks`, `spread`, `breakcal`, `photoshape`, `life`, `reach`, `arc`, `photoleaf`, `generate` and `realism`. `scripts/g92_final_calibration.py` is the v3.4 round. Rules:
- Keep replicate 4 held out.
- No tassels in calibration.
- Native descriptor parameters only.

## Between two genotypes

`python scripts/g71_genotype_interp.py run B73 CML247` grows plants at the mixes t = 0, 0.25, 0.5, 0.75 and 1. Numbers are blended linearly, and curves and samples through their quantiles. `check` confirms that t = 0 and t = 1 reproduce the plain genotypes byte for byte.

## Engine DLLs

`procmaize_*/build/maize_c_api.dll` are prebuilt for Windows x64. On another platform, rebuild them from the source in each folder; `build.bat` shows the flags.
