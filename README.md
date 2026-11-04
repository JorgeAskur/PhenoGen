# Maize 4D generator

This repository holds the generator that grows synthetic maize plants day by day, starting from a real seedling scan. Each plant is described in the PhenoFrame descriptor on every scan day. The generator is the hybrid of the collaborator's L-system growth model (EvoEngine) and models fitted to reconstructed greenhouse plants.

The code here is the generator as it was **frozen on 2026-10-24 (G70)**. Its models were fitted on replicates 1–3 of 20 genotypes, with replicate 4 held out.

**Exact reproduction.** Run from this repository, the generator reproduces the frozen run's outputs byte for byte. For example, new plant B73_00 (seedling 85-480-B73-1, seed 3001) matches on every file of all 40 days. `python scripts/check_frozen.py` shows which files have changed since the freeze.

## Layout

| Path | What it is |
|---|---|
| `phenoparse/` | Generator and calibration modules, named by stage. The entry point is `g70_true_leaf.py`. |
| `scripts/g56_dev_folds.py` | Calibration harness: every stage of the chain, on development folds 1–3. |
| `scripts/g70_final.py` | The same chain on the final split (reps 1–3 train, rep 4 held out). Writes `data/g70_final/f4/`. |
| `scripts/g70_final_baselines.py` | New plants per genotype, plus the two baselines (neural sequence model, per-genotype median). |
| `scripts/g71_genotype_interp.py` | Grows a plant between two genotypes. |
| `scripts/plant_gif.py`, `scripts/growth_gif_blender.py` | Growth GIFs of any generated plant, rendered in Blender (no photos needed). |
| `procmaize_arc/`, `procmaize_break/`, `procmaize_render_arc/` | PhenoFrame engine builds, as C++ source plus a prebuilt Windows x64 `maize_c_api.dll`. Rebuild with `build.bat`. |
| `data/g70_final/f4/` | The final run's fitted models. `growth/` holds one growth fit per genotype. |
| `data/g31_interim_variation.json` | Plant-to-plant variation spreads, shared by all folds. |
| `data/generator_v34/` | The final generator v3.4's four fitted inputs (see [Final generator v3.4](#final-generator-v34)). |
| `data/g55_breaks/`, `data/g64_engine_table.json` | Inputs to the break and leaf-shape stages. |
| `reports/g6*_photo_*.json`, `reports/g70_shapes.json`, `reports/g64_skeleton.json` | Calibration targets measured from the facility photos, so the photos are not needed. |
| `reports/g21_consolidated_*.json` | Which plants are consolidated; the split reads this. |
| `reports/g70_final_realism.{json,md}` | The final run's realism results. |
| `reports/g70_freeze.sha256` | The freeze record. |

## Setup

1. Install Python 3.13 and run `pip install -r requirements.txt`.
2. Install **PhenoFrame**, the descriptor and its Python API (`pymaize`), from <https://github.com/JorgeAskur/PhenoFrame> with `pip install -e`. If it isn't installed, `phenoparse/maize_api.py` looks in `SEARCH_PATHS`.
3. Make your own builds reachable. Set these constants, all in `phenoparse/g23_growth_fit.py` and `phenoparse/g22_growth_axiom.py`:
   - `EVOENGINE`: your EvoEngine-maize checkout, for `Scripts/maize/native_profile_binding.py` and `Resources/MaizeProject/growth_share/profiles/<genotype>.profile.json`;
   - `EXE`: `maize_calibration.exe`, used only by the growth-fit stage;
   - `HANDOFF`: the L-system growth handoff folder.
4. Add the data that is not in git:
   - `data/g21_consolidated/` (7.3 GB): the consolidated real plants, with one PhenoFrame descriptor per scan day. The generator reads a seedling's first scan and its scan days from here, and the calibration stages read the training plants.
   - The raw greenhouse folder (20 genotypes, voxels and skeletons): set `REAL_ROOT` in `phenoparse/r74_real_comparison.py`. The plant list and split are read from it.
   - The facility photos (`RAW` in `scripts/g62_best_view.py` and `scripts/facility_growth_gif.py`): needed only to remeasure the photo targets or render over the real photos.

Paths inside the repository are relative to its root, so run every command from there.

## Grow a plant

```sh
python -m phenoparse.g70_true_leaf 85-480-B73-1 --genotype B73 \
  --params "data/g70_final/f4/growth/B73_85-480-B73-1+85-504-B73-2+85-523-B73-3.json" \
  --model data/g70_final/f4/model.json --breaks data/g70_final/f4/g63.json --spread data/g70_final/f4/g62.json \
  --shape data/g70_final/f4/g64.json --life data/g70_final/f4/g66.json --hang data/g70_final/f4/g69.json \
  --photo data/g70_final/f4/g70.json --posture data/g70_final/f4/g25.json --development data/g70_final/f4/g26.json \
  --variation data/g31_interim_variation.json --seed 3001 --out out/B73_new
```

**Arguments.** The first argument is the seedling, a consolidated real plant. The plant grows over that seedling's scan days, and `--seed` sets everything random.

**Output.** One folder per day, each holding:
- `plant.xml`: the PhenoFrame descriptor;
- `plant_seen.xml`: what a scan would show, with whorl leaves, held dying leaves and hanging tips removed;
- `plant.obj`: the mesh;
- `tracks.json`: leaf identities across days.

**Many plants.** `python scripts/g70_final_baselines.py new 4` grows 20 new plants per genotype on 4 workers. New plant k starts from training seedling k mod 3, with seed 3001 + k.

**Rendering.** See [Make the GIFs](#make-the-gifs).

## Final generator v3.4

v3.4 is the generator used in the paper. Its code is the frozen code above, unchanged; only four fitted inputs differ, all fitted on the 60 training plants (reps 1–3) and stored in `data/generator_v34/` (checksums in `inputs.sha256`):

| File | What changed from the frozen run |
|---|---|
| `variation.json` | Plant-to-plant spreads re-estimated on the 60 training plants (the frozen ones came from 6 interim plants and set the leaf-length draw to zero) |
| `model.json` | Height spread 0.111 → 0.134, fitted to the training plants' per-day height spread minus measurement noise |
| `posture.json`, `hang.json` | Leaf width refit per genotype (gap to the training plants 0.60 → 0.40 SD), with the leaf shape's width scale compensating so the look is unchanged |

To grow with v3.4, swap these four arguments into the command above:

```sh
  --variation data/generator_v34/variation.json --model data/generator_v34/model.json \
  --posture data/generator_v34/posture.json --hang data/generator_v34/hang.json
```

On the held-out plants (rep 4, scored once per version), v3.4 covers 57% of plant-days with each genotype's 10–90% band (frozen: 41%; 80% is the ideal), with genotype ranking (0.56) and the sign of genotype differences (93%) unchanged. For distribution tests, give each genotype its own seeds (the paper uses 20000 + 100 · genotype index + k): a plant's draws depend only on its seed, so the shared seeds 3001 + k give every genotype the same 20 draws.

## Make the GIFs

You need **Blender 5** and, for MP4s, **ffmpeg** on `PATH`. The scripts look for Blender at `C:/Program Files/Blender Foundation/Blender 5.0/blender.exe`. Pass `--blender PATH` to `plant_gif.py`, or edit `blender=` at the top of the shell scripts. Every GIF first remeshes the plant with the render engine (`scripts/g69_remesh.py`). Blender then renders one frame per day with Cycles.

### Any generated plant (no photos needed)

```sh
python scripts/plant_gif.py out/B73_new --label "New B73 plant" --out out/gifs/B73_new
```

- **Output:** `out/gifs/B73_new.gif`, `.mp4` and `_last.png`. Each frame is labelled with the day.
- **Staging:** `scripts/growth_gif_blender.py`. A white pot stands on a dark stand against a white backdrop, framed like the facility side camera, with the plant's leaf plane turned towards the camera.
- **Speed:** at the default `--samples 64 --width 600` a frame takes about 10–20 s. For a quick look, use `--samples 32 --width 400`.
- **Reruns:** meshes and frames are kept in `out/gifs/B73_new_work/` and reused. Delete that folder after regrowing the plant.

The input folder can be any of these:
- a plant from [Grow a plant](#grow-a-plant);
- a new plant from `data/g70_final/baselines/new/ours/<G>_<k>`;
- a regrowth from `data/g70_final/f4/gen_g70/<plant>_s<seed>`;
- a mix from `data/g71_interp/`.

### Next to the real plant (needs the facility photos)

These composite the generated plant into the facility's own cabinet photo, beside the real plant on the same days. The real plant is shown from the view that sees its leaves face-on each day.
- **Paths:** set `RAW` in `scripts/facility_growth_gif.py` to the facility photos.
- **Output:** the scripts write to `reports/deck_media/`. Create it first with `mkdir -p reports/deck_media`.
- **Python:** they run `.venv/Scripts/python.exe`. Edit `py=` at their top if your Python is elsewhere.

```sh
sh scripts/g70_final_gifs.sh 85-541-B73-4                # held-out plant: real vs its regrowth (final run, seed 0)
sh scripts/g70_final_newgifs.sh B73_00:85-480-B73-1      # a new plant, in the cabinet of the seedling it grew from
python scripts/facility_growth_gif.py 85-480-B73-1       # the real plant alone, from the facility camera
```

| Script | Output (in `reports/deck_media/`) |
|---|---|
| `g70_final_gifs.sh` (no plant given: all 20 held-out plants) | `<plant>_real_vs_generated_G70final.gif`, `<plant>_generated_growing_G70final.gif` |
| `g70_final_newgifs.sh` | `<seedling>_generated_growing_G70new_<G>_<k>.gif` |
| `facility_growth_gif.py` | `<plant>_growing.gif` |

`g70_final_gifs.sh` needs the regrowths in `data/g70_final/f4/gen_g70/`. To make them, run `python scripts/g70_final.py generate`.

## Calibrate

The chain fits every model the generator uses. Each stage reads only the training plants.

```sh
python scripts/g70_final.py all              # the whole chain on the final split -> data/g70_final/f4/
python scripts/g70_final.py STAGE [GENOTYPE ...]
python scripts/g56_dev_folds.py STAGE FOLD --method g70   # development folds 1-3 (rep r held out)
```

The stages run in this order, and each one resumes:

| Stage | Method | What it fits |
|---|---|---|
| `fits` | G48 | Growth per genotype on its training plants, through the L-system (`maize_calibration.exe`). |
| `models` | G25, G26, G52 | Posture over time, development, and each genotype's height curve. |
| `prep`, `calibrate` | G53 | Posture by leaf rank and stage, and length by stage. |
| `count` | G58 | Each genotype's leaf emission. |
| `genostage` | G60 | Each genotype's length, droop and angle by stage. |
| `breaks`, `spread`, `breakcal` | G63 | Leaf break timing and leaf spread. |
| `photoshape` | G64 | Leaf shape against the photos. |
| `life` | G66 | Leaf life and death. |
| `reach`, `arc` | G68, G69 | Hanging tips and leaf arc against the photos. |
| `photoleaf` | G70 | Each genotype's end-of-life leaf shapes from the photos (`reports/g70_shapes.json`). |
| `generate`, `realism` | G70 | Regrowth of the held-out plants, and the realism report. |

**The realism bar.** For each trait and stage, the gap between the generated plant and its real plant is compared with the gap between real siblings of the same genotype. The results are in `reports/g70_final_realism.md`.

**Before recalibrating:**
- **Back up the shipped models.** `data/g70_final/f4/` holds the frozen models, so copy it first, or point `h.OUT` in `scripts/g70_final.py` at a new folder.
- **Keep replicate 4 held out.** Develop on folds 1–3 (`g56_dev_folds.py`), and run the final split only to report.
- **No tassels.** The generator turns them off, and the calibration targets exclude them.
- **Native parameters only.** Changes go through the descriptor's own leaf parameters (including `droopExponent` and `sideBend`), never through control-point overrides.

## Between two genotypes

`python scripts/g71_genotype_interp.py run B73 CML247` grows two strips of plants (from each genotype's first training seedling, seed 3001) at mixes t = 0, 0.25, 0.5, 0.75 and 1.

**How it works.** Each fitted genotype entry is blended, and so is the EvoEngine profile:
- numbers linearly;
- height curves on a daily grid;
- tip samples by quantiles;
- photo leaf samples as a mixture.

`scripts/g71_run.py` runs the generator unchanged, pointed at the blended profile.

**Checks.** `check` confirms that t = 0 and t = 1 reproduce the frozen plants byte for byte. `summary` prints the traits along each strip.

## Requirements of the shipped DLLs

The engine DLLs are built for Windows x64. On another platform, build `maize_c_api` from the source in each `procmaize_*` folder; `build.bat` shows the flags.
