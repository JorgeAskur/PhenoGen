# Maize 4D generator

This repository holds the generator that grows synthetic maize plants day by day, starting from a real seedling scan. Each plant is described in the PhenoFrame descriptor on every scan day. The generator is the hybrid of the collaborator's L-system growth model (EvoEngine) and models fitted to reconstructed greenhouse plants.

It is the generator of the paper *From Real Plants to Synthetic 4D Maize: Reconstructing and Growing Plants by Genotype* (CVPR 2027 submission). [The paper](#the-paper) summarizes its method and results. This repository also has the scripts that turn generated plants into [virtual scans](#virtual-scans) and that build the [128k-plant synthetic dataset with tassels](#synthetic-dataset-128k-plants-with-tassels).

The code here is the generator as it was **frozen on 2026-10-24 (G70)**. Its models were fitted on replicates 1–3 of 20 genotypes, with replicate 4 held out. The paper uses **v3.4**: the same code with four refitted inputs (see [Final generator v3.4](#final-generator-v34)).

**Exact reproduction.** Run from this repository, the generator reproduces the frozen run's outputs byte for byte. For example, new plant B73_00 (seedling 85-480-B73-1, seed 3001) matches on every file of all 40 days. `python scripts/check_frozen.py` shows which files have changed since the freeze.

## The paper

### Data and pipeline

- **Plants.** 80 maize plants of 20 genotypes were each scanned 47–61 times from seedling to tassel (4,165 scans) at the University of Nebraska-Lincoln Greenhouse Innovation Center. Each scan is carved into a 3D mesh from the rig's 10 side cameras.
- **Split.** Each genotype has 4 replicates. Replicates 1–3 (60 plants) train and calibrate everything. Replicate 4 (20 plants) is held out and scored once per generator version.
- **Reconstruction (NeuroSymRec, not in this repository).** It turns every scan into a PhenoFrame descriptor, one procedural description per leaf. On the 104 sealed MaizeField3D field plants it finds 94.2% of the labelled leaves at 81.7% precision (F1 0.875). Of its 235 false leaves, 109 lie in the tassel, which PhenoFrame does not model; removing those raises F1 to 0.916.
- **Tracking.** Leaves are linked across days by a linear assignment on attachment height, azimuth and tip position. Each trait of a tracked leaf is then smoothed over its life by
  `y_k(t) = μ(a_k(t), ν_k, f_k) + b_k + η_k(t) + w_k(t) + ε_k,t`. The terms are:
  - `μ`: a mean curve in leaf age `a`, depending on the leaf's relative stem position `ν` and a flag `f` for leaves present at the first scan;
  - `b`: the leaf's lasting difference from the mean;
  - `η`: an Ornstein–Uhlenbeck deviation that fades over a few days;
  - `w`: a random walk from first sighting;
  - `ε`: Student-t measurement noise.
- **Generator.** It is fitted on the training plants' leaf tracks. That is the code in this repository.

### How a plant grows

A new plant `p` of genotype `g` starts from the first descriptor of one of `g`'s training seedlings and grows over that seedling's scan days. A seed `z` fixes all of its random draws. Every day the plant passes through four stages and yields a descriptor, the leaf tracks, a mesh and, optionally, a virtual scan.

1. **Development.** The L-system `Λ`, refit per genotype, sets the attached leaves `V_t = Λ(ω_g, κ_g·exp(−u_rate))` and the lowest attachment. Here `ω_g` are the genotype's L-system parameters, `κ_g` its leaf appearance rate, and `u_rate` the plant's random speed. The lowest starting leaves are lost first, on a per-genotype schedule.
2. **Height and length.**
   - **Height:** the top attachment follows the genotype's height curve `h_g`, stretched by the plant's random factor: `top(t) = top(0) + (h_g(t) − h_g(0))·exp(u_h)`, with `u_h = 0.134·N(0,1)` drawn from the seed (`phenoparse/g51_height_shape.py`).
   - **Spacing:** leaves below the top are spaced by the real gaps for each rank from the top and growth stage.
   - **Length:** `L_k = Ψ(ν_k)·α_g·exp(u_len + b_len,k)`, with a profile `Ψ` over stem position, the genotype's scale `α_g`, a plant factor `u_len` and a leaf factor `b_len,k ~ N(0, 0.08²)` (`LENGTH_SD` in `phenoparse/g26_development.py`).
3. **Posture.** Each leaf grows, opens and droops over its life. Each posture trait (leaf angle, droop, droop exponent, side bend and width) follows
   `y_k(t) = μ_y(a_k(t), ν_k, f_k) + b_y,k + η_y,k(t) + o_y(r_k, st) + γ_y·o_y,g(st) + u_y,p`. The terms are:
   - the first three terms: the over-time model above, with sizes fitted on the tracked leaves;
   - `o_y`: an offset shared by all genotypes, by rank from the top `r` and growth stage `st`;
   - `o_y,g`: the genotype's own offset, shrunk by `γ_y`;
   - `u_y,p`: the plant's random difference.

   A leaf's droop never decreases in this stage.
4. **Final shaping** (`phenoparse/g70_true_leaf.py`).
   - **Traced leaf:** each leaf draws one leaf of its genotype at its final rank from the top, traced on the facility's side photos. It keeps the traced leaf's angle, droop, droop exponent and hanging tip together.
   - **Blend:** once the leaf drops below the top two, these parameters are linearly blended over 5 days from the posture stage's values to the traced ones. Its length is blended the same way, toward the traced leaf's length relative to its reconstruction.

### Fitting

- **Data.** Every part is fitted to the leaf tracks of the 60 training plants.
- **L-system.** CMA-ES fits 22 of the 37 L-system coefficients per genotype to top height, leaf count, and leaf length against height. The timing of leaf emergence is then adjusted until the leaves gained in three time windows match.
- **Tables.** The height curve, gap table and length profile are training means by day, rank and stage.
- **Offsets.** The posture and size offsets are corrected for bias over 3 rounds of regrowing the training seedlings: `o ← o + (mean_real − mean_gen)`.
- **Shrinkage.** With only three training plants per genotype, part of the spread between genotype offsets is sampling noise. Each genotype offset is therefore shrunk by `γ_y = max(0, (V_y − N_y)/V_y)`, where `V_y` is the observed variance of the genotype offsets and `N_y` the part expected from noise alone.
- **Plant-to-plant variation.** Each plant draws its random differences once from its seed: scales for leaf length, spacing, appearance rate and height; offsets for width, angle, droop and droop exponent; and its leaf-row angle, leaf-loss timing and photo shapes. The same seed gives the same differences under any genotype.
  - Different seedlings already vary, so each draw adds only the variation that real replicates show beyond the seedling's own. Its spread is set on the training plants by repeating `σ_i² ← max(0, σ_i² + (s²_real − s²_gen)/β_i²)` (`β_i`: how strongly the trait responds to draw `i`). v3.4's height spread was instead fitted directly to the training plants' per-day height spread minus measurement noise.
  - The draws stay fixed over a season, so generated plants keep their character more rigidly than real plants do.
- **Genotype as a control.** The generator uses a genotype only to look up its fitted tables, so a new genotype is a new set of table entries.
  - **Blending:** genotypes A and B blend as `T = (1 − w)·T_A + w·T_B`. Lists of measured values are interpolated through their percentiles, and shapes are picked from both genotypes in proportion. See [Between two genotypes](#between-two-genotypes).
  - **Designed genotype A → B:** it takes its growth from A (leaf appearance and timing, height, leaf length and width) and its posture from B (angle, droop, side bend, leaf arrangement, hanging tips and photo shapes).

### How the paper measures it

All scores are on the 20 held-out plants with 5 seeds per plant. Intervals are plant-bootstrap intervals (2,000 resamples).

- **Trait distance.** Growth is compared on descriptors, leaf by leaf, not as surfaces: a surface distance would mix in the plant's rotation in its pot, and it cannot tell a missing leaf from a short one.
  - **Days and pairing:** two plants are compared on 10 days spread evenly over the season before tasseling, each on its nearest scan. Visible leaves (≥ 20 cm) are paired by rank from the top.
  - **Pair cost:** the mean over seven traits (attachment height, length, width, angle, droop, droop exponent and side bend) of `|Δ| / (1.4826 · MAD over real leaves)`.
  - **Unpaired leaves:** a leaf present in only one plant costs 2.
  - **Total:** each day's cost is divided by the larger leaf count, and the distance is the mean over the days. Leaf direction is left out, because pots stand at arbitrary rotations.
  - **Code:** `phenoparse/g28_benchmark.py`.
  - **Scale:** two real plants of a genotype are 0.97 apart. That is the scale: a set that averages plants can come closer than any real plant, so distance is read together with the next three measures.
- **Regrowth:** a held-out plant regrown from its first scan, against its real season.
- **Variety:** the distance between two new plants of a genotype.
- **Newness:** the distance from a new plant to the nearest training plant.
- **Recognition:** the plant-day accuracy on the held-out real plants of genotype classifiers trained on a set's new plants.
- **Scan realism (FD).** The Fréchet distance between a set's virtual carved scans and the 975 real held-out scans, in the features of a frozen leaf detector. Traits do not capture how a plant looks, and the look is what a network trained on the data sees.

### Results

| Generator | Distance | Variety | Newness | Recognition |
|---|---|---|---|---|
| **Ours (v3.4)** | 0.96 | 0.80 | 0.90 | 27% |
| Neural sequence model | 0.84 | 0.78 | 0.76 | 29% |
| Diffusion model | 0.80 | 0.67 | 0.44 | 41% |
| Median plant | 0.74 | 0.32 | 0.54 | 38% |
| Copy of a plant | 0.91 | 0.68 | 0.00 | 42% |
| Growth curves | 0.95 | 0.82 | 0.89 | 32% |
| CropCraft / Demeter / L-system | 1.63–1.87 | 0.78–0.87 | 1.38–1.61 | 7–22% |
| Real plants | 0.97 | 0.97 | 0.89 | 42% |

- **Plant level.**
  - A regrown held-out plant is as far from its real season (0.96) as a real sibling is (0.97), with variety and newness near the real values.
  - As scans, generated plants are as close to real as the reconstructions of the real plants (FD 10.9 vs 9.5; difference +1.4, CI [−2.1, +6.1]) and closer than every baseline (11.9–36.1).
- **Genotype level** (20 new plants per genotype against the held-out plants, every 3 days from day 3 to 36).
  - **Ranking:** genotype means rank the held-out plants at Spearman 0.56. One real plant of the genotype ranks them at 0.51, and the mean of its three training plants at 0.61.
  - **Differences:** 93% of clear genotype differences keep their sign, at 0.66 of their real size.
  - **Between-genotype share:** 0.60 of the variance lies between genotypes, against 0.53 for real plants.
- **Limits.**
  - The spread is too narrow: 57% of held-out plant-days fall inside the 10–90% band, where 80% is expected.
  - Plants keep their character too rigidly: persistence 0.59 against 0.36.
  - There are no tassels.
- **Few real plants.**
  - **Forecasting:** with 5 real training plants, adding 400 generated plants lowers the 14- and 21-day forecast error, relative to carrying the last reading forward, from 0.49 to 0.35.
  - **Leaf detection:** a leaf detector trained on 2,000 generated plants ties one trained on 12,496 generic synthetic plants (F1 0.887 vs 0.880).
- **Ablation.**
  - Per-genotype growth and posture alone produce the trait match (0.919, below a sibling's 0.971).
  - The later parts produce the look, cutting FD from 16.5 to 10.2, mostly through the hanging-leaf arc (−8.8).

## Layout

| Path | What it is |
|---|---|
| `phenoparse/` | Generator and calibration modules, named by stage. The entry point is `g70_true_leaf.py`. |
| `scripts/g56_dev_folds.py` | Calibration harness: every stage of the chain, on development folds 1–3. |
| `scripts/g70_final.py` | The same chain on the final split (reps 1–3 train, rep 4 held out). Writes `data/g70_final/f4/`. |
| `scripts/g70_final_baselines.py` | New plants per genotype, plus the two baselines (neural sequence model, per-genotype median). |
| `scripts/g71_genotype_interp.py` | Grows a plant between two genotypes. |
| `scripts/plant_gif.py`, `scripts/growth_gif_blender.py` | Growth GIFs of any generated plant, rendered in Blender (no photos needed). |
| `scripts/scan_plant.py` | Virtual scans of a generated plant: the rig's carved hull (`plant_mesh.obj`) and the carved point cloud used for the paper's scan realism. |
| `scripts/g124_tassel_dataset.py` | Builds the 128k-plant dataset with tassels and per-point labels. Helpers: `g124_textures.py`, `g124_preview.py`, `g124_render_blender.py`, `g124_existing_camera_stats.py`. |
| `scripts/g92_final_calibration.py` | The last calibration round (v3.4), and the generator command the dataset uses. It imports `g80`, `g81`, `g83` and `g90`. |
| `data/generator_v32/variation.json` | The v3.4 spreads, at the path `g92_final_calibration.py` reads; it is identical to `data/generator_v34/variation.json`. |
| `data/g124_tassel_dataset/` | The dataset's camera placements, each genotype's tassel day, and its textures. |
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

## Virtual scans

In the paper, generated plants are captured by a virtual scanner that copies the facility's camera rig. They then pass through the same carving and reconstruction as real scans. `scripts/scan_plant.py` runs both of the paper's scanners on every day of a generated plant, or on chosen days:

```sh
python scripts/scan_plant.py out/B73_new out/B73_new_scans                     # every day, both scanners
python scripts/scan_plant.py out/B73_new out/B73_new_scans --mode rig --days 10 20 30
```

| Mode | Scanner | Output per day | What it is for |
|---|---|---|---|
| `rig` | G19, `phenoparse/g19_synthetic_scan.py` | `plant_mesh.obj` | The rig's own format. The plant is set in the rig frame (z up, metres, grid floor at z = −1) and its silhouettes are drawn at the rig's 10 side angles. A 512³ grid (3.9 mm voxels) is carved, with a 2.9 mm silhouette dilation calibrated against real hulls. This is the file a real scan delivers and the reconstruction reads. |
| `carve` | R354, `phenoparse/r4_hullcarve.py` | `carved.ply` (float32 xyz, metres, y up) | The paper's scan realism (FD). 400k surface samples paint the silhouettes, a 1.96 mm grid is carved, and the plant is turned to a random azimuth set by `--seed`. |

A day takes about 1–2 s. `python -m phenoparse.g19_synthetic_scan make PLANT.xml OUT_DIR` also scans a single descriptor.

## Synthetic dataset (128k plants with tassels)

`scripts/g124_tassel_dataset.py` builds **PhenoFrameTassel128k**: 128,000 synthetic maize plants from generator v3.4, each with a single-view point cloud and per-point labels. It follows the layout of the earlier `ProceduralDataWithTassels` set. Unlike the paper's data, these plants **have tassels**. The dataset is not used in the paper.

![Sample plants: textured mesh, cloud by class, cloud by instance](reports/media/g124_samples_preview.png)

### What each plant is

Plant `i` is fully determined by `i`; its seed is 10,000,000 + `i`.

- **Genotype and start:** genotype `i mod 20`. It grows from training plant `(i div 20) mod 3` of that genotype.
- **Growth:** the unchanged v3.4 generator grows it over a full season (`g92_final_calibration.command`).
- **Day:** `(T_g + 14) · Beta(2, 1)`, skewed toward older plants. `T_g` is the genotype's median tassel day after the first scan (21–39 days; `data/g124_tassel_dataset/tassel_days.json`, from `data/g4d_tassel.json`).
  - The generated season ends at the tassel cut. A later day keeps the plant at its last generated day, since maize stops adding leaves at tasseling.
  - About half of the plants (52%) are past `T_g`; the share is 46–64% depending on genotype.
- **Tassel** (when day ≥ `T_g`):
  - **Source:** from the original C++ model (`Maize.exe --from-xml`).
  - **Per-plant variation:** scale 0.0130–0.0175, 5–14 branch nodes, 18–30 spike nodes, branch insertion angle 25–50°, and droop.
  - **Peduncle:** raises it 10–25 cm over the 5 days after `T_g`.
- **Mesh:** leaves and stem come from the render engine (`procmaize_render_arc`), as for the paper's figures. The stem below the soil is not scanned.
- **Camera:** drawn from the existing set's camera placements (`existing_cameras.json`). Its distance, height and aim point are scaled to the plant's height, at a random azimuth.
- **Points:** the visible surface is found by sampling the mesh densely and keeping the nearest sample per sensor pixel (0.0202° pitch). Then exactly **8,192** visible points are drawn.

### Files per plant (`PFT_XXXXXX*`)

| File | Contents |
|---|---|
| `.ply` | 8,192 points (x, y, z double) with `semantic` (0 stem with peduncle, 1 leaf: blade and sheath, 2 tassel) and `instance` (0 stem, k + 1 for leaf id k, n_leaves + 1 for the tassel). |
| `.xml` | The PhenoFrame descriptor, with the tassel settings. |
| `_camera_pose.json` | Camera to world, OpenGL convention (looks down −z, y up). |
| `_skeleton.obj`, `_skeleton.xml` | Stem (continued up the peduncle), leaf midribs, and tassel centrelines. |
| `_mesh.obj` | The full textured mesh the cloud was scanned from: objects `stem`, `leaf_<id>`, `tassel`, with UVs and normals. Materials are in the shard's `maize.mtl` and `textures/`. |
| `_meta.json` | Genotype, day, tassel day, seeds, tassel settings, camera, and points per class. |

The plants are stored as `shard_XXX.tar.gz`, 1,000 plants each (about 1.85 GB). The full set is 128 shards, about 235 GB.

### Setup

1. **Generator.** Complete [Setup](#setup) (Python, PhenoFrame/`pymaize`, `data/g21_consolidated/`). The dataset runs the generator only, never the calibration.
2. **Maize.exe for the tassels.** Build `Maize.exe` from <https://github.com/JorgeAskur/ProceduralModelMaize>, branch `newgen`, which has the headless `--from-xml` mode with `--export-skeleton`.
   - **Build:** use Visual Studio 2022, x64 Release; the dependencies come from vcpkg.
   - **Location:** set `MAIZE_EXE` to it, or edit `EXE` at the top of `scripts/g124_tassel_dataset.py`.
   - **Test:** `Maize.exe --headless --from-xml some_plant.xml --output test --export-skeleton` should write `test.obj` and `test_skeleton.obj`.
3. **Output folder.** Set `G124_OUT_ROOT`. Shards go to `$G124_OUT_ROOT/PhenoFrameTassel128k/`; the default is `Z:/data/vazque81/MaizeData`. Each worker stages its shard under `data/g124_tassel_dataset/work/` (a few GB) and copies it out when it is complete.
4. **Textures.** They are shipped in `data/g124_tassel_dataset/textures/`. `python scripts/g124_textures.py` remakes them.

### Run

```sh
# one plant, to check the setup (about 15 s)
python scripts/g124_tassel_dataset.py sample 7 out/g124_check

# a tiny run of the shard machinery: 2 shards of 2 plants, to PhenoFrameTassel128k_test
G124_TEST=1 python scripts/g124_tassel_dataset.py work

# the full set: start as many workers as memory allows (each about 0.6-1 GB), each in its own shell
python scripts/g124_tassel_dataset.py work
python scripts/g124_tassel_dataset.py status        # shards done, plants in open shards
```

- **Shards:** workers claim shards through files in `data/g124_tassel_dataset/work/claims/`, which hold the worker's process id. Any number of workers can run, and they can be stopped and restarted at any time.
- **Resuming:** a restarted worker takes over a dead worker's shard and skips the plants already staged.
- **Failures:** a failed plant is logged in `data/g124_tassel_dataset/work.log` and retried the next time its shard is opened.
- **Timing:** a plant takes 13–30 s, mostly the generator growing its season, so a shard takes about 4.3 h per worker.
- **Reproducibility:** a plant built from this repository is byte-identical to the same plant in the running set (checked on `PFT_000007`: cloud, mesh, descriptor and skeleton).

### Look at it

```sh
blender -b --factory-startup -P scripts/g124_render_blender.py -- out/g124_check   # renders from each plant's camera
python scripts/g124_preview.py out/g124_check out/g124_check/preview.png           # mesh, cloud by class, by instance
```

`scripts/g124_existing_camera_stats.py` remeasures the camera placements from the old set's tar. You only need it to change the camera model.

## Requirements of the shipped DLLs

The engine DLLs are built for Windows x64. On another platform, build `maize_c_api` from the source in each `procmaize_*` folder; `build.bat` shows the flags.
