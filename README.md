# PhenoGen: Per-Genotype 4D Plant Generation from Reconstructed Plants

This is the code of the paper *PhenoGen: Per-Genotype 4D Plant Generation from Reconstructed Plants*.

- **Paper:** [arXiv:2612.25749](https://arxiv.org/abs/2612.25749)
- **Data:** [4DMaize on Hugging Face](https://huggingface.co/datasets/JorgeAskur/4DMaize), the reconstructed greenhouse plants (a PhenoFrame descriptor and mesh for each plant and scan)

The code has three parts:
1. **Reconstruction** (`reconstruct.py scan|cloud`). It turns a 3D scan of a real maize plant into a **PhenoFrame** procedural descriptor (stem spline plus per-leaf parameters), labelled by construction.
2. **Leaf tracking** (`reconstruct.py track`). It links a plant's reconstructed scans into one 4D sequence with stable leaf identities.
3. **The 4D generator** (`grow.py`). It grows new plants of a measured genotype day by day, starting from a real seedling's first scan. Each day it writes a descriptor, a mesh and, optionally, a virtual scan made the way the greenhouse rig scans a real plant.

The generator was fitted on reconstructed greenhouse plants: 80 plants of 20 maize genotypes, each scanned 47–61 times from seedling to tassel (4,165 scans). Replicates 1–3 of each genotype (60 plants) fit the generator, and replicate 4 is held out for evaluation. The trained networks and the fitted parameters for all 20 genotypes are included. The reconstructed plants themselves are the [4DMaize dataset](https://huggingface.co/datasets/JorgeAskur/4DMaize).

## Reconstruction

Learned networks propose; the procedural model decides:
- **Propose.** The stem frame comes from the scan's sheath rings. A count prior and a set network predict the leaf count. A leaf detector finds the leaves one at a time and gives each one's attachment height and direction. A small network reads each leaf's starting angle, droopiness, droop exponent and side bend from its own points.
- **Fit.** For each leaf count near the most likely one, the descriptor is fitted leaf by leaf. It is rendered, carved the way the rig carves a scan, and compared with the scan by a truncated Chamfer distance (searched over yaw, 10 cm cap). A move is kept only if it lowers the objective by at least 0.25 mm. Leaf birth and duplicate-leaf removal are accept-or-reject moves on the same objective.

```sh
python reconstruct.py scan SCAN_DIR out/recon --seed 0          # SCAN_DIR/plant_mesh.obj: the rig's carved scan, z up
python reconstruct.py cloud plant.ply out/recon_cloud --seed 0  # a raw point cloud (x, y, z in metres, z up)
```

- **Output.** Each run writes `plant.xml` (the descriptor), `plant.obj` (its mesh), `program.json` (the fitted program) and `report.json` (the estimated frame, which maps the raw scan into the descriptor's frame, plus the merge's decisions).
- **Cost.** A scan takes about 7 minutes on a CPU and needs up to 6 GB of memory.
- **Seed.** The seed fixes the fit's sampling; the greenhouse scans used their index in time order.

**MaizeField3D result.** The reconstruction was tested on 104 sealed MaizeField3D plants (1,112 labelled leaves), each reconstructed from its raw 100k-point cloud alone:
- it finds 94.2% of the leaves at 89.3% precision (F1 0.916), with the tassel region left out for every method compared (PhenoFrame has no tassel);
- it measures leaf length with a median error of 5.4 cm.

**A whole greenhouse season.** Point `--raw` at the folder of rig scans (one folder per scan, holding `plant_mesh.obj`). Reconstructions go to `data/g4d_reconstructions/`:

```sh
python reconstruct.py all --raw D:/greenhouse_raw --worker 0 --workers 4   # start workers 0..3 side by side
python reconstruct.py status --raw D:/greenhouse_raw
python reconstruct.py track 85-480-B73-1 --raw D:/greenhouse_raw           # once all of the plant's scans are done
```

- **Workers.** Finished scans are skipped, so a stopped worker can simply be restarted.
- **Tracking.** `track` links the leaves of successive scans by a linear assignment on height, direction and tip position. It drops short-lived tracks and repairs swapped identities by leaf shape. Each trait is then smoothed over the leaf's life (a mean curve in leaf age plus a lasting offset, a fading deviation, a random walk and heavy-tailed noise), and heights are kept non-decreasing.
- **Output.** `track` writes one tracked descriptor per scan to `data/g21_consolidated/<scan>/`: the real plants `calibrate.py` fits the generator on.

## How the generator works

A genotype does not come from genetic data. It is a key that selects parameters fitted on that genotype's training plants. A plant is grown from three things:
- the genotype;
- the first descriptor of one of the genotype's real seedlings;
- a random seed, which fixes every random draw.

Each day the plant goes through four stages:
1. **Development.** A parametric L-system (`A(r,b) → I(r) [L(r)] A(r+1, b−1)`, refit per genotype) sets when leaves appear and when the lowest leaves are shed.
2. **Height and length.** The top attachment follows the genotype's height curve, scaled by the plant's own factor. Leaves are spaced by the real gaps per rank and growth stage. Leaf length follows a profile over stem position, scaled per genotype, per plant and per leaf.
3. **Posture.** Leaf angle, droop, droop exponent, side bend and width follow a model over leaf age fitted on the tracked leaves of real plants. On top of it come an offset shared by all genotypes, the genotype's own offset and the plant's random offset.
4. **Final shaping.** Each leaf below the top two is blended toward a final shape. The shape is drawn from leaves of the same genotype and rank, traced on the training plants' side photos.

**Fitting.** Everything is fitted on the leaf tracks of the 60 training plants:
- **L-system.** CMA-ES fits 22 of the 37 L-system coefficients per genotype to top height, leaf count and leaf length versus height. The timing of leaf emergence is then adjusted.
- **Offsets.** Posture and size offsets are corrected for bias over three rounds of regrowing the training seedlings.
- **Shrinkage.** Each genotype offset is shrunk by the part of its spread that three plants per genotype would show from sampling noise alone.
- **Last step** (`scripts/genotype_refine.py`). Each grown plant is moved onto its genotype's training mean curves of top height, leaf length, width, angle and droop. It also gets the extra within-genotype spread the training plants show: a lasting offset for size and a drifting one for posture.

**Plant-to-plant variation.** Each plant draws its random differences once from its seed: scales for leaf length, spacing, appearance rate and height; offsets for width, angle, droop and droop exponent; leaf-row angle, leaf-loss timing and photo shapes. The same seed gives the same differences under any genotype. Each draw's spread is solved by least squares so that generated plants vary within a genotype as much as real replicates do beyond their seedlings' own differences.

## Results on the held-out plants

**Genotype level.** 20 new plants per genotype are compared with the 20 held-out plants on six traits (top attachment height, leaf count, leaf length, droop, leaf angle, width), every 3 days from day 3 to day 36.

| Measure | Generated | Real plants |
|---|---|---|
| Genotype ranking (Spearman, genotype means vs held-out) | 0.58 | 0.51 (one plant), 0.61 (mean of three) |
| Clear genotype differences that keep their sign | 96% | 97% |
| Size of genotype differences (slope) | 0.83 | |
| Share of variance between genotypes | 0.59 | 0.53 |
| Heritability difference from real, mean of six traits | 0.06, closest of all generators compared | |
| Held-out plant-days inside the 10–90% band | 66% | 80% expected |
| Persistence of a plant's offset over 6 days | 0.61 | 0.36 |

**Plant by plant.** Distances are trait distances in units of real spread.

| Measure | Generated | Real plants |
|---|---|---|
| A held-out plant regrown from its first scan, distance to its real season | 0.96 | 0.97 (a sibling) |
| Variety between two new plants of a genotype | 0.83 | 0.97 |
| Distance from a new plant to the nearest training plant | 0.90 | 0.89 |
| Genotype recognition by classifiers trained on the set's plants | 34% | 42% |
| Fréchet distance of virtual scans to the real held-out scans | 11.4 | 9.5 (reconstructions of the real plants) |

**Use as training data.**
- **Forecasting.** With 5 real training plants, adding 400 generated plants lowers the 14- and 21-day forecast error (relative to carrying the last reading forward) from 0.49 to 0.35.
- **Leaf detector, MaizeField3D.** A detector trained on 2,000 generated plants ties one trained on 12,496 generic synthetic plants (F1 0.884 vs 0.880).
- **Leaf detector, Pheno4D maize.** On these unseen plants it finds more leaves than the generic detector (F1 0.876 vs 0.815).

**Limitations.**
- The procedural model has no tassel (the dataset tool below adds one with a separate program).
- Generated plants vary less within a genotype than real ones (coverage 66%, against 80% expected).
- Generated plants keep their offsets longer than real plants do.
- A genotype needs fitted parameters: a genotype the generator was not fitted on, built from the other genotypes' mean tables, ranks at only 0.28.
- All plants come from one greenhouse and one season.

## Setup

1. Install Python 3.13 and run `pip install -r requirements.txt`.
2. Install **PhenoFrame** (`pymaize`): `pip install -e` from <https://github.com/JorgeAskur/PhenoFrame>.
3. On Windows, install the Microsoft Visual C++ 2015–2022 x64 runtime, which the L-system build uses.

Everything else the generator reads is in the repository:
- the EvoEngine genotype profiles and the L-system build, in `external/` (see `external/README.md`);
- each seedling's first scan;
- the fitted parameters.

Run every command from the repository root. The reconstruction also uses `procmaize/maize_c_api.dll`, a PhenoFrame engine build that renders the droop exponent and side bend (source and `build.bat` in `procmaize/`).

## Grow plants

```sh
python grow.py B73 --out out/B73_new --seed 3001                          # one plant from B73's first training seedling
python grow.py B73 --out out/B73 --count 20 --seed 20200 --workers 4      # 20 plants (seedling k mod 3, seed 20200 + k)
python grow.py B73 --out out/B73_regrown --seedling 85-541-B73-4 --seed 0 # regrow a held-out plant from its first scan
```

- **Seeds.** A plant's random draws depend only on its seed, and its last-step spread on its folder name. Give each genotype its own seeds when comparing genotypes. The paper's new plants used seed 20000 + 100 × (genotype's index in alphabetical order) + k; the second command reproduces B73's.
- **Last step.** `--no-refine` skips it (the genotype mean correction and spread); `python scripts/genotype_refine.py PLANT_DIR` applies it later.
- **Output.** One `day_XXX.X/` folder per day, holding:
  - `plant.xml`: the descriptor;
  - `plant_seen.xml`: what a scan would show (no whorl leaves, held dying leaves or hanging tips);
  - `plant.obj`: the mesh;
  - `tracks.json`: leaf identities across days.

## Between two genotypes

Because a genotype is only a set of fitted parameters, two genotypes can be blended.

```sh
python blend_genotypes.py run EP1 T9      # 12 plants at each mix t = 0, 0.25, 0.5, 0.75, 1 -> out/blends/EP1-T9/t<t>/k<k>
python blend_genotypes.py check EP1 T9    # t = 0 and t = 1 reproduce direct runs of EP1 and T9, file for file
```

- **What is blended.** Numbers are blended linearly; height curves on a daily grid; measured samples through their quantiles; the last step's mean corrections linearly. Each leaf blends its photo shape from A's samples and from B's, so it morphs continuously from A to B.
- **Same randomness across mixes.** Plant k starts from training seedling k mod 6 (A's three, then B's) with seed 3001 + k at every mix.

## Virtual scans

```sh
python scan_plant.py out/B73_new out/B73_new_scans [--mode rig|carve|both] [--days 10 20 30]
```

- **`rig`** writes `plant_mesh.obj`, the hull carved from the greenhouse rig's 10 side views on its 512³ grid. A real scan arrives in the same format.
- **`carve`** writes `carved.ply`, a point cloud carved on a 1.96 mm grid.

## Make a dataset

`make_dataset.py` builds a large labelled point-cloud dataset of generated plants. Each plant is grown to a random day and seen by one camera. Once a plant is past its genotype's tasseling day, a tassel is added. Dataset plants are grown without the last step, so existing shards stay reproducible.

- **Plant `i`:** genotype `i mod 20` and seed 10,000,000 + `i`. The day is skewed toward older plants, and about half of the plants carry a tassel.
- **Files per plant:**
  - `.ply`: 8,192 visible points (x, y, z as doubles) with `semantic` labels (0 stem, 1 leaf, 2 tassel) and `instance` labels (0 stem, k + 1 for leaf k, last for the tassel);
  - `.xml`: the descriptor;
  - `_camera_pose.json`: camera to world, OpenGL convention;
  - `_skeleton.obj` and `_skeleton.xml`: stem, leaf midribs and tassel;
  - `_mesh.obj`: the textured mesh the points were taken from;
  - `_meta.json`: genotype, day, seeds, tassel settings and camera.
- **Storage:** plants are packed 1,000 to a shard (`shard_XXX.tar.gz`, about 1.85 GB) together with `maize.mtl` and `textures/`.

**Setup.** On top of [Setup](#setup), the tassels need **Maize.exe**:
1. Build it from <https://github.com/JorgeAskur/ProceduralModelMaize>, branch `newgen` (Visual Studio 2022, x64 Release, vcpkg).
2. Set the environment variable `MAIZE_EXE` to its path.
3. Check it: `Maize.exe --headless --from-xml plant.xml --output test --export-skeleton` should write `test.obj` and `test_skeleton.obj`.

```sh
python make_dataset.py sample 7 out/check                                # one plant, to check the setup (~15 s)
python make_dataset.py work --out D:/maize_dataset --plants 10000 --workers 4
python make_dataset.py status --out D:/maize_dataset --plants 10000
python make_dataset.py render out/check                                  # Blender renders from each plant's camera
python make_dataset.py preview out/check out/check/preview.png           # mesh, cloud by class, cloud by instance
```

- **Size:** `--plants` is rounded up to whole shards.
- **Time:** a plant takes 13–30 s, and each worker needs about 1 GB of memory.
- **Restarts:** workers can be stopped and restarted at any time. A restarted worker continues the open shards and retries failed plants.
- **Staging:** each worker builds its shard locally under `data/` and moves it to `--out` when it is complete.

## GIFs

```sh
python scripts/plant_gif.py out/B73_new --label "New B73 plant" --out out/gifs/B73_new
```

This renders every day in Blender 5 and writes `.gif`, `.mp4` (with ffmpeg) and `_last.png`. Pass `--blender PATH` if Blender isn't in the default location, and use `--samples 32 --width 400` for a quick look.

## Calibrate

```sh
python calibrate.py all --real-plants D:/consolidated --raw D:/greenhouse_raw    # the whole chain
python calibrate.py STAGE [GENOTYPE ...] --real-plants ... --raw ...            # one stage
python calibrate.py STAGE --dev-fold 1 ...                                      # develop with replicate 1 held out
```

- **Inputs:** calibration needs the full reconstructed real plants (one descriptor per scan day, 7.3 GB) and the raw greenhouse folder (voxels and skeletons).
- **Stages, in order:** `fits`, `models`, `prep`, `calibrate`, `count`, `genostage`, `breaks`, `spread`, `breakcal`, `photoshape`, `life`, `reach`, `arc`, `photoleaf`, `generate`, `realism`, and then `final-round` for leaf emission and width.
- **The last step is not refit here.** Its two tables (`data/genotype_refine/`) were fitted on the same training plants against the shipped generator. Refit them if you recalibrate.
- **Before you start:** calibration overwrites the shipped parameters, so back up `data/` first.
- **Rules:**
  - Keep replicate 4 held out.
  - Leave out tassels.
  - Change only the descriptor's own parameters.

## Reproducibility

- **Frozen code.** The growth code was frozen on 2026-10-24, and `python scripts/check_frozen.py` lists the files changed since. Three are changed on purpose, and none of the changes affects outputs (plants regrow byte for byte):
  - paths can be set by environment variables;
  - the plant list can come from the shipped reports when the raw scans are absent.
- **Paper plants.** `grow.py` and `blend_genotypes.py` reproduce the paper's generated plants byte for byte, descriptors and meshes alike (checked on a new B73 plant grown from scratch and on a blended EP1–T9 plant).
- **Paper reconstructions.** `reconstruct.py scan` and `cloud` reproduce the paper's reconstructions byte for byte (checked on a greenhouse scan and a MaizeField3D validation plant). The descriptor template in `data/ProcMaize_v5/` is a copy restored from the original data; it gives the same reconstructions.

## Engine DLLs

The engine DLLs (`procmaize/maize_c_api.dll` and `procmaize_*/build/maize_c_api.dll`) are prebuilt for Windows x64. On another platform, rebuild them from the source in each folder; `build.bat` shows the flags.

## Citation

```bibtex
@misc{vazquez2026phenogenpergenotype4dplant,
      title={PhenoGen: Per-Genotype 4D Plant Generation from Reconstructed Plants},
      author={Jorge Vazquez and Alejandro Garcia and Zhongjie Ji and James Schnable and Bedrich Benes},
      year={2026},
      eprint={2612.25749},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.25749},
}
```

## License

The code in this repository is released under the MIT License (see `LICENSE`), with these exceptions:
- `external/` holds EvoEngine files included with the maintainers' permission. They stay under the EvoEngine Source Available License (`LICENSE` in each folder), which does not allow further copying or reuse outside this project.
- `tinyxml2.cpp` and `tinyxml2.h` in the engine folders are TinyXML-2 by Lee Thomason, under the zlib license stated in those files.
