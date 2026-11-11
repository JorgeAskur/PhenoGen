# Maize 4D generator

This generator grows synthetic maize plants day by day from a real seedling scan. Each day it writes the plant as a PhenoFrame descriptor and a mesh. It combines the EvoEngine L-system growth model with models fitted to reconstructed greenhouse plants: 20 genotypes, replicates 1–3 for training and replicate 4 held out.

It is the generator of the paper *From Real Plants to Synthetic 4D Maize: Reconstructing and Growing Plants by Genotype*.

**Freeze check.** The code was frozen on 2026-10-24, and `python scripts/check_frozen.py` lists the files changed since. Three are changed on purpose, and none of the changes affects outputs (plants regrow byte for byte):
- paths can be set by environment variables;
- the plant list can come from the shipped reports when the raw scans are absent.

## Setup

1. Install Python 3.13 and run `pip install -r requirements.txt`.
2. Install **PhenoFrame** (`pymaize`): `pip install -e` from <https://github.com/JorgeAskur/PhenoFrame>.
3. On Windows, have the Microsoft Visual C++ 2015–2022 x64 runtime, which the L-system build uses.

Everything else the generator reads is in the repository:
- the EvoEngine genotype profiles and the L-system build, in `external/` (see `external/README.md`);
- each seedling's first scan;
- the fitted models.

Run every command from the repository root.

## Grow plants

```sh
python grow.py B73 --out out/B73_new --seed 3001                          # one plant from B73's first training seedling
python grow.py B73 --out out/B73 --count 20 --seed 20000 --workers 4      # 20 plants (seedling k mod 3, seed 20000 + k)
python grow.py B73 --out out/B73_regrown --seedling 85-541-B73-4 --seed 0 # regrow a held-out plant from its first scan
```

- **Seeds.** A plant's random draws depend only on its seed. Give each genotype its own seeds when comparing genotypes.
- **Output.** One `day_XXX.X/` folder per day, holding:
  - `plant.xml`: the descriptor;
  - `plant_seen.xml`: what a scan would show (no whorl leaves, held dying leaves or hanging tips);
  - `plant.obj`: the mesh;
  - `tracks.json`: leaf identities across days.

## Between two genotypes

```sh
python blend_genotypes.py run B73 CML247       # plants at mixes t = 0, 0.25, 0.5, 0.75, 1
python blend_genotypes.py check B73 CML247     # t = 0 and 1 reproduce the plain genotypes byte for byte
```

## Virtual scans

```sh
python scan_plant.py out/B73_new out/B73_new_scans [--mode rig|carve|both] [--days 10 20 30]
```

- **`rig`** writes `plant_mesh.obj`, the hull carved from the greenhouse rig's 10 side views on its 512³ grid. A real scan arrives in the same format.
- **`carve`** writes `carved.ply`, a point cloud carved on a 1.96 mm grid.

## Make a dataset

`make_dataset.py` builds a dataset of generated plants: one plant per index, each grown to a random day, with a tassel once the plant is past its genotype's tasseling day, and seen by one camera.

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

- **Inputs:** calibration needs the full consolidated real plants (one descriptor per scan day, 7.3 GB) and the raw greenhouse folder (voxels and skeletons).
- **Stages, in order:** `fits`, `models`, `prep`, `calibrate`, `count`, `genostage`, `breaks`, `spread`, `breakcal`, `photoshape`, `life`, `reach`, `arc`, `photoleaf`, `generate`, `realism`, and then `final-round` for leaf emission and width.
- **Before you start:** calibration overwrites the shipped models, so back up `data/` first.
- **Rules:**
  - Keep replicate 4 held out.
  - Leave out tassels.
  - Change only the descriptor's own parameters.

## Engine DLLs

The engine DLLs (`procmaize_*/build/maize_c_api.dll`) are prebuilt for Windows x64. On another platform, rebuild them from the source in each folder; `build.bat` shows the flags.
