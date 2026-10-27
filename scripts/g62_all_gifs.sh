#!/bin/sh
# G62 real-vs-generated GIFs, generated plant composited into the facility cabinet: fold R's held-out plants, seed 0.
# usage: sh scripts/g62_all_gifs.sh [FOLD] [METHOD]   (output: reports/deck_media/<plant>_real_vs_generated_<METHOD in capitals>.gif)
cd "$(dirname "$0")/.." || exit 1
R=${1:-1}
M=${2:-g62}
py=.venv/Scripts/python.exe
REMESH=scripts/g47_remesh.py
[ "$M" = g68 ] && REMESH=scripts/g68_remesh.py     # G68 leaves stop turning at vertical: the hang engine's render copy
[ "$M" = g69 ] && REMESH=scripts/g69_remesh.py     # G69 arcs, no-lift breaks, edge waves: the arc engine's render copy
[ "$M" = g70 ] && REMESH=scripts/g69_remesh.py     # G70 photo-shaped leaves: the same arc engine
[ "$M" = g71 ] && REMESH=scripts/g69_remesh.py     # G71 = G70 + breaks: the same arc engine
blender="C:/Program Files/Blender Foundation/Blender 5.0/blender.exe"
for d in data/g56_dev/f$R/gen_$M/*_s0; do
    P=$(basename "$d" _s0)
    rm -rf "data/g62_gif/plants/${P}_s0" "data/g62_gif/frames/$P"
    $py $REMESH "data/g56_dev/f$R/gen_$M" data/g62_gif/plants "${P}_s0" \
    && "$blender" -b --factory-startup -P scripts/growth_gif_blender_photo.py -- "$(pwd)/data/g62_gif/plants/${P}_s0" \
           "$(pwd)/data/g62_gif/frames/$P" --textures "$(pwd)/data/textures" > "data/g62_gif/blender_$P.log" 2>&1 \
    && $py scripts/g62_photo_gif.py "$P" "data/g62_gif/frames/$P" "$d" --suffix "$(echo "$M" | tr a-z A-Z)" \
    && echo "$P: ok" || echo "$P: FAILED"
done
