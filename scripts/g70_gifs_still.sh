#!/bin/sh
# G70 real-vs-generated GIFs with the real plant held still (scripts/g70_photo_gif.py): fold R, seed 0, the plants named
# (default: fold 1's B73, Mo17, R227, CML247, HP301). Output: reports/deck_media/<plant>_real_vs_generated_G70.gif
# usage: sh scripts/g70_gifs_still.sh [FOLD] [PLANT ...]
cd "$(dirname "$0")/.." || exit 1
R=${1:-1}; [ $# -gt 0 ] && shift
PLANTS=${*:-"85-480-B73-1 85-483-Mo17-1 85-484-R227-1 85-485-CML247-1 85-496-HP301-1"}
py=.venv/Scripts/python.exe
blender="C:/Program Files/Blender Foundation/Blender 5.0/blender.exe"
for P in $PLANTS; do
    d=data/g56_dev/f$R/gen_g70/${P}_s0
    rm -rf "data/g62_gif/plants/${P}_s0" "data/g62_gif/frames/$P"
    $py scripts/g69_remesh.py "data/g56_dev/f$R/gen_g70" data/g62_gif/plants "${P}_s0" \
    && "$blender" -b --factory-startup -P scripts/growth_gif_blender_photo.py -- "$(pwd)/data/g62_gif/plants/${P}_s0" \
           "$(pwd)/data/g62_gif/frames/$P" --textures "$(pwd)/data/textures" > "data/g62_gif/blender_$P.log" 2>&1 \
    && $py scripts/g70_photo_gif.py "$P" "data/g62_gif/frames/$P" "$d" --suffix G70 \
    && echo "$P: ok" || echo "$P: FAILED"
done
