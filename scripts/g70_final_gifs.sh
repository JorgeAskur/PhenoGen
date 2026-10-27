#!/bin/sh
# G70 final run: real-vs-generated GIFs with the real plant held still, as scripts/g70_gifs_still.sh but on the final
# run's regrowth (data/g70_final/f4/gen_g70, seed 0) of the held-out plants (rep 4; default: all 20).
# Output: reports/deck_media/<plant>_real_vs_generated_G70final.gif (and _generated_growing_G70final.gif)
# usage: sh scripts/g70_final_gifs.sh [PLANT ...]
cd "$(dirname "$0")/.." || exit 1
G=data/g70_final/f4/gen_g70
PLANTS=${*:-$(ls $G | sed -n 's/_s0$//p')}
py=.venv/Scripts/python.exe
blender="C:/Program Files/Blender Foundation/Blender 5.0/blender.exe"
for P in $PLANTS; do
    if [ -f "reports/deck_media/${P}_real_vs_generated_G70final.gif" ]; then echo "$P: done"; continue; fi
    rm -rf "data/g62_gif/plants/${P}_s0" "data/g62_gif/frames/$P"
    $py scripts/g69_remesh.py "$G" data/g62_gif/plants "${P}_s0" < /dev/null \
    && "$blender" -b --factory-startup -P scripts/growth_gif_blender_photo.py -- "$(pwd)/data/g62_gif/plants/${P}_s0" \
           "$(pwd)/data/g62_gif/frames/$P" --textures "$(pwd)/data/textures" > "data/g62_gif/blender_$P.log" 2>&1 < /dev/null \
    && $py scripts/g70_photo_gif.py "$P" "data/g62_gif/frames/$P" "$G/${P}_s0" --suffix G70final < /dev/null \
    && echo "$P: ok" || echo "$P: FAILED"
done
