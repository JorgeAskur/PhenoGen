#!/bin/sh
# G70 final run: GIFs of NEW plants (data/g70_final/baselines/new/ours/<G>_<k>, scripts/g70_final_baselines.py), rendered
# in the facility cabinet of the real seedling each grew from, on that seedling's scan days.
# Output: reports/deck_media/<seedling>_generated_growing_G70new_<G>_<k>.gif
# usage: sh scripts/g70_final_newgifs.sh NEW:SEEDLING ...      e.g. B73_00:85-480-B73-1
cd "$(dirname "$0")/.." || exit 1
N=data/g70_final/baselines/new/ours
py=.venv/Scripts/python.exe
blender="C:/Program Files/Blender Foundation/Blender 5.0/blender.exe"
for J in "$@"; do
    P=${J%%:*}; S=${J#*:}
    if [ -f "reports/deck_media/${S}_generated_growing_G70new_$P.gif" ]; then echo "$P: done"; continue; fi
    rm -rf "data/g62_gif/plants/new_$P" "data/g62_gif/frames/new_$P" "data/g62_gif/plants/$P"
    $py scripts/g69_remesh.py "$N" data/g62_gif/plants "$P" < /dev/null \
    && mv "data/g62_gif/plants/$P" "data/g62_gif/plants/new_$P" \
    && "$blender" -b --factory-startup -P scripts/growth_gif_blender_photo.py -- "$(pwd)/data/g62_gif/plants/new_$P" \
           "$(pwd)/data/g62_gif/frames/new_$P" --textures "$(pwd)/data/textures" > "data/g62_gif/blender_new_$P.log" 2>&1 < /dev/null \
    && $py scripts/g70_photo_gif.py "$S" "data/g62_gif/frames/new_$P" "$N/$P" --suffix "G70new_$P" --label "New plant" < /dev/null \
    && echo "$P: ok" || echo "$P: FAILED"
done
