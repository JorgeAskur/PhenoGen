"""Path-traced (Blender Cycles) frames of one generated plant growing, staged like the phenotyping facility's
side camera: a white pot on a dark stand, a bright white backdrop, portrait framing with the pot near the bottom.

    "C:/Program Files/Blender Foundation/Blender 5.0/blender.exe" -b --factory-startup -P scripts/growth_gif_blender.py -- \
        PLANT_DIR FRAMES_DIR [--textures DIR] [--samples 64] [--width 780] [--test DAY]

PLANT_DIR holds day_*/plant.obj meshed by scripts/g47_remesh.py (render engine, materials set, normals fixed).
The plant is turned so its leaf plane faces the camera (the leaf plane of its last day). Frames: FRAMES_DIR/f_XXX.png.
"""
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

ARGS = sys.argv[sys.argv.index("--") + 1:]
PLANT, FRAMES = Path(ARGS[0]).resolve(), Path(ARGS[1]).resolve()     # absolute: Blender resolves a relative render path elsewhere
opt = lambda k, d: ARGS[ARGS.index(k) + 1] if k in ARGS else d
TEXTURES = Path(opt("--textures", str(Path(__file__).resolve().parents[1] / "data" / "textures")))
SAMPLES, WIDTH, TEST = int(opt("--samples", "64")), int(opt("--width", "780")), opt("--test", None)
HEIGHT = round(WIDTH * 1.5)                     # the facility images are 4384 x 6576 (2:3)
POT_R, POT_H, STAND_H = .105, .23, .17          # m; the soil sits 1.5 cm below the pot rim, the stem base at z = 0
TOP, BOTTOM = 2.30, -.45                        # m: what the frame shows (pot rim about 84% down, as in the photos)
OFFSET = float(opt("--offset", "35"))           # deg off square: flat blades seen exactly across the view are edge-on


def material(name, colour, roughness=.6, texture=None, normal=None, translucent=0.):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    n, l = m.node_tree.nodes, m.node_tree.links
    b = n["Principled BSDF"]
    b.inputs["Roughness"].default_value = roughness
    b.inputs["Base Color"].default_value = colour
    if texture:
        uv = n.new("ShaderNodeUVMap")
        t = n.new("ShaderNodeTexImage"); t.image = bpy.data.images.load(str(TEXTURES / texture)); t.interpolation = "Cubic"
        l.new(uv.outputs["UV"], t.inputs["Vector"]); l.new(t.outputs["Color"], b.inputs["Base Color"])
        if normal:
            nt = n.new("ShaderNodeTexImage"); nt.image = bpy.data.images.load(str(TEXTURES / normal))
            nt.image.colorspace_settings.name = "Non-Color"
            nm = n.new("ShaderNodeNormalMap"); nm.inputs["Strength"].default_value = .6
            l.new(uv.outputs["UV"], nt.inputs["Vector"]); l.new(nt.outputs["Color"], nm.inputs["Color"]); l.new(nm.outputs["Normal"], b.inputs["Normal"])
        if translucent:
            tr = n.new("ShaderNodeBsdfTranslucent"); l.new(t.outputs["Color"], tr.inputs["Color"])
            mix = n.new("ShaderNodeMixShader"); mix.inputs["Fac"].default_value = translucent
            l.new(b.outputs["BSDF"], mix.inputs[1]); l.new(tr.outputs["BSDF"], mix.inputs[2])
            l.new(mix.outputs["Shader"], n["Material Output"].inputs["Surface"])
    return m


def setup():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = kind
            prefs.get_devices()
            if any(d.type == kind for d in prefs.devices):
                for d in prefs.devices:
                    d.use = d.type == kind
                break
        except TypeError:
            continue
    sc.cycles.device = "GPU"
    sc.cycles.samples = SAMPLES
    sc.cycles.use_denoising = True
    sc.render.resolution_x, sc.render.resolution_y = WIDTH, HEIGHT
    sc.view_settings.view_transform = "Standard"
    # the cabinet: a bright, slightly cool backdrop lighting the plant from all round, plus a soft front light
    world = bpy.data.worlds.new("cabinet"); sc.world = world; world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (.86, .88, .96, 1)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = .45
    bpy.ops.object.light_add(type="AREA", location=(0, -3.2, 1.6))
    key = bpy.context.active_object; key.data.energy = 160; key.data.size = 3.
    # the cabinet's back wall: a lit white panel behind the plant (it is what the camera sees around the plant)
    bpy.ops.mesh.primitive_plane_add(size=1, location=(0, 1.2, (TOP + BOTTOM) / 2), rotation=(math.radians(90), 0, 0))
    wall = bpy.context.active_object; wall.scale = (6, 4, 1)
    wm = bpy.data.materials.new("wall"); wm.use_nodes = True
    wn = wm.node_tree.nodes; wn.remove(wn["Principled BSDF"])
    em = wn.new("ShaderNodeEmission"); em.inputs["Color"].default_value = (.89, .9, .97, 1); em.inputs["Strength"].default_value = 1.
    wm.node_tree.links.new(em.outputs["Emission"], wn["Material Output"].inputs["Surface"])
    wall.data.materials.append(wm)
    key.rotation_euler = (Vector((0, 0, .9)) - key.location).to_track_quat("-Z", "Y").to_euler()
    # pot, soil, stand, floor
    bpy.ops.mesh.primitive_cylinder_add(radius=POT_R, depth=POT_H, vertices=96, location=(0, 0, -POT_H / 2))
    pot = bpy.context.active_object; pot.data.materials.append(material("pot", (.8, .8, .78, 1), .35))
    bpy.ops.object.shade_smooth()
    bpy.ops.mesh.primitive_cylinder_add(radius=POT_R - .006, depth=.01, vertices=96, location=(0, 0, -.015))
    bpy.context.active_object.data.materials.append(material("soil", (.07, .05, .035, 1), .95))
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, -POT_H - STAND_H / 2))
    stand = bpy.context.active_object; stand.scale = (.16, .16, STAND_H)
    stand.data.materials.append(material("stand", (.03, .03, .035, 1), .5))
    bpy.ops.mesh.primitive_plane_add(size=1, location=(0, .2, -POT_H - STAND_H))
    floor = bpy.context.active_object; floor.scale = (6, 2, 1)
    floor.data.materials.append(material("floor", (.55, .56, .6, 1), .3))
    # camera: level, at mid height, framing BOTTOM..TOP
    cam = bpy.data.objects.new("camera", bpy.data.cameras.new("camera")); sc.collection.objects.link(cam); sc.camera = cam
    dist, mid = 5., (TOP + BOTTOM) / 2
    cam.location = (0, -dist, mid); cam.rotation_euler = (math.radians(90), 0, 0)
    cam.data.sensor_fit = "VERTICAL"; cam.data.sensor_height = 24.
    cam.data.lens = 12. / ((TOP - BOTTOM) / 2 / dist)
    leaf = material("leaf", (.2, .4, .15, 1), .45, "maize_leaf.png", "maize_leaf_normal.png", .25)
    stem = material("stem", (.3, .45, .2, 1), .5, "maize_stem_texture.png", "maize_stem_normal.png", .1)
    for m in (leaf, stem):
        m.use_fake_user = True
    coll = bpy.data.collections.new("plant"); sc.collection.children.link(coll)
    return sc, leaf, stem, coll


def facing_turn(days) -> float:
    """Turn (deg) about the stem that puts the last day's leaf plane across the camera's view."""
    leaves = list(ET.parse(days[-1] / "plant.xml").getroot().iter("leaf"))
    a = np.radians([float(l.get("leafAzimuthDeg")) for l in leaves])
    plane = np.degrees(np.angle(np.mean(np.exp(2j * a))) / 2)
    return plane + OFFSET                           # OBJ azimuth a -> Blender angle -a: turn by +plane to reach x


def load(day: Path, coll, leaf, stem, turn: float):
    for ob in list(coll.objects):
        me = ob.data; bpy.data.objects.remove(ob, do_unlink=True)
        if me and me.users == 0:
            bpy.data.meshes.remove(me)
    before = set(bpy.data.objects)
    bpy.ops.wm.obj_import(filepath=str(day / "plant.obj"), forward_axis="NEGATIVE_Z", up_axis="Y",
                          use_split_objects=False, use_split_groups=False)
    for ob in set(bpy.data.objects) - before:
        for c in list(ob.users_collection):
            c.objects.unlink(ob)
        coll.objects.link(ob)
        for slot in ob.material_slots:
            slot.material = leaf if slot.material and slot.material.name.startswith("leaf") else stem
        ob.matrix_world = Matrix.Rotation(math.radians(turn), 4, "Z") @ ob.matrix_world
        for p in ob.data.polygons:
            p.use_smooth = True


def main():
    sc, leaf, stem, coll = setup()
    days = sorted(PLANT.glob("day_*"))
    turn = facing_turn(days)
    FRAMES.mkdir(parents=True, exist_ok=True)
    for k, d in enumerate(days):
        if TEST and d.name != TEST:
            continue
        f = FRAMES / f"f_{k:03d}.png"
        if f.exists() and not TEST:
            continue
        load(d, coll, leaf, stem, turn)
        sc.render.filepath = str(f)
        bpy.ops.render.render(write_still=True)
        print(f"{d.name} -> {f}", flush=True)


main()
