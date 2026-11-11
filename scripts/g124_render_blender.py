"""G124: render sample plants' textured meshes (PFT_*_mesh.obj + maize.mtl + textures/) from each plant's own dataset
camera (_camera_pose.json, OpenGL convention in the OBJ's y-up frame), square, +-HALF deg, transparent background.
Materials as the figure renders (scripts/growth_gif_blender_photo.py): textured, normal-mapped, slightly translucent
leaves. Output SAMPLE_DIR/render/<name>.png.

    blender -b --factory-startup -P scripts/g124_render_blender.py -- SAMPLE_DIR [--size 900] [--samples 64] [--half 22]
"""
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

ARGS = sys.argv[sys.argv.index("--") + 1:]
SRC = Path(ARGS[0]).resolve()
opt = lambda k, d: ARGS[ARGS.index(k) + 1] if k in ARGS else d
SIZE, SAMPLES, HALF = int(opt("--size", "900")), int(opt("--samples", "64")), float(opt("--half", "22"))
TEX = SRC / "textures"
OBJ_TO_BLENDER = Matrix(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))   # importer: -Z forward, Y up


def material(name, texture, normal, roughness, translucent):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    n, l = m.node_tree.nodes, m.node_tree.links
    b = n["Principled BSDF"]
    b.inputs["Roughness"].default_value = roughness
    uv = n.new("ShaderNodeUVMap")
    t = n.new("ShaderNodeTexImage")
    t.image = bpy.data.images.load(str(TEX / texture))
    t.interpolation = "Cubic"
    l.new(uv.outputs["UV"], t.inputs["Vector"])
    l.new(t.outputs["Color"], b.inputs["Base Color"])
    nt = n.new("ShaderNodeTexImage")
    nt.image = bpy.data.images.load(str(TEX / normal))
    nt.image.colorspace_settings.name = "Non-Color"
    nm = n.new("ShaderNodeNormalMap")
    nm.inputs["Strength"].default_value = .6
    l.new(uv.outputs["UV"], nt.inputs["Vector"])
    l.new(nt.outputs["Color"], nm.inputs["Color"])
    l.new(nm.outputs["Normal"], b.inputs["Normal"])
    if translucent:
        tr = n.new("ShaderNodeBsdfTranslucent")
        l.new(t.outputs["Color"], tr.inputs["Color"])
        mix = n.new("ShaderNodeMixShader")
        mix.inputs["Fac"].default_value = translucent
        l.new(b.outputs["BSDF"], mix.inputs[1])
        l.new(tr.outputs["BSDF"], mix.inputs[2])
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
    sc.render.resolution_x = sc.render.resolution_y = SIZE
    sc.view_settings.view_transform = "Standard"
    sc.render.film_transparent = True
    sc.render.image_settings.color_mode = "RGBA"
    world = bpy.data.worlds.new("sky")
    sc.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (.82, .86, .95, 1)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = .7
    bpy.ops.object.light_add(type="SUN")
    sun = bpy.context.active_object
    sun.data.energy = 3.2
    sun.data.angle = math.radians(3)
    cam = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    sc.collection.objects.link(cam)
    sc.camera = cam
    cam.data.sensor_fit = "AUTO"
    cam.data.angle = math.radians(2 * HALF)
    cam.data.clip_start = .01
    mats = {"leaf": material("leaf", "maize_leaf.png", "maize_leaf_normal.png", .45, .25),
            "stem": material("stem", "maize_stem_texture.png", "maize_stem_normal.png", .5, .1),
            "tassel": material("tassel", "maize_tassel.png", "maize_tassel_normal.png", .6, .1)}
    for m in mats.values():
        m.use_fake_user = True
    coll = bpy.data.collections.new("plant")
    sc.collection.children.link(coll)
    return sc, cam, sun, mats, coll


def main():
    sc, cam, sun, mats, coll = setup()
    out = SRC / "render"
    out.mkdir(exist_ok=True)
    for mesh in sorted(SRC.glob("PFT_*_mesh.obj")):
        name = mesh.name[:-len("_mesh.obj")]
        for ob in list(coll.objects):
            bpy.data.objects.remove(ob, do_unlink=True)
        before = set(bpy.data.objects)
        bpy.ops.wm.obj_import(filepath=str(mesh), forward_axis="NEGATIVE_Z", up_axis="Y")
        for ob in set(bpy.data.objects) - before:
            for c in list(ob.users_collection):
                c.objects.unlink(ob)
            coll.objects.link(ob)
            for slot in ob.material_slots:
                key = slot.material.name.split(".")[0] if slot.material else "leaf"
                slot.material = mats.get(key, mats["leaf"])
            for p in ob.data.polygons:
                p.use_smooth = True
        c2w = json.loads((SRC / f"{name}_camera_pose.json").read_text())["cameraToWorld"]
        cam.matrix_world = OBJ_TO_BLENDER @ Matrix([c2w[0:4], c2w[4:8], c2w[8:12], c2w[12:16]])
        fwd = cam.matrix_world.to_3x3() @ Vector((0, 0, -1))
        sun_dir = (fwd + Vector((0, 0, -1.2))).normalized()               # from behind the camera, above
        sun.rotation_euler = sun_dir.to_track_quat("-Z", "Y").to_euler()
        sc.render.filepath = str(out / f"{name}.png")
        bpy.ops.render.render(write_still=True)
        print("rendered", name, flush=True)


main()
