"""G47: path-traced (Blender Cycles) frames of the generated field growing.

    "C:/Program Files/Blender Foundation/Blender 5.0/blender.exe" -b --factory-startup -P scripts/g47_field_blender.py -- [--test DAY] [--samples N]

Scene: physical sky (sun + sky, light haze); ground a ridged soil grid (one hilled ridge per row, furrows
between, fine clods) with a procedural dry-soil material darker in the furrows and scattered pebbles; the
plants imported per plant and day from their textured meshes (data/g47_field/plants, layout.json) and set on
the ridge, leaves with the G47 colour and normal maps, light passing through the blade (translucency) and a
small per-plant colour difference; the camera moves slowly round the field corner (focal 32 mm, slight depth
of field). Frames go to data/g47_field/blender_frames/f_XXXX.png; each frame's 2-D positions of the row ends
go to labels.json for the overlay (scripts/g47_field_finish.py). Resumes: days whose frames exist are skipped.
"""
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector

ROOT = Path(__file__).resolve().parents[1]
FIELD = (Path(__import__("os").environ["G47_DATA"]) if __import__("os").environ.get("G47_DATA") else
         ROOT / "data" / ("g47_field" if __import__("os").environ.get("G47_FIT", "v3") == "v3"
                          else f"g47_field_{__import__('os').environ['G47_FIT']}"))
FRAMES = FIELD / "blender_frames"
ARGS = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
W, H = 1920, 1080
PER_DAY, HOLD = 7, 60
SAMPLES = int(ARGS[ARGS.index("--samples") + 1]) if "--samples" in ARGS else 128
TEST = ARGS[ARGS.index("--test") + 1] if "--test" in ARGS else None
SCALE = int(ARGS[ARGS.index("--percent") + 1]) if "--percent" in ARGS else 100
EXPOSURE = float(ARGS[ARGS.index("--exposure") + 1]) if "--exposure" in ARGS else -2.
NO_NORMAL = "--no-normal" in ARGS
RIDGE_H, RIDGE_W = .045, .38           # m: hilled row height and half-width of its crown
SUN_ELEVATION, SUN_ROTATION = 34., 205.   # deg; rotation puts the sun behind-left of the camera's path (backlit leaves)

LAYOUT = json.loads((FIELD / "layout.json").read_text())
PLANTS = LAYOUT["plants"]
ROW_GAP, NROWS, NCOLS, GAP = LAYOUT["row_gap_m"], LAYOUT["rows"], LAYOUT["cols"], LAYOUT["plant_gap_m"]
X0, X1 = -.7, (NCOLS - 1) * GAP + .7                     # field extent, Blender x (along rows)
Y0, Y1 = -((NROWS - 1) * ROW_GAP + .7), .7               # Blender y = -OBJ z (rows at y = -r * ROW_GAP)


# ---------------------------------------------------------------- ground

def ridge(x, y):
    """Hilled rows: a smooth crown at each row (y = -r * gap), furrows between, fading out beyond the field."""
    phase = np.mod(-y + ROW_GAP / 2, ROW_GAP) - ROW_GAP / 2           # distance to the nearest row line
    crown = np.clip(1 - (phase / RIDGE_W) ** 2, 0, 1) ** 1.5
    inside = np.clip(1 - np.maximum(np.maximum(X0 - x, x - X1), np.maximum(Y0 - y, y - Y1)) / .8, 0, 1)
    return RIDGE_H * crown * inside


def value_noise(x, y, cell, seed):
    """Smooth random noise (-1..1) on a randomly turned lattice of ``cell`` metres: no repeats, no axis lines."""
    r = np.random.default_rng(seed)
    a = r.random() * np.pi
    u = (np.cos(a) * x + np.sin(a) * y) / cell + r.random() * 100
    v = (-np.sin(a) * x + np.cos(a) * y) / cell + r.random() * 100
    i, j = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
    fu, fv = u - i, v - j
    fu, fv = fu * fu * (3 - 2 * fu), fv * fv * (3 - 2 * fv)
    def h(ii, jj):                      # hashed lattice values
        k = (ii * 73856093) ^ (jj * 19349663) ^ (seed * 83492791)
        return ((k * (k * k * 15731 + 789221) + 1376312589) & 0x7fffffff) / 0x3fffffff - 1.
    return (h(i, j) * (1 - fu) * (1 - fv) + h(i + 1, j) * fu * (1 - fv) + h(i, j + 1) * (1 - fu) * fv + h(i + 1, j + 1) * fu * fv)


def clods(x, y, seed=0):
    """Fractal soil roughness: broad unevenness down to fist-sized clods."""
    out = np.zeros_like(np.asarray(x, float))
    for k, (cell, amp) in enumerate([(2.5, .004), (.6, .003), (.18, .0025), (.06, .0016), (.025, .0008)]):
        out = out + amp * value_noise(x, y, cell, seed * 10 + k + 1)
    return out


PAD = 5.


def ground_height(x, y):
    edge = np.minimum(np.minimum(x - (X0 - PAD), (X1 + PAD) - x), np.minimum(y - (Y0 - PAD), (Y1 + PAD) - y))
    fade = np.clip(edge / 2.5, 0, 1)
    return ridge(x, y) + clods(x, y) * fade - .004 * (1 - fade)


def material_soil():
    m = bpy.data.materials.new("soil")
    m.use_nodes = True
    nt = m.node_tree
    n, l = nt.nodes, nt.links
    bsdf = n["Principled BSDF"]
    coord = n.new("ShaderNodeTexCoord")
    noise1 = n.new("ShaderNodeTexNoise"); noise1.inputs["Scale"].default_value = 2.5; noise1.inputs["Detail"].default_value = 6
    noise2 = n.new("ShaderNodeTexNoise"); noise2.inputs["Scale"].default_value = 40.; noise2.inputs["Detail"].default_value = 8
    vor = n.new("ShaderNodeTexVoronoi"); vor.inputs["Scale"].default_value = 70.
    for t in (noise1, noise2, vor):
        l.new(coord.outputs["Object"], t.inputs["Vector"])
    ramp = n.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (.06, .042, .028, 1)
    ramp.color_ramp.elements[1].color = (.16, .118, .08, 1)
    l.new(noise1.outputs["Fac"], ramp.inputs["Fac"])
    moist = n.new("ShaderNodeAttribute"); moist.attribute_name = "furrow"
    dark = n.new("ShaderNodeMix"); dark.data_type = "RGBA"; dark.blend_type = "MULTIPLY"
    dark.inputs["B"].default_value = (.55, .5, .47, 1)
    l.new(moist.outputs["Fac"], dark.inputs["Factor"]); l.new(ramp.outputs["Color"], dark.inputs["A"])
    fine = n.new("ShaderNodeMix"); fine.data_type = "RGBA"; fine.blend_type = "OVERLAY"; fine.inputs["Factor"].default_value = .35
    l.new(dark.outputs["Result"], fine.inputs["A"]); l.new(noise2.outputs["Color"], fine.inputs["B"])
    peb = n.new("ShaderNodeMapRange"); peb.inputs["From Min"].default_value = .06; peb.inputs["From Max"].default_value = .02
    l.new(vor.outputs["Distance"], peb.inputs["Value"])
    pebmix = n.new("ShaderNodeMix"); pebmix.data_type = "RGBA"; pebmix.inputs["B"].default_value = (.25, .23, .2, 1)
    l.new(peb.outputs["Result"], pebmix.inputs["Factor"]); l.new(fine.outputs["Result"], pebmix.inputs["A"])
    l.new(pebmix.outputs["Result"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = .96
    bump = n.new("ShaderNodeBump"); bump.inputs["Strength"].default_value = .45; bump.inputs["Distance"].default_value = .02
    add = n.new("ShaderNodeMath"); add.operation = "ADD"
    l.new(noise2.outputs["Fac"], add.inputs[0]); l.new(peb.outputs["Result"], add.inputs[1])
    l.new(add.outputs["Value"], bump.inputs["Height"]); l.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def simple_material(name, colour, roughness):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = colour
    b.inputs["Roughness"].default_value = roughness
    info = m.node_tree.nodes.new("ShaderNodeObjectInfo")      # each instance a little lighter or darker
    hsv = m.node_tree.nodes.new("ShaderNodeHueSaturation")
    mr = m.node_tree.nodes.new("ShaderNodeMapRange"); mr.inputs["To Min"].default_value = .7; mr.inputs["To Max"].default_value = 1.25
    hsv.inputs["Color"].default_value = colour
    m.node_tree.links.new(info.outputs["Random"], mr.inputs["Value"]); m.node_tree.links.new(mr.outputs["Result"], hsv.inputs["Value"])
    m.node_tree.links.new(hsv.outputs["Color"], b.inputs["Base Color"])
    return m


def scatter(ground):
    """Last season's residue (thin dry straw bits) and small stones over the field soil."""
    import bmesh
    hidden = bpy.data.collections.new("scatter_src"); bpy.context.scene.collection.children.link(hidden)
    hidden.hide_render = True; hidden.hide_viewport = True
    straw_m = simple_material("straw", (.32, .25, .15, 1), .8)
    stone_m = simple_material("stone", (.16, .145, .13, 1), .7)
    def obj(name, build, mat):
        me = bpy.data.meshes.new(name); bm = bmesh.new(); build(bm); bm.to_mesh(me); bm.free()
        o = bpy.data.objects.new(name, me); o.data.materials.append(mat); hidden.objects.link(o)
        for poly in me.polygons:
            poly.use_smooth = True
        return o
    straw = obj("straw", lambda bm: bmesh.ops.create_cone(bm, cap_ends=True, segments=6, radius1=.0035, radius2=.003, depth=.09), straw_m)
    stone = obj("stone", lambda bm: bmesh.ops.create_icosphere(bm, subdivisions=2, radius=.006), stone_m)
    stone.scale = (1., .8, .55)
    for name, src, count, size, rand in (("residue", straw, 5200, 1., .6), ("stones", stone, 9000, 1., .8)):
        mod = ground.modifiers.new(name, "PARTICLE_SYSTEM")
        ps = mod.particle_system
        st = ps.settings
        st.type = "HAIR"; st.use_advanced_hair = True; st.count = count; st.hair_length = 1.
        st.render_type = "OBJECT"; st.instance_object = src
        st.particle_size = size; st.size_random = rand
        st.use_rotations = True; st.rotation_mode = "NOR" if name == "stones" else "GLOB_X"
        st.rotation_factor_random = 1.; st.phase_factor_random = 2.
        ps.seed = 47 if name == "residue" else 48
        st.emit_from = "FACE"; st.use_emit_random = True; st.distribution = "RAND"


def material_far(soil):
    """The soil, giving way to dry grass and stubble beyond ~15 m (headlands and neighbouring land)."""
    m = soil.copy(); m.name = "far_ground"
    n, l = m.node_tree.nodes, m.node_tree.links
    bsdf = n["Principled BSDF"]
    soil_col = bsdf.inputs["Base Color"].links[0].from_socket
    coord = n.new("ShaderNodeTexCoord")
    dist = n.new("ShaderNodeVectorMath"); dist.operation = "LENGTH"
    sub = n.new("ShaderNodeVectorMath"); sub.operation = "SUBTRACT"; sub.inputs[1].default_value = ((X0 + X1) / 2, (Y0 + Y1) / 2, 0)
    l.new(coord.outputs["Object"], sub.inputs[0]); l.new(sub.outputs["Vector"], dist.inputs[0])
    ramp = n.new("ShaderNodeMapRange"); ramp.inputs["From Min"].default_value = 12.; ramp.inputs["From Max"].default_value = 30.
    l.new(dist.outputs["Value"], ramp.inputs["Value"])
    patch = n.new("ShaderNodeTexNoise"); patch.inputs["Scale"].default_value = .08; patch.inputs["Detail"].default_value = 4
    l.new(coord.outputs["Object"], patch.inputs["Vector"])
    grass = n.new("ShaderNodeValToRGB")
    grass.color_ramp.elements[0].color = (.105, .1, .04, 1)
    grass.color_ramp.elements[1].color = (.2, .17, .075, 1)
    l.new(patch.outputs["Fac"], grass.inputs["Fac"])
    mix = n.new("ShaderNodeMix"); mix.data_type = "RGBA"
    l.new(ramp.outputs["Result"], mix.inputs["Factor"]); l.new(soil_col, mix.inputs["A"]); l.new(grass.outputs["Color"], mix.inputs["B"])
    # the plain plane lacks the field grid's clods, stones and residue (their small shadows): rendered beside it,
    # it read ~20% brighter on screen (f_0013: 160/140/121 against 134/112/95), so its albedo is matched down
    match = n.new("ShaderNodeMix"); match.data_type = "RGBA"; match.blend_type = "MULTIPLY"; match.inputs["Factor"].default_value = 1.
    match.inputs["B"].default_value = (.67, .62, .59, 1)
    l.new(mix.outputs["Result"], match.inputs["A"]); l.new(match.outputs["Result"], bsdf.inputs["Base Color"])
    return m


def make_ground():
    soil = material_soil()
    pad = PAD
    xs = np.arange(X0 - pad, X1 + pad + 1e-9, .02)
    ys = np.arange(Y0 - pad, Y1 + pad + 1e-9, .02)
    gx, gy = np.meshgrid(xs, ys)
    gz = ground_height(gx, gy)
    nx, ny = len(xs), len(ys)
    verts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    idx = np.arange(nx * ny).reshape(ny, nx)
    quads = np.column_stack([idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, 1:].ravel(), idx[1:, :-1].ravel()])
    me = bpy.data.meshes.new("field_soil")
    me.vertices.add(len(verts)); me.vertices.foreach_set("co", verts.astype(np.float32).ravel())
    me.loops.add(quads.size); me.loops.foreach_set("vertex_index", quads.astype(np.int32).ravel())
    me.polygons.add(len(quads))
    me.polygons.foreach_set("loop_start", (np.arange(len(quads)) * 4).astype(np.int32))
    me.polygons.foreach_set("loop_total", np.full(len(quads), 4, np.int32))
    me.update(); me.validate()
    furrow = 1 - ridge(gx, gy).ravel() / RIDGE_H
    att = me.attributes.new("furrow", "FLOAT", "POINT"); att.data.foreach_set("value", furrow.astype(np.float32))
    me.shade_smooth() if hasattr(me, "shade_smooth") else None
    ob = bpy.data.objects.new("field_soil", me); ob.data.materials.append(soil)
    bpy.context.scene.collection.objects.link(ob)
    scatter(ob)
    bpy.ops.mesh.primitive_plane_add(size=400, location=(0, 0, -.0045))     # out to the horizon
    far = bpy.context.active_object; far.data.materials.append(material_far(soil))
    a = far.data.attributes.new("furrow", "FLOAT", "POINT")
    a.data.foreach_set("value", np.ones(len(far.data.vertices), np.float32))      # same tone as the inner furrows
    hole = far.modifiers.new("cut", "BOOLEAN")                                 # no z-fighting under the field
    cutter = bpy.data.objects.new("cutter", bpy.data.meshes.new("cutter"))
    bpy.context.scene.collection.objects.link(cutter)
    import bmesh
    bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1.); bm.to_mesh(cutter.data); bm.free()
    cutter.scale = (X1 - X0 + 2 * pad - .1, Y1 - Y0 + 2 * pad - .1, 1.); cutter.location = ((X0 + X1) / 2, (Y0 + Y1) / 2, 0)
    hole.object = cutter; hole.operation = "DIFFERENCE"
    cutter.hide_render = True; cutter.hide_viewport = True


# ---------------------------------------------------------------- plants

def image(name, colour=True):
    im = bpy.data.images.load(str(FIELD / "textures" / name), check_existing=True)
    im.colorspace_settings.name = "sRGB" if colour else "Non-Color"
    return im


def material_plant(name, albedo, normal, translucent, roughness, normal_strength):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    n, l = nt.nodes, nt.links
    out = n["Material Output"]
    bsdf = n["Principled BSDF"]
    uv = n.new("ShaderNodeUVMap")
    tex = n.new("ShaderNodeTexImage"); tex.image = image(albedo); tex.interpolation = "Cubic"
    l.new(uv.outputs["UV"], tex.inputs["Vector"])
    info = n.new("ShaderNodeObjectInfo")
    hsv = n.new("ShaderNodeHueSaturation")
    for inp, lo, hi in (("Hue", .485, .515), ("Saturation", .9, 1.1), ("Value", .86, 1.1)):
        mr = n.new("ShaderNodeMapRange"); mr.inputs["To Min"].default_value = lo; mr.inputs["To Max"].default_value = hi
        if inp != "Hue":
            sep = n.new("ShaderNodeMath"); sep.operation = "FRACT"
            mul = n.new("ShaderNodeMath"); mul.operation = "MULTIPLY"; mul.inputs[1].default_value = 7.31 if inp == "Saturation" else 13.7
            l.new(info.outputs["Random"], mul.inputs[0]); l.new(mul.outputs["Value"], sep.inputs[0]); l.new(sep.outputs["Value"], mr.inputs["Value"])
        else:
            l.new(info.outputs["Random"], mr.inputs["Value"])
        l.new(mr.outputs["Result"], hsv.inputs[inp])
    l.new(tex.outputs["Color"], hsv.inputs["Color"])
    l.new(hsv.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = roughness
    nmt = n.new("ShaderNodeTexImage"); nmt.image = image(normal, colour=False)
    l.new(uv.outputs["UV"], nmt.inputs["Vector"])
    nm = n.new("ShaderNodeNormalMap"); nm.inputs["Strength"].default_value = normal_strength
    l.new(nmt.outputs["Color"], nm.inputs["Color"])
    if not NO_NORMAL:
        l.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    if translucent:
        tr = n.new("ShaderNodeBsdfTranslucent")
        tint = n.new("ShaderNodeMix"); tint.data_type = "RGBA"; tint.blend_type = "MULTIPLY"; tint.inputs["Factor"].default_value = 1.
        tint.inputs["B"].default_value = (1.05, 1.15, .55, 1)
        l.new(hsv.outputs["Color"], tint.inputs["A"]); l.new(tint.outputs["Result"], tr.inputs["Color"])
        if not NO_NORMAL:
            l.new(nm.outputs["Normal"], tr.inputs["Normal"])
        mix = n.new("ShaderNodeMixShader"); mix.inputs["Fac"].default_value = translucent
        l.new(bsdf.outputs["BSDF"], mix.inputs[1]); l.new(tr.outputs["BSDF"], mix.inputs[2])
        l.new(mix.outputs["Shader"], out.inputs["Surface"])
    return m


LEAF = STEM = None
PLANT_COLL = None


def clear_plants():
    for ob in list(PLANT_COLL.objects):
        me = ob.data
        bpy.data.objects.remove(ob, do_unlink=True)
        if me and me.users == 0:
            bpy.data.meshes.remove(me)
    for m in list(bpy.data.materials):
        if m.users == 0 and not m.use_fake_user:
            bpy.data.materials.remove(m)


def load_plants(day: str):
    clear_plants()
    for p in PLANTS:
        d = min(float(day[4:]), p.get("last_day", LAYOUT["span_days"]))      # held at its last pre-tassel day
        f = FIELD / "plants" / p["folder"] / f"day_{d:05.1f}" / "plant.obj"
        if not f.exists():
            continue
        before = set(bpy.data.objects)
        bpy.ops.wm.obj_import(filepath=str(f), forward_axis="NEGATIVE_Z", up_axis="Y", use_split_objects=False,
                              use_split_groups=False, import_vertex_groups=False)
        for ob in set(bpy.data.objects) - before:
            for coll in list(ob.users_collection):
                coll.objects.unlink(ob)
            PLANT_COLL.objects.link(ob)
            for slot in ob.material_slots:
                slot.material = LEAF if slot.material and slot.material.name.startswith("leaf") else STEM
            x, y = p["x"], -p["z"]
            # the importer's y-up -> z-up turn is the object's rotation: keep it, then turn about the stem, then place
            conv = ob.matrix_world.copy()
            ob.matrix_world = (Matrix.Translation((x, y, float(ground_height(np.array(x), np.array(y))) - .01))
                               @ Matrix.Rotation(math.radians(-p["turn_deg"]), 4, "Z") @ conv)
            for poly in ob.data.polygons:
                poly.use_smooth = True


# ---------------------------------------------------------------- scene

def setup():
    global LEAF, STEM, PLANT_COLL
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = kind
            prefs.get_devices()
            gpus = [d for d in prefs.devices if d.type == kind]
            if gpus:
                for d in prefs.devices:
                    d.use = d.type == kind
                break
        except TypeError:
            continue
    sc.cycles.device = "GPU"
    sc.cycles.samples = SAMPLES
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.adaptive_threshold = .015
    sc.cycles.use_denoising = True
    try:
        sc.cycles.denoiser = "OPTIX"
    except TypeError:
        pass
    sc.cycles.max_bounces, sc.cycles.diffuse_bounces, sc.cycles.glossy_bounces = 8, 4, 3
    sc.cycles.transmission_bounces = 6
    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = W, H, SCALE
    sc.render.image_settings.file_format = "PNG"
    sc.view_settings.view_transform = "AgX"
    for look in ("AgX - Medium High Contrast", "AgX - Base Contrast", "Medium High Contrast"):
        try:
            sc.view_settings.look = look
            break
        except TypeError:
            continue
    sc.view_settings.exposure = EXPOSURE
    world = bpy.data.worlds.new("sky"); sc.world = world; world.use_nodes = True
    nt = world.node_tree
    sky = nt.nodes.new("ShaderNodeTexSky")
    kinds = [i.identifier for i in sky.bl_rna.properties["sky_type"].enum_items]
    sky.sky_type = next((k for k in ("MULTIPLE_SCATTERING", "NISHITA", "SINGLE_SCATTERING") if k in kinds), kinds[0])
    for attr, val in (("sun_elevation", math.radians(SUN_ELEVATION)), ("sun_rotation", math.radians(SUN_ROTATION)),
                      ("air_density", 1.), ("dust_density", 2.2), ("ozone_density", 1.), ("sun_size", math.radians(.545)),
                      ("sun_intensity", 1.)):
        if hasattr(sky, attr):
            setattr(sky, attr, val)
    bg = nt.nodes["Background"]; bg.inputs["Strength"].default_value = .35
    nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
    LEAF = material_plant("leaf_field", "maize_leaf.png", "maize_leaf_normal.png", .32, .42, .7)
    STEM = material_plant("stem_field", "maize_stem_texture.png", "maize_stem_normal.png", .12, .5, .5)
    LEAF.use_fake_user = STEM.use_fake_user = True          # kept when imported materials are cleared
    PLANT_COLL = bpy.data.collections.new("plants"); sc.collection.children.link(PLANT_COLL)
    make_ground()
    cam = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    sc.collection.objects.link(cam); sc.camera = cam
    cam.data.lens = 32.
    cam.data.dof.use_dof = True
    cam.data.dof.aperture_fstop = 6.
    return cam


def camera_at(cam, k: int, total: int):
    """The same path as the quick render (g47_field_render.camera), in Blender axes (y = -OBJ z, z up)."""
    cx, cz = (NCOLS - 1) * GAP / 2, (NROWS - 1) * ROW_GAP / 2
    t = k / max(total - 1, 1)
    az = math.radians(-145 + 60 * t)
    el = math.radians(17 - 6 * t)
    dist = 8.2 - 1.8 * t
    fy = .55 + .35 * t
    pos = (cx + dist * math.cos(el) * math.cos(az), fy + dist * math.sin(el), cz + dist * math.cos(el) * math.sin(az))
    focus = Vector((cx, -cz, fy - .15))
    cam.location = Vector((pos[0], -pos[2], pos[1]))
    cam.rotation_euler = (focus - cam.location).to_track_quat("-Z", "Y").to_euler()
    cam.data.dof.focus_distance = (focus - cam.location).length


def label_points():
    return [(r, Vector((X0 - .05, -r * ROW_GAP, .05))) for r in range(NROWS)]


def main():
    cam = setup()
    sc = bpy.context.scene
    days = [f"day_{d:05.1f}" for d in range(LAYOUT["span_days"] + 1)]
    if TEST:
        days = [TEST]
    FRAMES.mkdir(parents=True, exist_ok=True)
    total = len(days) * PER_DAY + HOLD
    labels_path = FIELD / "labels.json"
    labels = json.loads(labels_path.read_text()) if labels_path.exists() and not TEST else {}
    k = 0
    for i, day in enumerate(days):
        n = PER_DAY + (HOLD if i == len(days) - 1 else 0)
        names = [FRAMES / f"f_{k + j:04d}.png" for j in range(n)] if not TEST else [FIELD / f"blender_test_{day}.png"]
        if not TEST and all(f.exists() for f in names):
            k += n
            continue
        load_plants(day)
        for j, f in enumerate(names):
            camera_at(cam, k, total)
            bpy.context.view_layer.update()
            labels[str(k)] = {"day": float(day[4:]), "rows": [[r, *world_to_camera_view(sc, cam, p)[:2]] for r, p in label_points()]}
            if TEST or not f.exists():
                sc.render.filepath = str(f)
                bpy.ops.render.render(write_still=True)
            k += 1
            print(f"{day} frame {k}/{total}", flush=True)
        if not TEST:
            labels_path.write_text(json.dumps(labels))


main()
