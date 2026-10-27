"""G47: re-mesh the generated field's plants for release and rendering: leaves attached at their nodes, the stem
continuing below the soil, and finer leaf meshes.

The frozen engine (procmaize/) starts each leaf's sheath max(1.5 collar radii, 4% of the leaf) below its node and
wraps it up to the node, so the lowest leaf (node ~1 cm above the soil on every seedling) hung below the stem's
base and the youngest leaf's sheath sat below the stem tip. The render build (procmaize_render/, the same source
with the sheath starting at the node) fixes that; each descriptor's stem base is also moved BELOW m under the soil
so the lowest sheath has stem to wrap (hidden by the soil in a render). Mesh density: DENSITY_V rows per metre of
leaf length and DENSITY_U columns per metre of width (frozen engine 200 / 200: a 6 cm leaf had 12 columns).

Only the meshes change (plant.obj; plant.xml stays the generator's). The benchmark keeps the frozen engine, the
one NeuroSymRec fits with, so synthetic scans and reconstructions stay consistent.

    python scripts/g47_remesh.py SRC_PLANTS DST_PLANTS [PLANT_GLOB]
        e.g. "data/g47_field_g48/Growing Plants/plants" "D:/Generated maize field/plants"
Each day folder's plant.xml, tracks.json and (textured) maize.mtl are copied to DST and plant.obj is meshed there
(SRC == DST re-meshes in place). Materials and leaf normals are set as g47_field.fix_obj does. Resumes: a mesh
already marked as re-meshed is skipped.
"""
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import g47_field as gf  # noqa: E402

RENDER_DLL = ROOT / "procmaize_render" / "build" / "maize_c_api.dll"
DENSITY_V, DENSITY_U, STEM_SCALE = 250., 450., .15
BELOW = .05
MARK = "# g47 remesh: render engine (sheath at node), stem below soil, density 250/450"


def engine():
    from phenoparse.maize_api import _load
    m = _load()(str(RENDER_DLL))
    m.set_global_settings(DENSITY_V, DENSITY_U, STEM_SCALE, 0, 0.)
    return m


def remesh(src: Path, dst: Path, maize) -> bool:
    import shutil
    obj = dst / "plant.obj"
    if obj.exists() and MARK in open(obj).readline():
        return False
    dst.mkdir(parents=True, exist_ok=True)
    mtl = (src / "maize.mtl").read_text()               # the textured material file (save_obj writes a plain one)
    if src != dst:
        for name in ("plant.xml", "tracks.json"):
            shutil.copy(src / name, dst / name)
    tree = ET.parse(src / "plant.xml")
    ctrl = tree.getroot().find("Tiller").find("stemCtrl")
    if ctrl is not None:
        ctrl.set("p0y", f"{min(float(ctrl.get('p0y')), -BELOW):.8f}")
    tmp = dst / "_render.xml"
    tree.write(tmp)
    maize.load_xml(str(tmp))
    maize.rebuild()
    maize.save_obj(str(obj))
    tmp.unlink()
    (dst / "maize.mtl").write_text(mtl)
    gf.fix_obj(obj)                                     # usemtl per part, leaf normals turned the right way
    text = obj.read_text()
    obj.write_text(f"{MARK}\n{text}")
    return True


def main() -> None:
    src_root, dst_root = Path(sys.argv[1]), Path(sys.argv[2])
    pattern = sys.argv[3] if len(sys.argv) > 3 else "*"
    maize = engine()
    n = 0
    for src in sorted(src_root.glob(f"{pattern}/day_*")):
        n += remesh(src, dst_root / src.parent.name / src.name, maize)
    print(f"re-meshed {n} plant-days -> {dst_root}")


if __name__ == "__main__":
    main()
