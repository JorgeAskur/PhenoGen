"""G22: a PhenoFrame descriptor as the starting state (axiom) of the collaborator's L-system
growth model (EvoEngine ``MaizeGrowthModel``, handoff of 2026-10-15).

The growth model starts from a reconstructed plant and grows it on: new internodes and
leaves from the apex, observed organs expanding, aging. Its fitted axioms were made from
the earlier skeleton-based descriptors with the collaborator's own exporter, which is not
part of the handoff. This writes the same ``evoengine.maize.lsystem_descriptor.v1`` file
from a PhenoFrame descriptor (``plant.xml``) and the mesh our engine made of it
(``plant.obj``), so measured and grown plants share one reconstruction.

What comes from where:
- ``axiom``: one organ per stem/leaf of our mesh, exact positions, normals, UVs and
  triangles; centerlines from the mesh (a leaf is meshed in rows across its width; the
  middle of each row lies on its midrib); attachments where the engine puts them
  (leaf k on stem control point k+1).
- ``source_xml``/``effective_xml``: the descriptor's exact bytes (our engine evaluates it
  as written).
- ``traits``: the two values the growth model reads, stem diameter and each leaf's
  internode increment, plus the descriptor's raw attributes.
- ``development``/``environment``/``morphology``: copied from a template axiom of the
  handoff and then replaced by binding a genotype profile
  (``Scripts/maize/native_profile_binding.py``); the axis block is rebuilt for this plant.

usage:
    python -m phenoparse.g22_growth_axiom SCAN_DIR OUT.maizelsdescriptor [--plant ID] [--when ISO]
"""
from __future__ import annotations

import argparse
import base64
import copy
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

HANDOFF = Path(r"C:\Users\csuser\Documents\maize-lsystem-growth\maize-lsystem-growth-2026-10-15")
TEMPLATE = HANDOFF / "Resources/MaizeProject/growth_share/axioms/85-493-B104-1.maizelsdescriptor"
CENTERLINE_POINTS = 101



def read_obj(path: Path) -> dict[str, dict]:
    """Groups of an engine OBJ with their own positions, UVs, normals and 0-based triangles."""
    v, vt, vn, groups, cur = [], [], [], {}, None
    for line in open(path):
        tag = line.split(" ", 1)[0]
        if tag == "v":
            v.append([float(x) for x in line.split()[1:4]])
        elif tag == "vt":
            vt.append([float(x) for x in line.split()[1:3]])
        elif tag == "vn":
            vn.append([float(x) for x in line.split()[1:4]])
        elif tag == "o":
            cur = line.split()[1]
            groups[cur] = []
        elif tag == "f":
            groups[cur].append([[int(i) - 1 for i in c.split("/")] for c in line.split()[1:4]])
    v, vt, vn = np.array(v), np.array(vt), np.array(vn)
    out = {}
    for name, faces in groups.items():
        f = np.array(faces)                                   # (n, 3 corners, v/vt/vn)
        assert np.array_equal(f[..., 0], f[..., 1]) and np.array_equal(f[..., 0], f[..., 2]), \
            "the engine writes one index per corner for v, vt and vn"
        idx = np.unique(f[..., 0])
        local = np.full(len(v), -1)
        local[idx] = np.arange(len(idx))
        n = vn[idx] / np.maximum(np.linalg.norm(vn[idx], axis=1, keepdims=True), 1e-12)
        out[name] = {"positions": v[idx], "uv": vt[idx], "normals": n, "triangles": local[f[..., 0]]}
    return out


def row_width(triangles: np.ndarray) -> int:
    """Vertices across one row of a leaf. The engine meshes a leaf as rows x cols, with
    cols = max(5, width x density), and its first triangle is (r0c0, r0c1, r1c0)."""
    a, b, d = (int(x) for x in triangles[0])
    assert b == a + 1 and d > b, "unexpected leaf triangle order"
    return d - a


def resample(points: np.ndarray, n=CENTERLINE_POINTS) -> np.ndarray:
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    s = np.r_[0, np.cumsum(seg)]
    t = np.linspace(0, s[-1], n)
    return np.column_stack([np.interp(t, s, points[:, k]) for k in range(3)])


def stem_ctrl(tiller) -> np.ndarray:
    ctrl = tiller.find("stemCtrl")
    return np.array([[float(ctrl.get(f"p{k}{c}")) for c in "xyz"] for k in range(int(ctrl.get("count")))])


def unit(v) -> list[float]:
    v = np.asarray(v, float)
    return (v / max(np.linalg.norm(v), 1e-12)).tolist()


def archive(data: bytes, path: Path) -> dict:
    text = data.decode("utf-8")
    return {"path": str(path), "sha256": hashlib.sha256(data).hexdigest(), "byte_count": len(data),
            "bytes_base64": base64.b64encode(data).decode(), "raw": text}


def organs(xml: Path, obj: Path) -> tuple[list[dict], dict]:
    tiller = ET.parse(xml).getroot().find("Tiller")
    leaves = list(tiller.iter("leaf"))
    ctrl = stem_ctrl(tiller)
    mesh = read_obj(obj)
    stem = mesh["stem_0"]
    out = [{"id": "t0:stem", "kind": "stem", "parent_id": None, "tiller_index": 0, "rank": None, "source_leaf_id": None,
            "attachment": ctrl[0].tolist(), "axis": unit(ctrl[-1] - ctrl[0]),
            "positions": stem["positions"].tolist(), "normals": stem["normals"].tolist(), "uv": stem["uv"].tolist(),
            "triangles": stem["triangles"].tolist(), "centerline": resample(ctrl).tolist(),
            "centerline_control_points": ctrl.tolist()}]
    leaf_traits = []
    for i, el in enumerate(leaves):
        g = mesh[f"leaf_{i}"]
        p = g["positions"]
        cols = row_width(g["triangles"])
        assert len(p) % cols == 0, f"leaf_{i}: {len(p)} vertices is not rows of {cols}"
        midrib = p.reshape(-1, cols, 3)[:, [(cols - 1) // 2, cols // 2]].mean(1)   # u = 0.5 across the row
        attach = ctrl[min(i + 1, len(ctrl) - 1)]          # the engine attaches leaf k to control point k+1
        line = resample(np.vstack([attach, midrib]))
        out.append({"id": f"t0:leaf:{i}", "kind": "leaf", "parent_id": "t0:stem", "tiller_index": 0, "rank": i,
                    "source_leaf_id": i, "attachment": attach.tolist(), "axis": unit(line[-1] - line[0]),
                    "positions": p.tolist(), "normals": g["normals"].tolist(), "uv": g["uv"].tolist(),
                    "triangles": g["triangles"].tolist(), "centerline": line.tolist(),
                    "centerline_control_points": line[:: (CENTERLINE_POINTS - 1) // 4].tolist()})
        leaf_traits.append({"organ_id": f"t0:leaf:{i}", "authored_attributes": dict(el.attrib),
                            "shared_growth_traits": {"internode_increment_m": float(el.get("distance"))}})
    traits = {"tillers": [{"tiller_index": 0, "stem_id": "t0:stem", "authored_attributes": dict(tiller.attrib),
                           "shared_growth_traits": {"nominal_stem_diameter_m": 2 * float(tiller.get("radius", "0.01"))},
                           "leaves": leaf_traits}],
              "mapping_scope": "PhenoFrame descriptor: stem diameter and leaf internode increments are mapped; "
                               "all raw attributes are retained."}
    return out, traits


def axiom(scan_dir: Path, plant: str, when: str, template: Path = TEMPLATE) -> dict:
    xml, obj = scan_dir / "plant.xml", scan_dir / "plant.obj"
    organ_list, traits = organs(xml, obj)
    state = {"schema": "evoengine.maize.initial_state.v1", "units": "m", "up_axis": "Y", "species": "Maize",
             "phenotype_id": plant,
             "source": {"kind": "phenoframe_reconstruction", "descriptor": str(xml),
                        "descriptor_sha256": hashlib.sha256(xml.read_bytes()).hexdigest(),
                        "evaluator": "PhenoFrame native DLL (procmaize/maize_c_api.dll)"},
             "organs": organ_list}
    doc = copy.deepcopy(json.loads(template.read_text()))
    state_bytes = json.dumps(state, separators=(",", ":")).encode()
    xml_bytes = xml.read_bytes()
    leaves = [o for o in organ_list if o["kind"] == "leaf"]
    n = len(leaves)
    ctrl = np.array(organ_list[0]["centerline_control_points"])
    last = np.array(leaves[-1]["centerline"]) if leaves else None
    axis = doc["development"]["axes"][0]
    axis.update(stem_id="t0:stem", leaf_template_id=f"t0:leaf:{max((n - 1) // 2, 0)}", apex_position=ctrl[-1].tolist(),
                axis=[0, 1, 0], next_rank=n, apex_age_gdd=0.0,
                # the first new leaf faces away from the last observed one (alternate phyllotaxis)
                initial_azimuth_degrees=float((np.degrees(np.arctan2(*(last[10] - last[0])[[2, 0]])) + 180) % 360)
                if last is not None else axis["initial_azimuth_degrees"])
    doc["development"]["observed_organs"] = {}
    doc.update(name=f"{plant}: PhenoFrame axiom", axiom=state,
               source_xml=archive(xml_bytes, xml), effective_xml=archive(xml_bytes, xml),
               retained_initial_state={"path": None, "sha256": hashlib.sha256(state_bytes).hexdigest(),
                                       "byte_count": len(state_bytes), "bytes_base64": base64.b64encode(state_bytes).decode()},
               traits=traits,
               calibration_source={"plant_id": plant, "axiom_timestamp": when, "source_sha256": state["source"]["descriptor_sha256"],
                                   "template_descriptor": str(template), "conditional_gdd_per_day": 10.0})
    return doc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("scan_dir", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--plant", default="")
    ap.add_argument("--when", default="")
    a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(axiom(a.scan_dir, a.plant or a.scan_dir.name, a.when)))
    print(a.out)


if __name__ == "__main__":
    main()
