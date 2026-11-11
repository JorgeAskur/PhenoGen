"""Paired real reconstruction evaluation, fixed mature set plus early/mid scans.

Uses the same inputs, surface samples, fitting and metric for every checkpoint.
Only twist policy differs between baseline legacy and corrected conditions.
This historical real corpus is a development benchmark, not a fresh test set.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from .model import MAX_LEAVES, blind_model_from_config
from .precompute import MEAN
from .realdata import load_mesh, sessions, to_training_frame
from .geom import sample_surface
from .r2_smoke import prepare
from .g12_viewsweep import pick_angles
from .r14_reconstruct import compare, to_hull
from .r25_place_eval import predict, spacings, build
from .maize_api import get_maize
from .train import Shards, evaluate
from .r8_conditions import have_pids, split_pids


REAL_ROOT = Path(__import__("os").environ.get("REAL_ROOT", "C:/Users/csuser/Downloads/20GENOTYPESGIC_voxel&skeletons/20GENOTYPESGIC_voxel&skeletons"))


def make_manifest(root):
    by = defaultdict(list)
    for s in sessions(root): by[s.plant].append(s)
    picks = []
    for p in sorted(by): picks += sorted(by[p], key=lambda s:s.when)[-2:]
    picks = picks[::max(1,len(picks)//20)][:20]
    out = []
    seen = set()
    for k,s in enumerate(picks):
        mesh = to_training_frame(load_mesh(s.path / "plant_mesh.obj"))
        if float(mesh.vertices[:,1].max()) < .35: continue
        out.append(dict(path=str(s.path.resolve()), plant=s.plant, genotype=s.genotype,
                        when=str(s.when), stage="mature", seed=k))
        seen.add(str(s.path.resolve()))
    for plant in sorted({r["plant"] for r in out}):
        seq = sorted(by[plant], key=lambda s:s.when)
        for stage, pos in (("early",len(seq)//5),("middle",len(seq)//2)):
            s = seq[pos]
            if str(s.path.resolve()) in seen: continue
            seen.add(str(s.path.resolve()))
            out.append(dict(path=str(s.path.resolve()), plant=s.plant, genotype=s.genotype,
                            when=str(s.when), stage=stage, seed=100+len(out)))
    return out


def load_model(path, dev):
    ck = torch.load(path, map_location=dev, weights_only=False)
    slots = ck["state_dict"]["idx_emb.weight"].shape[0]
    if slots != MAX_LEAVES: raise ValueError(f"Checkpoint has {slots} slots; process has {MAX_LEAVES}")
    model = blind_model_from_config(ck.get("config", {})).to(dev)
    model.load_state_dict(ck["state_dict"]); model.eval()
    return model,ck


def summaries(rows):
    out = {}
    for stage in ("all","early","middle","mature"):
        sub = [r for r in rows if stage=="all" or r["stage"]==stage]
        if not sub: continue
        out[stage] = {"n":len(sub)}
        for key in ("chamfer_mm","completeness_10mm","accuracy_10mm","chamfer_over_height"):
            out[stage][key+"_median"] = float(np.median([r[key] for r in sub]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt",default="checkpoints/v6_full_seed0.pt")
    ap.add_argument("--tag",default="r74_corrected_v6")
    ap.add_argument("--legacy",action="store_true")
    ap.add_argument("--limit",type=int,default=0)
    ap.add_argument("--real-root",type=Path,default=REAL_ROOT)
    ap.add_argument("--skip-val",action="store_true")
    a = ap.parse_args()
    folder = Path("reports")/a.tag; folder.mkdir(parents=True,exist_ok=True)
    cache = Path("data/r74_real_inputs"); cache.mkdir(parents=True,exist_ok=True)
    manifest_path = cache / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else []
    if not manifest:
        manifest = make_manifest(a.real_root)
        if manifest: manifest_path.write_text(json.dumps(manifest,indent=2))
    if not manifest:
        raise FileNotFoundError(f"No usable real plant_mesh.obj files under {a.real_root.resolve()}")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model,ck = load_model(a.ckpt,dev)
    if not a.skip_val:
        have=have_pids(Path("data/cache_v5_c32")); va=split_pids(Path("splits"),have,"val")
        val = evaluate(model,torch.utils.data.DataLoader(Shards(Path("data/cache_v5_c32"),va),batch_size=32),dev,blind=True)
        (folder/"synthetic_val.json").write_text(json.dumps(val,indent=2))
        print("Synthetic validation complete",flush=True)
    model.twist_prior = None if a.legacy else MEAN["leafTwist"]
    maize = get_maize()()
    template = ET.parse("data/ProcMaize_v2/archive/ProcMaize_20000.xml")
    angles = pick_angles(3)
    rows = []
    for k,record in enumerate(manifest[:a.limit or None]):
        key = hashlib.sha256(record["path"].encode()).hexdigest()[:16]
        saved = folder / (key+".json")
        if saved.exists(): rows.append(json.loads(saved.read_text())); continue
        path = cache / (key+".npz")
        if not path.exists():
            m = to_training_frame(load_mesh(Path(record["path"])/"plant_mesh.obj"))
            pts = prepare(m,angles,seed=record["seed"])
            if pts is None: raise RuntimeError(f"Cannot prepare {record['path']}")
            ref = sample_surface(m,150_000,seed=1)
            np.savez_compressed(path,xyz=pts,ref=ref,height=float(m.vertices[:,1].max()))
        with np.load(path) as d: xyz,ref,h = d["xyz"],d["ref"],float(d["height"])
        lv,ins = predict(model,xyz,dev,9)
        mesh = build(maize,template,folder/(key+".xml"),folder/(key+".obj"),lv,spacings(ins),h)
        gen = to_hull(mesh,angles,seed=record["seed"],full=True)
        metrics = compare(ref,gen)
        row = dict(record,**metrics,height_m=h,n_leaf=len(lv),
                   chamfer_over_height=metrics["chamfer_mm"]/(1000*h),
                   twist_min=min(v["leafTwist"] for v in lv),twist_max=max(v["leafTwist"] for v in lv))
        saved.write_text(json.dumps(row,indent=2)); rows.append(row)
        result={"checkpoint":a.ckpt,"twist_policy":"predicted" if a.legacy else "fixed_training_mean",
                "twist_prior":None if a.legacy else MEAN["leafTwist"],
                "manifest":str(manifest_path),"development_set":True,"rows":rows,"summary":summaries(rows)}
        (folder/"reconstruction.json").write_text(json.dumps(result,indent=2))
        print(f"{k+1}/{len(manifest[:a.limit or None])} {record['stage']} {record['genotype']} "
              f"{metrics['chamfer_mm']:.2f} mm completeness {metrics['completeness_10mm']:.3f}",flush=True)
    print(json.dumps(summaries(rows)),flush=True)


if __name__ == "__main__": main()
