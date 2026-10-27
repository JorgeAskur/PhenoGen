"""Reconstruct every greenhouse scan with frozen PhenoFrame, for the 4D generator.

usage (from the repository root; runs as one of N workers, finished scans are skipped):
    python scripts/g4d_reconstruct_all.py WORKER N_WORKERS [--retry-failed]
    python scripts/g4d_reconstruct_all.py --status

Order: one plant per genotype, each plant's whole sequence, then the next
replicate, so complete sequences for every genotype arrive first. Worker k
takes the k-th of every N scans in that order. Each scan's seed is its index
in ``realdata.sessions`` order, so a rerun is reproducible. Outputs go to
data/g4d_reconstructions/<scan folder>/ and one JSON line per scan to
data/g4d_reconstructions/log_w<k>.jsonl (seconds, exit code).
"""
import json
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from phenoparse.r74_real_comparison import REAL_ROOT  # noqa: E402
from phenoparse.realdata import sessions  # noqa: E402

OUT = Path("data/g4d_reconstructions")


def ordered():
    ss = sessions(REAL_ROOT)
    seed = {s.path.name: k for k, s in enumerate(ss)}
    plants = defaultdict(list)
    for s in ss:
        plants[(s.genotype, s.plant)].append(s)
    by_genotype = defaultdict(list)
    for (genotype, plant) in sorted(plants):
        by_genotype[genotype].append(plant)
    out = []
    for rep in range(max(len(v) for v in by_genotype.values())):
        for genotype in sorted(by_genotype):
            if rep < len(by_genotype[genotype]):
                out += plants[(genotype, by_genotype[genotype][rep])]
    return out, seed


def failed_names() -> set[str]:
    names = set()
    for log in OUT.glob("log_w*.jsonl"):
        for line in log.read_text().splitlines():
            row = json.loads(line)
            names.add(row["scan"]) if row["exit"] else names.discard(row["scan"])
    return names


def status() -> None:
    scans, _ = ordered()
    done = sum((OUT / s.path.name / "plant.xml").exists() for s in scans)
    secs = [json.loads(l)["seconds"] for log in OUT.glob("log_w*.jsonl")
            for l in log.read_text().splitlines() if not json.loads(l)["exit"]]
    print(f"{done} of {len(scans)} done, {len(failed_names())} failed"
          + (f", median {sorted(secs)[len(secs) // 2] / 60:.1f} min per scan" if secs else ""))


def main() -> None:
    if sys.argv[1] == "--status":
        return status()
    worker, workers = int(sys.argv[1]), int(sys.argv[2])
    retry = "--retry-failed" in sys.argv
    OUT.mkdir(parents=True, exist_ok=True)
    scans, seed = ordered()
    skip = set() if retry else failed_names()
    log = OUT / f"log_w{worker}.jsonl"
    for s in scans[worker::workers]:
        out = OUT / s.path.name
        if (out / "plant.xml").exists() or s.path.name in skip:
            continue
        start = time.time()
        with open(OUT / f"stdout_w{worker}.log", "a") as stdout:
            stdout.write(f"\n=== {s.path.name}\n")
            stdout.flush()
            code = subprocess.call(
                [sys.executable, "-m", "phenoparse.reconstruct", str(s.path), str(out),
                 "--seed", str(seed[s.path.name])],
                stdout=stdout, stderr=subprocess.STDOUT)
        if code == 0:
            shutil.rmtree(out / "_work" / "tmp", ignore_errors=True)
            shutil.rmtree(out / "_work" / "merge", ignore_errors=True)
        with open(log, "a") as f:
            f.write(json.dumps({"scan": s.path.name, "plant": s.plant, "genotype": s.genotype,
                                "when": str(s.when), "seed": seed[s.path.name],
                                "seconds": round(time.time() - start, 1), "exit": code}) + "\n")


if __name__ == "__main__":
    main()
