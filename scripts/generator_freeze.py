"""SHA-256 freeze record for the 4D generator (frozen 2026-10-18, before any held-out result).

usage (from the repository root):
    python scripts/generator_freeze.py write [OUT]    # default reports/g4d_generator_freeze.sha256
    python scripts/generator_freeze.py verify [FILE]  # exit 1 if any file changed or is missing

Covers the generator's code (leaf tracking, merging, growth fit, posture and development models,
the generator, the synthetic scanner, evaluation and benchmark, the run pipeline), the approved
models and growth fits, the tassel cut, and the collaborator's growth-model binaries and
genotype profiles. The 80-plant run writes its refitted models to new files (data/g4d_pipeline/),
which this record does not cover; the code that fits them may not change.
"""
import hashlib
import sys
from pathlib import Path

DEFAULT = Path("reports/g4d_generator_freeze.sha256")
EVOENGINE = Path("../EvoEngine-maize")
GROWTH = Path("../maize-lsystem-growth")
MODULES = ("g17_leaf_tracker", "g18_time_model", "g19_synthetic_scan", "g20_tassel", "g21_consolidate",
           "g22_growth_axiom", "g23_growth_fit", "g24_generator", "g25_posture_model", "g26_development",
           "g27_evaluate", "g28_benchmark")
SCRIPTS = ("g4d_pipeline", "g4d_synth_pilot", "g24_compare_view", "g21_compare_view", "g17_track_view",
           "g4d_reconstruct_all")


def files() -> list[Path]:
    out = [Path(f"phenoparse/{m}.py") for m in MODULES] + [Path(f"scripts/{s}.py") for s in SCRIPTS]
    out += [Path("reports/g25_posture_model.json"), Path("reports/g26_development.json"),
            Path("reports/g18_time_model.json"), Path("data/g4d_tassel.json")]
    out += sorted(Path("data/g23_growth_fit").glob("*_85-*.json"))
    out += sorted((EVOENGINE / "Resources/MaizeProject/growth_share/profiles").glob("*.json"))
    out += sorted(p for p in (GROWTH / "install-growth/bin").glob("*") if p.suffix in (".exe", ".dll"))
    return [p for p in out if p.is_file()]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    mode = sys.argv[1]
    target = Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT
    if mode == "write":
        if target.exists():
            sys.exit(f"{target} exists: the generator is already frozen")
        lines = [f"{sha256(p)}  {p.as_posix()}" for p in files()]
        target.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"{len(lines)} files -> {target}; manifest digest {hashlib.sha256(target.read_bytes()).hexdigest()}")
    elif mode == "verify":
        bad = []
        for line in target.read_text(encoding="utf-8").splitlines():
            digest, name = line.split("  ", 1)
            p = Path(name)
            if not p.exists() or sha256(p) != digest:
                bad.append(name)
        if bad:
            print(f"{len(bad)} changed or missing: {bad[:10]}")
            sys.exit(1)
        print("generator files intact")


if __name__ == "__main__":
    main()
