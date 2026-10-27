"""Which files differ from the frozen G70 generator (reports/g70_freeze.sha256, frozen 2026-10-24).

Every file the freeze record lists and this repository ships is hashed and compared. Files the record lists but the
repository does not ship (the reconstruction entry point, a few rendering helpers) are named as "not shipped".

    python scripts/check_frozen.py
Exit 0 when every shipped file is unchanged, 1 otherwise. A calibration change shows up here: that is expected, and is
how a new generator version is told apart from the frozen one.
"""
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "reports" / "g70_freeze.sha256"

changed, absent, same = [], [], 0
for line in RECORD.read_text().splitlines():
    digest, name = line.split(maxsplit=1)
    path = ROOT / name.strip()
    if not path.exists():
        absent.append(name)
    elif hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        changed.append(name)
    else:
        same += 1
print(f"{same} unchanged, {len(changed)} changed, {len(absent)} not shipped")
for name in changed:
    print("  changed:", name)
for name in absent:
    print("  not shipped:", name)
sys.exit(1 if changed else 0)
