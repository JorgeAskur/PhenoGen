"""G69: scripts/g47_remesh.py with the render copy of the arc engine (procmaize_render_arc/: G47's sheath at the
node + G68's hang + G69's hangBlend, breakNoLift and waveTipFrom), so a GIF draws the leaves as the generator meshed them.
    python scripts/g69_remesh.py SRC_ROOT DST_ROOT [PATTERN]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import g47_remesh  # noqa: E402

g47_remesh.RENDER_DLL = g47_remesh.ROOT / "procmaize_render_arc" / "build" / "maize_c_api.dll"

if __name__ == "__main__":
    g47_remesh.main()
