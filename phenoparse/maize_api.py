"""Resolve the Maize Python API under whichever name it currently ships.

The upstream package has shipped as `pymaize`, `phenosuite`, and now
`phenoframe`. This shim keeps PhenoParse working across those names rather than
pinning their repo to an old layout or editing it.

`Maize` is exported identically by each package, so nothing downstream changes.

If neither imports, the editable install in this venv is stale: it still maps the
old name to a path that no longer exists. `SEARCH_PATHS` covers that case without
reinstalling anything into the upstream repo.
"""
from __future__ import annotations

import sys
from pathlib import Path

SEARCH_PATHS = [Path(r"C:/Users/csuser/Documents/PyMaize")]
PACKAGE_NAMES = ("phenoframe", "phenosuite", "pymaize")


def ensure_path() -> str:
    """Make the upstream package importable and return the name that works.

    Needed by callers that want a submodule (skeleton_traits, traits) rather
    than just the Maize class.
    """
    for name in PACKAGE_NAMES:
        try:
            __import__(name)
            return name
        except ImportError:
            pass
    for p in SEARCH_PATHS:
        if p.is_dir() and str(p) not in sys.path:
            sys.path.insert(0, str(p))
    for name in PACKAGE_NAMES:
        try:
            __import__(name)
            return name
        except ImportError:
            pass
    raise ImportError(f"none of {PACKAGE_NAMES} is importable")


def _load():
    for name in PACKAGE_NAMES:
        try:
            return __import__(name, fromlist=["Maize"]).Maize
        except ImportError:
            pass
    # not on sys.path: add the upstream checkout and retry once
    for p in SEARCH_PATHS:
        if p.is_dir() and str(p) not in sys.path:
            sys.path.insert(0, str(p))
    for name in PACKAGE_NAMES:
        try:
            return __import__(name, fromlist=["Maize"]).Maize
        except ImportError:
            pass
    raise ImportError(
        f"None of {PACKAGE_NAMES} could be imported. The upstream package was "
        "renamed and this venv's editable install still points at "
        f"the old path. Looked in: {[str(p) for p in SEARCH_PATHS]}")


# R353: PhenoParse's ProcMaize build, which adds the droopExponent and sideBend
# leaf attributes. Without them it renders byte for byte as the upstream DLL.
PROCMAIZE_DLL = Path(__file__).resolve().parent.parent / "procmaize" / "maize_c_api.dll"


def get_maize():
    """Return the Maize class, importing on first use.

    Instances load ``PROCMAIZE_DLL`` when it exists, unless given a library path.
    """
    global _MAIZE
    try:
        return _MAIZE
    except NameError:
        base = _load()
        if PROCMAIZE_DLL.exists():
            class PhenoParseMaize(base):
                def __init__(self, library_path=None):
                    super().__init__(library_path or str(PROCMAIZE_DLL))
            _MAIZE = PhenoParseMaize
        else:
            _MAIZE = base
        return _MAIZE
