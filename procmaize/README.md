# PhenoFrame procedural model C API, this project's build

Vendored from `PyMaize/MaizeModel` at commit `8ecf88f` (the source of `PyMaize/phenoframe/libs/maize_c_api.dll`). Built unmodified with `build.bat`, it reproduces that DLL except for 10 bytes of PE timestamp.

## R353 changes (2026-10-01)

Two leaf attributes (`Maize.h` `LeafDesc`, read in `Descriptor.cpp`, used in `Maize.cpp` `generateLeafSplines`):

| attribute | default | effect |
|---|---|---|
| `droopExponent` | 2 | The droop turn is `droopiness * t^droopExponent` degrees (the original is `t * t`). |
| `sideBend` | 0 | The heading turns sideways about the leaf's vertical axis by `sideBend * t` degrees. The blade's width axis turns with it, so the blade keeps its width. |

**Defaults are unchanged.** At the defaults the original code path runs, so a descriptor without the attributes renders byte for byte as before. This was checked on the PhenoFrame template and on override and native fitted plants. The descriptor writer adds the attributes only when they differ from their defaults.

**The new parameters agree with the Python mirror.** The mirror is `phenoparse/r353_native_leaf.py`. For single leaves with droop exponents 1.4–3 and sideways bends of ±35–60°, the mirror's midrib lies a median 4–5 mm from the mesh, as it does at the defaults.

## sideBend + leafTwist fix (2026-10-02)

`applyLeafTwist` rotated the edge control points about the fixed local radial axis, which
is the blade's own axis only when a section is not turned sideways. With `sideBend` and a
non-zero `leafTwist` this skewed the edges out of the cross-section: the blade kept its
width but its area grew (+2.7% at `sideBend=60` with a 150 degree twist). Sections turned
by `sideBend` are now twisted about their own turned axis (`leafSectionYaws` gives each
edge-control section its turn, in emission order). Area change with `sideBend` is now
within +/-0.5% with or without twist.

Unchanged: leaves without `sideBend` (they take the original code path, byte for byte),
override leaves, and the midrib (twist only moves the edges), so the Python mirror's
centre line and every trait are unaffected. The same change is in PyMaize/MaizeModel
(`73f3faa`) and ProceduralModelMaize (`dfda7f0`).

The rebuilt DLL is `build/maize_c_api.dll`. Copy it over `maize_c_api.dll` once no
process has the old one loaded (it was in use when the fix was built).

## Build

```
build.bat maize_c_api.dll
```

The command needs Visual Studio 2022 with the C++ tools. Copy `build\maize_c_api.dll` here. `phenoparse.maize_api` loads `procmaize/maize_c_api.dll` when it exists.
