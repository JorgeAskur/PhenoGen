# External files

These files come from the EvoEngine maize growth model. They are included **with the permission of the EvoEngine maintainers**, who are collaborators on this project. They remain under the EvoEngine Source Available License (`LICENSE` in each folder). That license does not extend to further copying or reuse outside this project.

| Folder | Source | Files |
|---|---|---|
| `evoengine/` | EvoEngine-maize, branch `codex/maize-reconstruction-growth` (commit 73204a2e, 2026-10-15) | `Scripts/maize/native_profile_binding.py`, the 20 genotype profiles `Resources/MaizeProject/growth_share/profiles/<genotype>.profile.json`, and `.../growth_share/fitting_parameter_bounds.csv` |
| `lsystem/` | L-system growth handoff `maize-lsystem-growth-2026-10-15` | `bin/maize_calibration.exe` (Windows x64, built from the handoff; needs the Microsoft Visual C++ 2015–2022 x64 runtime) and the axiom template `Resources/MaizeProject/growth_share/axioms/85-493-B104-1.maizelsdescriptor` |

The generator reads these files by default. To use your own checkout or build instead, set `EVOENGINE`, `MAIZE_CALIBRATION_EXE` or `LSYSTEM_HANDOFF`.
