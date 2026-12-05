# Project Structure Audit Report
**Repository:** `c:\Users\pc\Desktop\SOUH4IL DEV Store\staging\SOUH4IL-Live-Cam`
**Generated:** 2026-12-05
**Auditor:** Read-only investigation (no files modified)

---

## Summary

The project is a Python real-time face-swap desktop app (PySide6 UI, ONNX inference) forked from the upstream Deep-Live-Cam and rebranded to SOUH4IL-Live-Cam. The codebase is in good structural shape. The main issues are **three one-time dev scripts committed to the root** that have already done their job and serve no ongoing purpose, **two near-identical type-alias files** where only one is used, **one orphaned legacy module** left over from the customtkinter era, and **several gitignore gaps** that need closing.

No `.env` files, no secrets, no large binaries are tracked in git (models are gitignored). The rebrand is complete; no upstream attribution survives in source.

---

## Full File Tree (tracked files only)

```
SOUH4IL-Live-Cam/
├── .agents/
│   ├── rebrand-review.json          ← agent verdict (APPROVED)
│   ├── rebrand-review.md            ← agent review narrative
│   ├── rebrand-verify.txt           ← agent verification output
│   └── tasks/
│       ├── developer-audit-report.md
│       └── structure-audit-report.md  ← this file
├── .gitattributes
├── .gitignore
├── .github/
│   ├── dependabot.yml
│   ├── ISSUE_TEMPLATE/bug_report.md
│   └── workflows/ruff.yml
├── CONTRIBUTING.md
├── LICENSE
├── MODEL_LICENSES.md
├── MODIFIED_NOTICE.md
├── README.md
├── _rebrand_files.py          ← one-time dev script (see findings)
├── _rebrand_files2.py         ← one-time dev script (see findings)
├── _rebrand_history.py        ← one-time dev script (see findings)
├── benchmark_pipeline.py      ← dev benchmark tool (see findings)
├── locales/                   ← i18n JSON files (de, es, fi, id, km, ko, pt-br, ru, th, zh)
├── media/                     ← README GIFs and PNGs (gitignored *.png but tracked via media/)
├── models/
│   ├── instructions.txt
│   └── *.onnx                 ← gitignored, not tracked
├── modules/
│   ├── __init__.py            ← imread_unicode / imwrite_unicode helpers
│   ├── capturer.py
│   ├── cluster_analysis.py
│   ├── core.py
│   ├── custom_types.py        ← duplicate of typing.py, never imported (see findings)
│   ├── face_analyser.py
│   ├── gettext.py
│   ├── globals.py
│   ├── gpu_processing.py
│   ├── live_camera_tracking.py
│   ├── metadata.py
│   ├── model_downloader.py
│   ├── onnx_optimize.py
│   ├── paths.py
│   ├── platform_info.py
│   ├── predicter.py
│   ├── run.py                 ← legacy entry point from tkinter era (see findings)
│   ├── tkinter_fix.py         ← imported by modules/run.py only (see findings)
│   ├── typing.py              ← active type alias module
│   ├── ui.json                ← customtkinter theme, app now uses PySide6 (see findings)
│   ├── ui.py                  ← active PySide6 UI
│   ├── ui_tooltip.py          ← customtkinter ToolTip, never imported anywhere (see findings)
│   ├── utilities.py
│   ├── video_capture.py
│   └── processors/frame/
│       ├── __init__.py
│       ├── _onnx_enhancer.py
│       ├── core.py
│       ├── face_enhancer.py
│       ├── face_enhancer_gpen256.py
│       ├── face_enhancer_gpen512.py
│       ├── face_masking.py
│       └── face_swapper.py
├── mypi.ini                   ← mypy config with typo in filename (see findings)
├── pyproject.toml             ← ruff config
├── requirements.txt
├── run-cuda.bat               ← tracked despite *.bat gitignore (see findings)
├── run-directml.bat           ← tracked despite *.bat gitignore (see findings)
├── run.py                     ← main entry point ✅
├── tests/
│   ├── test_camera_quality.py
│   ├── test_core_map_faces_fallback.py
│   ├── test_face_analyser_get_one_face.py
│   ├── test_live_camera_tracking.py
│   └── test_model_downloader_tls.py
├── tkinter_fix.py             ← duplicate of modules/tkinter_fix.py at wrong level (see findings)
└── validation-artifacts/
    ├── live-benchmark-last.json   ← only file tracked here
    └── *.png / *.mp4              ← gitignored, not tracked
```

**Not tracked (gitignored, local only):**
- `venv/`, `.venv-validation/` — Python virtual environments
- `switch_states.json` — user preference state
- `Start-SOUH4IL-Live-Cam.bat`, `Start-DeepLiveCam.bat` — launcher scripts
- `.history/` — editor history folder (3 old `.bat` files, 2 of them identical)
- `models/*.onnx` — ML model weights (~1.2 GB total)
- `validation-artifacts/*.png`, `validation-artifacts/*.mp4` — test media

---

## Findings Table

| File / Folder | Action | Reason |
|---|---|---|
| `_rebrand_files.py` | 🗑️ **DELETE** | One-time script that walked the repo and replaced upstream attribution strings. The rebrand is complete (verified by `.agents/rebrand-verify.txt`). This script is committed but has no ongoing purpose and confuses the project root. |
| `_rebrand_files2.py` | 🗑️ **DELETE** | Second pass of the same rebrand script. Same reasoning as above. |
| `_rebrand_history.py` | 🗑️ **DELETE** | Ran `git filter-repo` to rewrite commit author history. Already executed. No use keeping it in the repo. |
| `modules/custom_types.py` | 🗑️ **DELETE** | Identical content to `modules/typing.py` (only whitespace differs). Zero imports reference it — every file that needs `Face`/`Frame` types imports `from modules.typing import Face, Frame`. It is an earlier name for the same file; `typing.py` is the live one. |
| `modules/ui_tooltip.py` | 🗑️ **DELETE** | Defines a `ToolTip` class for **customtkinter**. The UI was migrated to PySide6 and `ui.py` now uses PySide6's native `widget.setToolTip()`. No file in the project imports `ui_tooltip`. |
| `modules/ui.json` | 🗑️ **DELETE** | CustomTkinter theme file (defines `CTk`, `CTkButton`, `CTkFrame`, etc.). The UI is now PySide6; `ui.py` does not reference or load this file. It is a dead config from the previous UI toolkit. |
| `modules/run.py` | 🗑️ **DELETE** | Legacy entry point from the tkinter era. It runs `import tkinter_fix` and `import core` with bare (non-package) imports that only work if `cwd` is `modules/`. The real entry point is the root `run.py`. Nothing in the project imports or calls `modules.run`. |
| `modules/tkinter_fix.py` | 🗑️ **DELETE** (after `modules/run.py`) | Only imported by `modules/run.py`. Once `modules/run.py` is deleted, this module has no callers. The active tkinter fix lives at the root as `tkinter_fix.py` and is imported by root `run.py` via `import tkinter_fix`. |
| `tkinter_fix.py` (root) | ✅ **KEEP** | Actively imported by root `run.py` (`import tkinter_fix  # noqa: F401`). It patches `tkinter.Tk.__init__` to suppress the `::tk::ScreenChanged` error on startup. |
| `benchmark_pipeline.py` | ✏️ **EDIT** (move to `tools/`) | Standalone dev utility — runs a 200-frame camera benchmark. Not imported by the app. Currently tracked in git at the root alongside the entry point, which is misleading. It belongs in a `tools/` or `scripts/` subfolder. If the project never benchmarks in CI, consider deleting it; if it's kept for developer use, move it. |
| `mypi.ini` | ✏️ **EDIT** (rename to `mypy.ini`) | Contains a valid `[mypy]` configuration block. The filename `mypi.ini` is a typo — mypy's standard config file name is `mypy.ini`. As long as it stays misnamed, mypy will not auto-discover it. No CI workflow currently calls mypy, so the impact is low, but the rename is a one-character fix. |
| `run-cuda.bat` | ✏️ **EDIT** | Tracked in git despite `*.bat` being listed in `.gitignore`. This happened because the file was added before the gitignore rule. Content is `python run.py --execution-provider cuda` — a minimal two-word launcher. The proper launchers are `Start-SOUH4IL-Live-Cam.bat` (which are gitignored). Consider whether this file is needed; if not, remove it from tracking with `git rm --cached run-cuda.bat`. |
| `run-directml.bat` | ✏️ **EDIT** | Same situation as `run-cuda.bat` — tracked despite `*.bat` gitignore, content is just `python run.py --execution-provider dml`. |
| `.gitignore` | ✏️ **EDIT** | Missing entries for: `validation-artifacts/live-benchmark-last.json` (the only validated-artifact file tracked — it's machine-generated benchmark output), `.agents/` (agent workflow output tracked in git), and `benchmark_pipeline.py` if it stays at the root. The `.gitignore` already ignores `*.png`, `*.mp4`, `switch_states.json`, and the venvs correctly. |
| `validation-artifacts/live-benchmark-last.json` | 🗑️ **DELETE from tracking** | Machine-generated benchmark result file. It changes every run. It is tracked in git (`git ls-files` confirms it) but is functionally a build artifact. Run `git rm --cached validation-artifacts/live-benchmark-last.json` and add `validation-artifacts/live-benchmark-last.json` to `.gitignore`. |
| `.agents/` (folder) | ✏️ **EDIT** (add to `.gitignore`) | Contains agent workflow outputs (rebrand review, audit reports). These are dev-process artifacts, not part of the application. Currently tracked in git. Add `.agents/` to `.gitignore` and untrack with `git rm -r --cached .agents`. |
| `.history/` (folder) | ✅ **KEEP AS-IS** | Already gitignored. Three old `.bat` history files; two contain the old path `C:\Users\pc\Desktop\SOUH4IL-Live-Cam` (not the staging path). No action needed since they are not tracked. Can be deleted locally at any time, but it doesn't affect the repo. |
| `venv/`, `.venv-validation/` | ✅ **KEEP AS-IS** | Already gitignored. Normal local venv directories. |
| `models/instructions.txt` | ✅ **KEEP** | Tracked (it is not covered by `/models` gitignore because `/models` only ignores the `*.onnx` files and the whole `models/` dir starting from `v2`). It is the user-facing download instruction for model weights — legitimate to track. |
| `requirements.txt` | ✏️ **EDIT** | Missing `requests` — imported by `modules/ui.py` (`requests.get("https://thispersondoesnotexist.com/", ...)`) but not listed as a dependency. Add `requests>=2.31` (or any recent version). The packages `psutil` and `cv2_enumerate_cameras` are listed but no source file imports them directly; both may be transitive requirements or were used in a removed module — flag for review before removing. |
| All `modules/processors/frame/*.py` | ✅ **KEEP** | All five frame processors (`face_swapper`, `face_enhancer`, `face_enhancer_gpen256`, `face_enhancer_gpen512`, `face_masking`) plus `_onnx_enhancer` and `core` are referenced by the application. |
| `locales/*.json` | ✅ **KEEP** | Referenced by `modules/gettext.py` via `locales/{language_code}.json` path construction. |
| `media/` | ✅ **KEEP** | README images and GIFs. `*.png` is gitignored project-wide but `media/*.png` is tracked — this is the intended behavior since `*.png` in `.gitignore` only protects against accidental screenshot commits, not the intentional media folder. |
| `tests/` | ✅ **KEEP** | Five unit tests covering `VideoCapturer`, `core` map-faces fallback, `face_analyser`, `live_camera_tracking`, and `model_downloader` TLS. All test modules use `unittest` with mocks and do not require a GPU. |
| `CONTRIBUTING.md`, `LICENSE`, `MODEL_LICENSES.md`, `MODIFIED_NOTICE.md` | ✅ **KEEP** | All correctly rebranded. CONTRIBUTING has SOUH4IL-dev contact info and the works-labs.vercel.app link. |

---

## Priority List

### P1 — High: clean tracked files that add noise/confusion

1. **Delete** `_rebrand_files.py`, `_rebrand_files2.py`, `_rebrand_history.py` from the repo (one-time scripts with no future use).
2. **Delete** `modules/run.py` and `modules/tkinter_fix.py` (legacy entry point + its sole dependency; both orphaned).
3. **Delete** `modules/custom_types.py` (silent duplicate of `modules/typing.py`; zero imports).
4. **Delete** `modules/ui_tooltip.py` and `modules/ui.json` (customtkinter leftovers; app uses PySide6).
5. **Untrack** `validation-artifacts/live-benchmark-last.json` (`git rm --cached`) and add it to `.gitignore`.

### P2 — Medium: fix config and dependency issues

6. **Rename** `mypi.ini` → `mypy.ini` so mypy auto-discovers it.
7. **Add `requests`** to `requirements.txt` (used in `ui.py` but missing from deps).
8. **Untrack** `run-cuda.bat` and `run-directml.bat` (`git rm --cached`) since `*.bat` is gitignored — or keep them if they serve as documented shorthand launchers (they are simpler than `Start-SOUH4IL-Live-Cam.bat`).

### P3 — Low: organizational improvements

9. **Move** `benchmark_pipeline.py` to `tools/benchmark_pipeline.py` and update `run-cuda.bat`/`run-directml.bat` references if any.
10. **Add** `.agents/` to `.gitignore` and untrack it (`git rm -r --cached .agents`) — agent artifacts are not part of the application.
11. **Review** `psutil` and `cv2_enumerate_cameras` in `requirements.txt`: no source file imports them directly. If they are genuinely transitive (another listed package brings them in), they can stay; if not, remove them to reduce install footprint.

---

## Overall Project Health

**Good.** The source code structure is clean, the entry point (`run.py`) is correct, and the module layout is logical. The rebrand from upstream is complete and verified. No secrets, no `.env` files, and no large binaries are tracked.

The main issue is a **cluttered root directory**: three one-time dev scripts (`_rebrand_*.py`) and a dev benchmark tool sit alongside `run.py`, which is the only file a user or contributor should see there. Removing those four files plus the five orphaned legacy modules listed in P1 will make the project significantly easier to navigate without touching any working functionality.

The gitignore is mostly correct but has a few gaps (`.agents/`, `validation-artifacts/live-benchmark-last.json`), and two `.bat` files were committed before their pattern was added to `.gitignore`. None of these gaps cause runtime problems.
