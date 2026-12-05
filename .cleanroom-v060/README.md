# SOUH4IL Vision Studio

Independent professional desktop workspace for consent-based visual processing.

## Current milestone

- Branded PySide6 desktop shell.
- Source and target media selection.
- Camera discovery and capture configuration.
- Raw live camera preview with deterministic Start/Stop cleanup.
- Five-pose consented reference set.
- Versioned capture settings with corruption recovery.
- Configurable, user-supplied InsightFace image compatibility engine.
- Background image processing with atomic output writes.
- Video processing with atomic MP4 export and optional FFmpeg audio preservation.
- Optional processed live camera preview with raw-preview fallback.
- Explicit processing-engine readiness state.
- No model weights or unverified AI inference are included.

Feature status and acceptance gates are tracked in `FEATURE_PARITY.md`.

## Start on Windows

Double-click `Start-SOUH4IL-Vision-Studio.bat`. The launcher resolves the
project root from its own location and reports missing runtime dependencies.

## Local development

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m souh4il_vision_studio.app
```

Use only media you own or have explicit permission to process. See `LICENSE`,
`COPYRIGHT.md`, `PROVENANCE.md`, and `MODEL_LICENSES.md`.
