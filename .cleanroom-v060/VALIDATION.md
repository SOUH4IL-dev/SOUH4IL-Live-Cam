# Validation evidence

## v0.4.0 image compatibility engine — 2026-12-05

- Python: 3.14.4.
- InsightFace: 0.7.3.
- ONNX Runtime GPU: 1.26.0.
- Detector pack: external `buffalo_l` installation.
- Swapper: external user-supplied `inswapper_128.onnx`.
- Requested providers: CUDA, then CPU fallback.
- Observed detector providers: `CUDAExecutionProvider`, `CPUExecutionProvider`.
- Observed swapper providers: `CUDAExecutionProvider`, `CPUExecutionProvider`.
- CUDA fallback guard: enabled; the first run failed closed when CUDA DLLs were
  unavailable to the process. After native runtime bootstrap, the guard passed.
- End-to-end image output: created successfully and inspected visually.

This evidence covers the image path only. It does not establish live-camera or
video-processing performance, commercial model rights, or release readiness.

## v0.5.0 video and live path - 2026-12-05

- Python compilation completed without errors.
- Unit suite: 10 tests passed.
- A short local MP4 was processed through the same frame engine used by live preview.
- Detector and swapper both reported `CUDAExecutionProvider` with CPU fallback available.
- FFprobe confirmed a 1254 x 1254, 5 FPS MPEG-4 video stream and preserved AAC audio.
- A processed output frame was extracted and visually inspected.
- Processed live preview is explicit opt-in; raw preview remains the fallback.
- Live P95 latency and sustained-FPS acceptance are not yet claimed.

## v0.5.1 camera identity - 2026-12-05

- Windows camera discovery now uses DirectShow friendly names through `pygrabber`.
- Capture identifiers retain the exact DirectShow enumeration index.
- Duplicate hardware names receive deterministic `(1)`, `(2)` suffixes.
- OpenCV generic numbering remains a safe fallback when DirectShow enumeration fails.
