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
