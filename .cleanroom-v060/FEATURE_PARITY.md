# Feature parity and development gates

This matrix prevents functionality from being silently dropped during the
independent implementation.

| Capability | Status | Acceptance gate |
| --- | --- | --- |
| Professional branded workspace | Implemented | Visual launch inspection |
| Source image selection | Implemented | Valid/invalid file tests |
| Target image/video selection | Implemented | Valid/invalid file tests |
| Camera discovery | Implemented with Windows friendly names in v0.5.1 | DirectShow names preserve capture indices |
| Raw live camera preview | Implemented in v0.2 | Three Start/Stop cycles without leaked thread |
| Capture resolution control | Implemented in v0.2 | Actual frame dimensions reported |
| Reference pose set | Implemented in v0.3 | Five consented references validated independently |
| Face detection | Implemented and CUDA-validated in v0.4 | Licensed detector; CPU and CUDA evidence |
| Face swapping | Implemented and CUDA-validated in v0.4 | Licensed user-supplied model and golden tests |
| Live processed preview | Implemented in v0.5; performance gate pending | P95 latency, rendered FPS, freeze metrics |
| Image processing/export | Implemented and validated in v0.4 | Deterministic output and cancellation |
| Video processing/export | Implemented in v0.5; progress/cancellation pending | Audio policy, progress, cancellation, recovery |
| Multi-face processing | Implemented for image/video/live; tracking gate pending | Stable identity assignment tests |
| Face enhancement | Blocked by model decision | Weight provenance and regression tests |
| Opacity/sharpness/mouth controls | Planned | Pixel-level bounded-effect tests |
| Occlusion and pose tracking | Planned | Adversarial motion and recovery tests |
| Settings persistence | Implemented in v0.3 | Schema version and corruption recovery |
| CUDA acceleration | Image path validated in v0.4 | Actual inference provider evidence, no fallback claim |
| Packaging and updater | Planned | Signed artifact and rollback validation |

No blocked capability may be presented as operational in the user interface.
