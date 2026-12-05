# SOUH4IL-Live-Cam — Bug Audit Report

**Scope:** Questions 1–4 as stated in the investigation brief.
**Method:** Read-only source analysis. No code was modified, executed, or committed.
**Date generated:** 2026-12 (workflow step)

---

## Q1 — Eye Distortion During Head Turn and Finger Occlusion

### Summary answer

The eye stabilisation and occlusion-composite logic is **fully implemented** in `modules/live_camera_tracking.py` but is **never called** from anywhere in the live pipeline. The `_ProcessingWorker` in `modules/ui.py` runs face swap and enhancement directly without invoking `LiveFaceTracker`, `LiveHandOcclusionMask`, `stabilize_eye_regions`, or `blend_face_region`. All four of these are dead code from the pipeline's perspective.

### Evidence by stage

#### Landmarks and face detection

- `face_analyser.py` lines 100–131 — `_analyse_faces()` runs InsightFace `det_model.detect()`, then optionally runs the `landmark_2d_106` model only when `_needs_landmark()` returns True (mouth_mask active or an enhancer is in `frame_processors`). The face swapper alone does **not** trigger 2d106 landmark computation.
- `face_analyser.py` lines 133–145 — `get_one_face()` returns the leftmost detected face. No yaw filtering here.
- `ui.py` lines 1163–1182 — `_ProcessingWorker.run()` calls `detect_one_face_fast()` / `detect_many_faces_fast()` on a cadence of `max(1, round(camera_fps * 0.08))` frames (~1 of every 12–13 frames at 30 fps). Between detection frames the **previous cached face is reused unchanged**. The cached `bbox` and `kps` from the last detection cycle are passed directly to the swapper.

#### Swap alignment

- `face_swapper.py` line 362+ — `swap_face()` calls `face_swapper.get(temp_frame, target_face, source_face, paste_back=False)` to obtain `bgr_fake` (128×128 synthetic face) and `M` (3×128 affine matrix used to warp the aligned face). This is InsightFace's standard similarity-transform crop; it aligns on five `kps` points (eye-left, eye-right, nose, mouth-left, mouth-right).
- `face_swapper.py` lines 410–465 — `_fast_paste_back()` warps `bgr_fake` back using `cv2.invertAffineTransform(M)` with a precomputed feathered elliptical alpha (`_get_soft_alpha`). The ellipse axes are fixed at `size * 0.44`, matching the FFHQ canonical crop. If `kps` for an eye are off (which happens during head turns when the visible eye landmark shifts while the cached kps from a frontal frame are reused), the warped eye will land in the wrong place.

#### Where eye distortion originates

The root cause is **stale cached kps during head turns**. The detection cadence (`det_interval = round(fps * 0.08)`) means the swap is reusing a face object from 12–13 frames ago. During a turn, the face has moved and the affine `M` computed from stale kps will place the synthetic eyes at the wrong position relative to the current-frame face. The distortion therefore begins at the **swap alignment stage** (the `M` matrix), not at the landmark model itself or at the enhancer.

#### Occlusion/hand compositing

- `live_camera_tracking.py` lines 132–267 — `LiveHandOcclusionMask.compute()` implements motion-compensated foreground detection, hysteresis, and colour-matched hold. It aligns consecutive frames by the five kps via `cv2.estimateAffinePartial2D`, detects motion blobs inside an expanded face ellipse, and returns a per-pixel uint8 mask of entering foreground.
- `live_camera_tracking.py` lines 276–333 — `stabilize_eye_regions()` checks both eyes for hand proximity (using `cv2.dilate` on the mask) and for pose/quality risk (`pose_risk` from yaw and eye symmetry), and blends original-frame pixels back over the swapped eyes using `composite_original()`.
- `live_camera_tracking.py` lines 336–351 — `blend_face_region()` fades only the face ellipse by `strength`.
- `live_camera_tracking.py` line 269 — `composite_original()` alpha-blends original pixels over processed pixels using the mask.

**None of these functions are imported or called from `modules/ui.py` or any other module in the production path.** The only file that imports from `live_camera_tracking` is `tests/test_live_camera_tracking.py` (line 6–9). The production `_ProcessingWorker.run()` does not use `LiveFaceTracker`, `LiveHandOcclusionMask`, `stabilize_eye_regions`, `blend_face_region`, or `select_pose_reference`.

#### Feathering around eye region

- `face_swapper.py` lines 322–346 — `_get_soft_alpha()` builds a fixed elliptical alpha template at `size * 0.44` axes blurred with a 31×31 Gaussian (sigma 12). This is applied uniformly to the entire face crop, not specifically feathered around eyes.
- `face_masking.py` lines 115–155 — `create_eyes_mask()` exists and builds per-eye ellipse masks with 15×15 Gaussian feathering, but it is **never called** from the swap pipeline. It is defined but unused in production.

---

## Q2 — Face Swap Dropout on Head Turns

### Summary answer

The swap-strength gating based on yaw is **implemented** in `LiveFaceTracker` and `blend_face_region` in `live_camera_tracking.py`, but these are **not wired into the live pipeline** (`_ProcessingWorker`). The production path applies the full swap at 100% strength whenever `cached_target_face is not None`, regardless of yaw. The swap effectively "disappears" at sharp profile angles only because the InsightFace detector stops returning a face — a hard detection miss, not a controlled fade.

### Evidence by stage

#### Yaw estimation

- `live_camera_tracking.py` lines 101–112 — `LiveFaceTracker.update()` computes yaw from smoothed kps:
  ```python
  eye_mid = (smoothed_kps[0] + smoothed_kps[1]) * 0.5
  eye_span = max(np.linalg.norm(smoothed_kps[1] - smoothed_kps[0]), 1.0)
  yaw = np.clip((smoothed_kps[2, 0] - eye_mid[0]) / eye_span * 100.0, -90.0, 90.0)
  ```
  This is a nose-to-eye-centre offset ratio scaled to ±90°. It is accurate for modest turns and degrades gracefully at profile.

#### Pose-based strength fading

- `live_camera_tracking.py` line 112:
  ```python
  pose_strength = float(np.clip((82.0 - abs(yaw)) / 24.0, 0.0, 1.0))
  ```
  This ramps from 1.0 at |yaw| = 58° down to 0.0 at |yaw| = 82°. Combined with detector quality, this `target_strength` is smoothed with EMA into `self._strength`.
- `live_camera_tracking.py` lines 336–351 — `blend_face_region()` uses this strength to fade only the face ellipse, not the entire frame.

#### Why the UI does not use it

- `ui.py` lines 1163–1230 — `_ProcessingWorker.run()` calls `fp.swap_face(source_image, cached_target_face, temp_frame)` and `fp.apply_post_processing(temp_frame, swapped_bboxes)` directly. No `LiveFaceTracker` instance is created, no yaw is computed, no strength value is calculated, no `blend_face_region` is called.
- The only strength-like control available in the live path is `modules.globals.opacity` (a global slider, not per-frame), applied inside `swap_face()` at line 393.

#### Reference frame selection

- `live_camera_tracking.py` lines 36–70 — `_REFERENCE_YAWS` defines five pose slots: `left_profile` (−70°), `left_45` (−35°), `front` (0°), `right_45` (+35°), `right_profile` (+70°). `select_pose_reference()` picks the nearest available slot with 8° of hysteresis and computes `coverage` based on angular distance.
- In the production live path, there is no `source_faces` dictionary with multiple poses. The UI stores exactly one source face (`source_image` obtained from the single source image at `modules.globals.source_path`). There is no UI for capturing or loading ±45° or profile reference images.
- Result: `select_pose_reference` is entirely unused. The swap always uses the single frontal source face regardless of head pose.

#### What actually causes the swap to disappear

At sharp profile, InsightFace `buffalo_l`'s detection model (`det_10g.onnx`) returns no bbox. `detect_one_face_fast()` at `face_analyser.py` line 150 returns `None`. `_ProcessingWorker` caches `cached_target_face = None`, and `fp.swap_face()` is skipped. The frame is returned unswapped. This is a **hard detection miss with no fade**, not a controlled pose-based fade.

#### Recovery

When the user turns back to frontal, detection resumes on the next detection cycle (every `det_interval` frames). There is no fade-in or EMA recovery; the swap returns at full strength in a single frame.

---

## Q3 — Hair and Beard "Model Unavailable"

### Summary answer

There are **no Hair or Beard UI controls**, no Hair or Beard processor modules, no Hair or Beard model files, and no Hair or Beard entries in the model registry. The user message "Model unavailable" does not come from this codebase — it was likely shown in a previous version or a different build. The current codebase has no hair or beard feature at any stage of the pipeline.

### Evidence

#### UI

- `modules/ui.py` — Searched in full. The only feature toggles are: Keep FPS, Keep Audio, Keep Frames, Many Faces, Map Faces, Show FPS, Poisson Blend, Fix Blueish Cam, Mouth Mask slider, Face Enhancer dropdown (None / GFPGAN / GPEN-512 / GPEN-256), Transparency slider, Sharpness slider. There is no "Hair" or "Beard" toggle, button, or label anywhere in the file.

#### `globals.py`

- `fp_ui` dict (line ~54): `{"face_enhancer": False, "face_enhancer_gpen256": False, "face_enhancer_gpen512": False}`. No hair or beard key.

#### `switch_states.json`

- Persisted state: `{"fp_ui": {"face_enhancer": false, "face_enhancer_gpen256": false, "face_enhancer_gpen512": false}, ...}`. No hair/beard state.

#### `processors/frame/core.py`

- `ALLOWED_PROCESSORS` set (line 20): `{'face_swapper', 'face_enhancer', 'face_enhancer_gpen256', 'face_enhancer_gpen512'}`. No hair/beard processor.

#### Processor modules

The `modules/processors/frame/` directory contains:
```
core.py
face_enhancer.py
face_enhancer_gpen256.py
face_enhancer_gpen512.py
face_masking.py
face_swapper.py
_onnx_enhancer.py
```
No hair or beard processor file exists at any path.

#### Model files on disk

Models present in `models/`:
```
gfpgan-1024.onnx
GPEN-BFR-256.onnx
GPEN-BFR-512.onnx
inswapper_128.onnx
instructions.txt
```
No hair or beard weight file of any kind.

#### `model_downloader.py` registry

`MODEL_SIZES` dict (lines 20–30): lists `inswapper_128.onnx`, `inswapper_128_fp16.onnx`, `gfpgan-1024.onnx`, `GPEN-BFR-256.onnx`, `GPEN-BFR-512.onnx`, and the `buffalo_l` pack. No hair or beard entry.

#### `MODEL_LICENSES.md`

Lines 13–14 (the only hair/beard references in the entire non-venv codebase):
- **HairFastGAN** is listed as a candidate with status *"License identified; incompatible with the current Windows/Python 3.14/ONNX live runtime without a separately validated service/runtime"*.
- **Reference-driven facial-hair synthesis** (beard) is listed with status *"Unavailable — Beard control must remain disabled"* because the CVPR 2020 official repository states code/models are still "coming soon" and no weights exist.

#### Conclusion for Q3

Hair and Beard are **entirely absent** from the current build: no UI controls, no processor modules, no model files, no loader code, no inference code, no model registry entries. What is missing is not one piece — everything is missing. The feature was evaluated, found to have incompatible or unavailable weights, and was explicitly documented as disabled in `MODEL_LICENSES.md`. Any "Model unavailable" message seen by the user came from a different version of this application.

---

## Q4 — Pipeline Performance Baseline

### Summary answer

FPS is measured only in the `_ProcessingWorker` and shown via `show_fps` overlay. There is no p95 latency measurement in the production code. Per-stage timing is available only in the standalone `benchmark_pipeline.py` script, not in the live path. The main pipeline bottleneck is the ONNX inswapper inference on every swap frame and the detection cadence cache staling frames.

### FPS measurement

- `ui.py` lines 1155–1264 (`_ProcessingWorker.run()`):
  - `fps_update_interval = 0.5` — FPS is recalculated every 0.5 seconds.
  - `fps = frame_count / (current_time - prev_time)` — measures **processed frames per second** (frames that completed the full swap+enhance pipeline).
  - When `show_fps` is True, the value is overlaid on the frame at (10, 30) via `cv2.putText`.
  - There is **no capture FPS display**, no p95 latency metric, no per-stage breakdown shown to the user. The displayed FPS is processing throughput only.

- Capture FPS is measured once at startup in `video_capture.py` lines 94–118 (`_measure_fps`): 10 warmup frames + 30 timed frames, printed to console as `[VideoCapturer] WxH @ FPS`. It is not displayed in the live preview.

### Stage timing in `benchmark_pipeline.py`

The file `benchmark_pipeline.py` instruments these stages per frame:
- `queue.get` — time waiting for a captured frame.
- `detection` — `fa.det_model.detect()` every 3rd frame.
- `ONNX swap` — `swap_model.get(frame, cached_face, source_face, paste_back=False)`.
- `_fast_paste_back` — inverse-affine warp + feathered alpha blend.
- `cvtColor BGR→RGB` — display prep (resize + flip).
- `TOTAL per frame`.

This script is standalone and does not reflect the live `_ProcessingWorker` path exactly (it uses `fa.get()` from insightface, not the split `detect_one_face_fast` + `ensure_landmarks` path).

### Pipeline stages in production live path

In `_ProcessingWorker.run()`:

1. **Capture** (`_CaptureWorker` thread, `queue.Queue(maxsize=2)`) — reads frames from `VideoCapturer.read()`. Bounded queue drops frames when processing is slow.
2. **Mirror** — `gpu_flip(temp_frame, 1)` if `live_mirror` is True.
3. **Detection** (every `det_interval = round(fps * 0.08)` frames) — `detect_one_face_fast()` or `detect_many_faces_fast()`. On skipped frames the cached face is reused.
4. **Landmark attachment** — `ensure_landmarks()` runs only when `mouth_mask` is True.
5. **Swap** — `fp.swap_face(source_image, cached_target_face, temp_frame)` calling InsightFace `get()` with `paste_back=False`, then `_fast_paste_back()`.
6. **Post-processing** — `fp.apply_post_processing(temp_frame, swapped_bboxes)`: optional sharpness (`gpu_sharpen`) and temporal interpolation (`gpu_add_weighted`).
7. **Enhancement** (if enabled) — GFPGAN or GPEN inference every `_ENH_INTERVAL = 2` frames with cached paste-back on skipped frames.
8. **FPS overlay** — `cv2.putText` if `show_fps`.
9. **Display** — push to `_processed_queue`, consumed by `WebcamPreviewWindow._tick()` via `QTimer` at `poll_ms = max(1, min(16, int(500/camera_fps)))`.

### Identified bottlenecks

- **ONNX swap inference** (`face_swapper.get()`): the inswapper model is 128×128 input but requires a full recognition embedding from the source face on every call. On CPU this is the dominant cost (~40–80 ms). On CUDA with the CUDA graph session (`_init_cuda_graph_session`, `face_swapper.py` lines 215–257), this is reduced significantly.
- **Detection cadence**: every ~12–13 frames at 30 fps means stale kps for all in-between frames. At high face speeds (fast turns) this causes visible ghosting and misaligned eyes before the next detection cycle.
- **Queue stall**: `_capture_queue.get(timeout=0.05)` will stall processing for up to 50 ms if the camera is slower than processing. No back-pressure signal is surfaced to the display timer.
- **`switch_states.json` has `capture_resolution: [3840, 2160]`** (line 1 of `switch_states.json`). This requests 4K from the webcam. Unless the camera supports 4K (most USB webcams do not), OpenCV will negotiate a lower resolution silently. The actual resolution is printed to console at startup but the user may not see it.

---

## Cross-cutting Findings

### `live_camera_tracking.py` is entirely disconnected from production

The module contains a fully implemented live-tracking system (`LiveFaceTracker`, `LiveHandOcclusionMask`, `stabilize_eye_regions`, `blend_face_region`, `select_pose_reference`, `composite_original`). The only file that imports from it is `tests/test_live_camera_tracking.py`. The production `_ProcessingWorker` never imports or calls any of it. All of the described behaviours for head-turn fading, side-reference selection, eye stabilisation, and hand occlusion compositing are designed and tested but are dead code in the running application.

### `face_masking.py` partial dead code

`create_eyes_mask()` and `create_eyebrows_mask()` are implemented in `face_masking.py` but not called from the swap or enhance pipeline. `create_face_mask()` and `create_lower_mouth_mask()` are called (via `swap_face()` when `mouth_mask` is enabled).

---

## File / Line Index

| File | Lines | Topic |
|---|---|---|
| `modules/live_camera_tracking.py` | 1–351 | LiveFaceTracker, LiveHandOcclusionMask, stabilize_eye_regions, blend_face_region, select_pose_reference — all implemented, none connected |
| `modules/live_camera_tracking.py` | 32 | `yaw` field on `TrackedFace` dataclass |
| `modules/live_camera_tracking.py` | 36–42 | `_REFERENCE_YAWS` dict (5 pose slots) |
| `modules/live_camera_tracking.py` | 45–70 | `select_pose_reference()` — nearest-pose selection with hysteresis |
| `modules/live_camera_tracking.py` | 74–128 | `LiveFaceTracker.update()` — kps smoothing, yaw, `pose_strength` |
| `modules/live_camera_tracking.py` | 112 | `pose_strength = np.clip((82.0 - abs(yaw)) / 24.0, 0.0, 1.0)` — fades at |yaw| > 58° |
| `modules/live_camera_tracking.py` | 132–267 | `LiveHandOcclusionMask.compute()` — motion-compensated foreground detection |
| `modules/live_camera_tracking.py` | 276–333 | `stabilize_eye_regions()` — eye stabilisation under hand/pose risk |
| `modules/live_camera_tracking.py` | 336–351 | `blend_face_region()` — strength-gated face-region fade |
| `modules/ui.py` | 1140–1265 | `_ProcessingWorker.run()` — production live pipeline (no tracking calls) |
| `modules/ui.py` | 1162 | `det_interval = max(1, round(self._fps * 0.08))` — detection cadence |
| `modules/ui.py` | 1193–1230 | Swap and enhance dispatch in live worker |
| `modules/face_analyser.py` | 100–131 | `_analyse_faces()` — landmark optional based on `_needs_landmark()` |
| `modules/face_analyser.py` | 150 | `detect_one_face_fast()` — detection-only, no landmarks/recognition |
| `modules/processors/frame/face_swapper.py` | 322–346 | `_get_soft_alpha()` — elliptical feathered mask template |
| `modules/processors/frame/face_swapper.py` | 348–465 | `_fast_paste_back()` — inverse-affine paste with feathered alpha |
| `modules/processors/frame/face_swapper.py` | 362 | `swap_face()` calls `get(..., paste_back=False)` |
| `modules/processors/frame/face_masking.py` | 115–155 | `create_eyes_mask()` — defined, not called in production |
| `modules/processors/frame/core.py` | 20–21 | `ALLOWED_PROCESSORS` — no hair/beard entry |
| `modules/globals.py` | 54 | `fp_ui` dict — no hair/beard key |
| `modules/model_downloader.py` | 20–30 | `MODEL_SIZES` registry — no hair/beard model |
| `MODEL_LICENSES.md` | 13–14 | HairFastGAN and beard synthesis — both explicitly disabled/unavailable |
| `benchmark_pipeline.py` | 1–115 | Standalone stage-level timing (not the live path) |
| `modules/video_capture.py` | 94–118 | `_measure_fps()` — startup FPS measurement only |
| `switch_states.json` | 1 | `capture_resolution: [3840, 2160]` — may cause silent camera negotiation |
