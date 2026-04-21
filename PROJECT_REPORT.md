# Real-Time Pose Estimation (MoveNet) on Android — Project Report

**Project type:** Android (Kotlin) on-device ML  
**Core model:** TensorFlow Lite MoveNet (single-person)  
**Primary goals:** real-time pose estimation, exercise rep counting, and systematic performance benchmarking on edge devices.

---

## 1. 🧠 Project Overview

This project is an Android Kotlin application that performs **real-time human pose estimation** directly on a phone using **TensorFlow Lite MoveNet**. A live camera stream is processed frame-by-frame to detect **17 body keypoints**, render a skeleton overlay, estimate exercise form, and count repetitions (e.g., squats). The app also contains an experiment/benchmark mode to compare models and optimization toggles under controlled runs and **log results to CSV**.

### What the app does
- Captures frames from the rear camera.
- Runs MoveNet inference on-device.
- Extracts keypoints and computes biomechanics signals (knee angle, back angle).
- Applies optional pipeline optimizations (ROI cropping, temporal smoothing, frame skipping).
- Counts repetitions with a hysteresis-style state machine.
- Draws annotated overlays (skeleton + angles + ROI rectangle).
- Logs performance + quality metrics per frame to a CSV file for later analysis.

### Core objective
Enable **real-time pose estimation on edge devices** (mobile phones) with practical performance/quality trade-offs and measurable benchmarking.

### Key features
- **Pose tracking:** 17 keypoints per frame + confidence.
- **Exercise analysis:** knee/back angles + basic form feedback.
- **Rep counting:** hysteresis thresholds + minimum gap frames to reduce double-counting.
- **Optimization benchmarking:** toggles for ROI / smoothing / frame skipping + automated experiment runs.
- **Metrics logging:** per-frame CSV + end-of-run aggregates (avg + p95 latency).

---

## 2. 🏗️ System Architecture

### High-level pipeline
1. **Camera capture (Camera2)** produces YUV frames.
2. **Color conversion** converts YUV → RGB `Bitmap`.
3. **Frame processing pipeline** (ROI crop → resize → inference → map coordinates → analysis → render).
4. **UI rendering** updates the preview with annotated frames + live metrics.
5. **Metrics logger** records per-frame data and run summaries to CSV.

### Data flow: camera → processing → output

**Camera2 `ImageReader` (YUV_420_888)**  
→ `YuvToRgbConverter` (RenderScript)  
→ rotated portrait `Bitmap`  
→ `FrameProcessor.processFrame()`  
→ `MoveNet.estimatePoses()`  
→ `ExerciseAnalyzer.analyze()` (angles + reps + feedback)  
→ `DrawingUtils.drawAnnotatedFrame()` (skeleton, angles, ROI box)  
→ `ImageView` update (`ivPreview.setImageBitmap(...)`)  
→ `MetricsLogger.logFrame(...)` (when session is active).

### Modules involved
- **UI & lifecycle:** `MainActivity.kt`
- **Camera ingestion:** `CameraController.kt`
- **Pre/post-processing + inference wrapper:** `ml/MoveNet.kt`
- **Frame pipeline & optimizations:** `analysis/FrameProcessor.kt`
- **Rep counting & form evaluation:** `analysis/ExerciseAnalyzer.kt`
- **Smoothing utilities:** `analysis/PoseSmoother.kt` (keypoints EMA), plus angle EMA in `ExerciseAnalyzer`
- **Visualization:** `analysis/DrawingUtils.kt` (primary), `VisualizationUtils.kt` (legacy/simple)
- **Benchmarking automation:** `experiment/ExperimentConfig.kt` (also contains `ExperimentSuite`)
- **Metrics logging:** `metrics/MetricsLogger.kt`
- **Data models:** `data/*` (Person, KeyPoint, BodyPart, etc.)

---

## 3. 🔄 Application Workflow (STEP-BY-STEP)

This section maps directly to the code path executed for each frame.

### 1) Input source (camera)
- `MainActivity` requests camera permission and starts the camera.
- `CameraController` configures **Camera2** with an `ImageReader`:
  - Resolution: **640×480** (`PREVIEW_WIDTH`, `PREVIEW_HEIGHT`)
  - Format: `YUV_420_888`

### 2) Frame extraction
- `ImageReader` delivers frames via `setOnImageAvailableListener`.
- The latest `Image` is acquired using `acquireLatestImage()` to reduce backlog and latency.

### 3) Preprocessing (color conversion + rotation)
- `YuvToRgbConverter.yuvToRgb(image, bitmap)` converts camera YUV to RGB `Bitmap`.
- The bitmap is rotated by **90 degrees** for portrait display.

### 4) Preprocessing (resize, ROI if enabled)
Implemented in `analysis/FrameProcessor.kt`.

**ROI enabled path**
- If ROI is enabled and there is a previous detection, a **dynamic bounding box** is computed from the previous frame’s keypoints:
  - Keypoints filtered by score \(>\) **0.3**
  - Bounding box padded by **25%** of width/height
  - Bounding box is **EMA-smoothed** with `roiSmoothingAlpha = 0.7`
  - Crop is clamped to image bounds and forced valid (\(\ge 1\) px width/height)
- The frame is cropped to this rectangle to reduce pixels processed in subsequent steps.

**ROI disabled / fallback path**
- If there is no reliable previous pose, ROI falls back to full-frame processing.

**Resize for inference**
- Cropped (or full) image is resized so that `max(width, height) ≤ inferenceMaxSize` (default **256**).
- Scale factors are tracked to map keypoints back to original coordinates.

### 5) Model inference (MoveNet)
- `ml/MoveNet.kt` wraps a TFLite `Interpreter` and provides `estimatePoses(bitmap)`.
- Input preprocessing uses TFLite Support `ImageProcessor`:
  - `ResizeWithCropOrPadOp` to square
  - `ResizeOp` to model input resolution
- Output is parsed into `KeyPoint`s and grouped into a single `Person`.

### 6) Keypoint extraction
- Output is interpreted as \([y, x, score]\) per keypoint (17 points).
- Keypoints are mapped back to:
  - inference bitmap → cropped bitmap (scale mapping)
  - cropped bitmap → original frame (offset mapping)

### 7) Angle calculation
- `analysis/ExerciseAnalyzer.kt` computes:
  - **Knee angle** for left and right legs using HIP–KNEE–ANKLE.
  - **Back angle** using SHOULDER–HIP–KNEE (using averaged L/R joints when available).
- Angles are computed via `analysis/AngleUtils.angleDegrees(...)`.

### 8) Smoothing (if enabled)
Two smoothing mechanisms exist in the codebase:
- **Angle smoothing (active in current pipeline)**: knee angle EMA inside `ExerciseAnalyzer`
  - `kneeAngleAlpha = 0.2`
- **Keypoint smoothing (utility available)**: `analysis/PoseSmoother.kt` provides EMA over keypoint coordinates (not currently invoked in `FrameProcessor.processFrame()`).

### 9) Rep counting logic
- Rep counting is gated by a “session active” flag (controlled from UI).
- The analyzer implements hysteresis:
  - Down threshold: `squatDownThresholdDeg = 90°`
  - Stand threshold: `standThresholdDeg = 160°`
  - Minimum gap: `minGapFrames = 10` frames between rep counts
- A rep is counted when the state transitions **down → up** (knee angle rises above stand threshold after being below down threshold).

### 10) Visualization (skeleton drawing)
- `analysis/DrawingUtils.kt` draws:
  - Skeleton lines + joints
  - Optional angle labels near knee/hip
  - Optional ROI rectangle (amber)
- Skeleton color indicates form quality:
  - Green = form OK
  - Red = form flagged

### 11) Logging (CSV generation)
- `metrics/MetricsLogger.kt` logs a row per processed frame while a session is active.
- At end of session it appends:
  - a `summary` row (avg latency, derived avg fps, avg confidence, avg jitter)
  - a `p95_latency_ms` row.

### 12) UI updates
- `MainActivity.kt` updates:
  - `tvReps`, `tvFeedback`, `tvFps`, `tvLatency`, `tvConfidence`
  - model/delegate selection triggers safe interpreter recreation
  - session controls start/stop logging and rep counting
  - automated experiments run batches of configurations

---

## 4. 🧩 Module Breakdown (VERY IMPORTANT)

### MainActivity.kt
**Responsibilities**
- Fullscreen UI setup, camera permission, and lifecycle management.
- Owns the core objects: `CameraController`, `MoveNet`, `FrameProcessor`, `MetricsLogger`.
- Provides configuration UI:
  - Model selection (`ModelVariant`)
  - Delegate selection (`DelegateType`)
  - Toggles: ROI, temporal smoothing, frame skipping
- Controls sessions:
  - `startMetricsSession(...)` creates `MetricsLogger`, enables rep counting, resets counters
  - `stopMetricsSession(...)` closes CSV with summary and disables rep counting
- Runs automated benchmark suite:
  - Applies each `ExperimentConfig`
  - Recreates interpreter safely
  - Starts session with a `runLabel`
  - Stops after a fixed number of frames (enforced in the frame loop)

**Model switching**
- Spinner changes call `requestRecreateDetector()` which launches `recreateDetectorSafely()`.
- Safety features:
  - waits for in-flight inference to finish
  - blocks new inference while swapping
  - stops any active metrics session to keep datasets clean
  - includes fallback paths when GPU/NNAPI fails or is unsupported

**Logging integration**
- While session active, each processed frame logs:
  - latency, fps, confidence, RAM usage, rep count, knee angle, and toggle flags

### MoveNet.kt
**Responsibilities**
- Loads the TFLite model from assets and configures interpreter delegates:
  - CPU (multi-threaded)
  - GPU (via `GpuDelegate`, blocked for INT8)
  - NNAPI (with device blacklist + fallback to CPU)
- Performs:
  - input preprocessing (square crop/pad + resize)
  - inference
  - keypoint decoding and mapping back to image coordinates

**Delegate handling**
- `DelegateType.GPU` is guarded against INT8 models.
- `DelegateType.NNAPI` is blacklisted for known-crash devices (`SM-G990*`) and falls back to CPU.
- Any delegate failure triggers a safe fallback to CPU.

**ROI note**
- `MoveNet` contains the “official” dynamic ROI (square crop based on torso visibility).
- In this project’s current pipeline, `FrameProcessor` can perform ROI externally, and disables MoveNet’s internal ROI tracking (`detector.setUseROI(false)`).

### FrameProcessor.kt (frame pipeline)
**Responsibilities**
- Central per-frame pipeline:
  - optional ROI crop (non-square bounding box) using previous person keypoints
  - ROI smoothing (EMA on rectangle coordinates)
  - resize for inference to `inferenceMaxSize` (default 256)
  - MoveNet inference
  - mapping keypoints back to original frame coordinates
  - exercise analysis
  - overlay rendering
  - per-window FPS estimation
- Supports frame skipping:
  - `renderWithLastPose()` reuses last pose/analysis to redraw on skipped frames

**Confidence calculation**
- Uses `Person.score` and mean keypoint score (average over 17 keypoints).

### MetricsLogger.kt
**Responsibilities**
- Writes buffered CSV into app-specific external storage.
- Records per-frame metrics plus end-of-run aggregates.

**Session handling**
- Each run uses a UUID `session_id`.
- Flushes every ~30 frames to balance safety and IO overhead.

### VisualizationUtils.kt
Provides a simple skeleton renderer (lines + circles). In the current pipeline, the primary renderer is `analysis/DrawingUtils.kt`, which also draws angles and ROI rectangles and colors the skeleton by form quality.

### ROI / Utility classes
- **ROI cropping:** `FrameProcessor.getDynamicBoundingBox(...)` + `smoothRect(...)`
- **Angle utilities:** `analysis/AngleUtils.kt`
- **Smoothing:**
  - ROI EMA in `FrameProcessor`
  - Knee-angle EMA in `ExerciseAnalyzer`
  - Keypoint EMA helper in `PoseSmoother`

---

## 5. 🤖 Model Details

### MoveNet Lightning vs Thunder
- **Lightning**: smaller/faster, generally lower latency.
- **Thunder**: larger/slower, generally higher accuracy but can be too slow on CPU for strict real-time.

### Input size
- Input is resized to the model’s expected tensor shape (square), determined dynamically from the TFLite model input tensor.

### Output
- **17 keypoints** (single person), each keypoint includes:
  - \(y\), \(x\), and a confidence score.

---

## 6. ⚙️ Model Variants & Selection

### Variants
- **FP32**: full float model.
- **FP16**: half-precision weights.
- **INT8**: quantized weights/ops (often fastest on CPU/NNAPI; not supported by GPU delegate in this app).

### Switching models and delegates
The UI allows switching:
- **Models** via `ModelVariant` (Lightning/Thunder × FP32/FP16/INT8).
- **Delegates** via `DelegateType` (CPU / GPU / NNAPI).

### How `ModelVariant` maps to assets
- `ModelVariant` defines selectable variants.
- `ModelAssets.getModelPath(modelVariant)` maps them to asset filenames:
  - bundled FP32: `movenet_lightning.tflite`, `movenet_thunder.tflite`
  - Kaggle-downloaded singlepose FP16/INT8 assets for Lightning/Thunder.

---

## 7. ⚡ Optimization Techniques Implemented

### ROI (Region of Interest)
**External dynamic ROI (used when ROI toggle is on)**
- Bounding box from previous pose keypoints, padded by 25%.
- Requires at least 6 keypoints with score > 0.3; otherwise falls back to full frame.
- ROI rectangle EMA smoothing with `roiSmoothingAlpha = 0.7`.
- Resets ROI if detection fails to avoid using stale crops.

**MoveNet internal ROI (implemented but disabled in this pipeline)**
- Official square ROI from MoveNet example logic (torso visibility check + expansion ratios).

### Temporal Smoothing
- **Angle EMA** on knee angle in `ExerciseAnalyzer`:
  - parameter: `kneeAngleAlpha = 0.2`
  - reduces threshold jitter during rep counting
- **Keypoint EMA** utility in `PoseSmoother` (available for future integration).

### Frame Skipping
- When enabled, every other frame is skipped.
- Instead of showing an unannotated frame, the app **re-renders the last pose** on the new frame (`renderWithLastPose`) to keep visuals smooth.

### Quantization (evaluation)
- FP32/FP16/INT8 variants are compared and logged with the same metrics schema for analysis.

### Delegate Optimization
- **CPU**: multi-threaded TFLite.
- **GPU**: enabled only for non-INT8 models.
- **NNAPI**: enabled when safe; blacklisted on known problematic devices to avoid native crashes.

---

## 8. 🏋️ Rep Counting Logic

### Joints used
- Knee angle: HIP–KNEE–ANKLE (left/right; averaged if both valid).
- Back angle: SHOULDER–HIP–KNEE (using averaged left/right points).

### Thresholds and hysteresis
- Down threshold: **90°**
- Stand threshold: **160°**
- Minimum gap: **10 frames**

### State machine
- `isDown` becomes true when knee angle drops below 90°.
- A rep is counted when `isDown` is true and knee angle rises above 160°.

---

## 9. 🎯 Form Evaluation (IMPORTANT)

### Correct form rules
- **Back straightness**: back angle must be ≥ **140°**.
- **Depth cue**: “Go lower” when user is considered down but knee angle indicates insufficient depth.

### Confidence filtering
- Angles are computed only when required keypoints exceed `minKeypointScore = 0.2`.

---

## 10. 📊 Metrics & Logging System

### Metrics logged
- `latency_ms`: pipeline/inference latency per processed frame.
- `fps`: smoothed FPS.
- `confidence`: mean keypoint confidence.
- `ram_mb`: approximate used heap RAM.
- `model_size_mb`: model asset size.
- `rep_error`: |predictedReps − groundTruthReps|.
- `angle_jitter`: |kneeAngle_t − kneeAngle_{t−1}|.
- `roi_enabled`, `smoothing_enabled`, `frame_skip_enabled`: config flags (0/1).

### Why they matter
- Latency/FPS measure real-time feasibility.
- Confidence/jitter measure signal stability.
- RAM highlights performance risks (GC, memory pressure).
- Rep error measures functional correctness under different setups.

---

## 11. 🧪 Experiment Pipeline

### Automation
- `ExperimentSuite` defines:
  - model comparison runs (pipeline off)
  - pipeline ablation runs (ROI/smoothing/skip toggles)

### Execution
- Runs apply config → recreate interpreter safely → start session with run label → stop after 1000 frames.

### 1000 frames per run
- Enforced via `MAX_FRAMES = 1000` and an atomic processed-frame counter; session stops automatically when reached.

---

## 12. 📁 Data Storage

### CSV output location
Saved to:
- `getExternalFilesDir(null)/metrics/`

### File naming
- automated: `run_<timestamp>_<label>.csv`
- manual: `run_<timestamp>_<model>_<delegate>.csv`

---

## 13. 📈 Results & Comparison

### How comparisons are performed
- Run multiple configs and compare CSV columns (latency, FPS, confidence, jitter, rep error).

### Expected patterns (device-dependent)
- Lightning typically offers the best latency/FPS on CPU.
- Thunder can be too slow on CPU for smooth real-time.
- ROI/smoothing/skip provide trade-offs:
  - ROI can improve speed but can destabilize if tracking is poor.
  - Smoothing reduces jitter but adds lag.
  - Frame skipping reduces load but can miss fast transitions.

---

## 14. 🧠 Key Insights

- Real-time pose systems require balancing:
  - **throughput** (FPS),
  - **latency spikes** (p95),
  - **signal stability** (jitter),
  - and task correctness (rep error).
- Quantization and ROI can dramatically affect performance, but must be validated per device and exercise.

---

## 15. 🚀 Final Configuration

Best configuration should be chosen from CSV results on the target device. A common best-practice baseline for this pipeline is:
- **Model**: Lightning FP16/INT8 (whichever is stable and fastest)
- **Delegate**: CPU or NNAPI (if stable; avoid if device is problematic)
- **ROI**: ON if stable for your setup
- **Smoothing**: ON for rep stability
- **Frame skip**: ON only if FPS is otherwise insufficient

---

## 16. ⚠️ Limitations

- ROI can become unstable when the previous pose is wrong or occluded.
- Smoothing can add lag and change threshold crossings in a state machine.
- NNAPI/GPU stability varies across devices; some paths can crash at native level.
- Single-person only; no identity tracking.

---

## 17. 🔮 Future Improvements

- Add ROI sanity checks and tracking (e.g., Kalman filter) to prevent drift.
- Integrate keypoint smoothing before angle computation with configurable lag.
- Expand to multi-person models + tracking.
- Improve benchmark reporting (aggregate charts and in-app summaries).

---

## 18. 🎤 Conclusion

This project delivers a complete, real-time on-device pose estimation pipeline on Android, combining MoveNet inference with explainable exercise analytics and a CSV-based benchmarking framework. The system is designed to support rigorous evaluation of speed–accuracy–stability trade-offs across models, delegates, and pipeline optimizations, making it suitable for both academic reporting and portfolio demonstration.

