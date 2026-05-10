# RepSenseAI

**Real-time, on-device pose estimation and rep counting for strength training — built on Android with MoveNet + TensorFlow Lite.**

RepSenseAI turns a phone's camera into a live workout assistant. It captures camera frames, runs MoveNet SinglePose entirely on-device, tracks 17 body keypoints, computes joint angles, counts squat reps, gives basic form feedback, and logs detailed performance metrics — all without sending a single frame to a server.

The project is also a study of **edge-AI engineering trade-offs**: model precision, hardware delegates (CPU/GPU/NNAPI), region-of-interest cropping, temporal smoothing, frame skipping, and confidence filtering are all switchable knobs with measured impact.

---

## Features

- **Real-time pose estimation** — MoveNet SinglePose (Lightning + Thunder) via TensorFlow Lite.
- **Multiple model variants** — FP32, FP16, and INT8 builds of both Lightning and Thunder.
- **Pluggable execution backends** — CPU (4-thread), GPU delegate, and NNAPI, with safe fallback when a delegate is unsupported on the current device.
- **Squat rep counter** — knee-angle hysteresis state machine, robust to noise.
- **Form feedback** — "Go lower", "Stand tall", "Keep back straight", "Go slow".
- **Skeleton overlay** — 17-keypoint skeleton + live joint angles drawn on the camera preview.
- **Pipeline optimizations**, individually toggleable from the UI:
  - Dynamic Region-of-Interest (ROI) cropping with smoothed bounding boxes.
  - Exponential-moving-average (EMA) smoothing on keypoints, ROI, and knee angle.
  - Confidence-based pose validity gates.
  - Frame skipping with overlay reuse for visually smooth previews.
- **Built-in benchmark harness** — runs scripted 1,000-frame experiments and writes per-frame CSV traces (latency, FPS, p95, RAM, model size, confidence, angle jitter, rep error).
- **Defensive delegate logic** — INT8+GPU is blocked, NNAPI is blacklisted on devices known to crash, and any delegate-creation failure transparently falls back to CPU.

---

## How It Works

```
 Camera2 ──► StreamProcessor ──► ImageConverter ──► MotionPipeline ─┐
                                                                    │
                              ┌─── PoseInferenceEngine (TFLite) ◄───┘
                              │      (CPU / GPU / NNAPI)
                              ▼
                          PoseFrame  ──► MotionFilter (EMA smoothing)
                              │
                              ▼
                          RepTracker (angles, hysteresis, feedback)
                              │
                              ▼
                          OverlayRenderer ──► SurfaceView
                              │
                              ▼
                          PerformanceLogger ──► CSV
```

1. `StreamProcessor` opens the back camera (Camera2, 640×480, YUV_420_888) and emits frames.
2. `ImageConverter` converts YUV → RGB and rotates for portrait display.
3. `MotionPipeline` orchestrates the per-frame pipeline: ROI crop → resize → inference → keypoint mapping → smoothing → rep analysis → overlay.
4. `PoseInferenceEngine` runs MoveNet on the chosen delegate and returns 17 `(y, x, score)` keypoints.
5. `RepTracker` computes knee/back angles via `KinematicsUtils` and updates the squat state machine.
6. `OverlayRenderer` draws skeleton, angles, ROI box, and feedback text.
7. `PerformanceLogger` buffers per-frame metrics and flushes them to CSV.

---

## Architecture

The codebase is split into small, single-responsibility packages under `app/src/main/java/com/android/test/repsenseai/`:

| Package | Key classes | Responsibility |
| --- | --- | --- |
| `core` | `StreamProcessor` | Camera2 capture and frame delivery. |
| `utils` | `ImageConverter`, `SkeletonRenderer` | YUV→RGB conversion, skeleton drawing helpers. |
| `inference` | `PoseEstimatorCore`, `PoseInferenceEngine`, `ModelProfile` | TFLite interpreter, delegate selection, model loading, ROI logic. |
| `motion` | `MotionPipeline`, `RepTracker`, `MotionFilter`, `KinematicsUtils`, `OverlayRenderer` | Pose post-processing, rep counting, smoothing, angle math, overlay. |
| `data` | `PoseFrame`, `JointPoint`, `JointType`, `BodyScaleMetrics` | Pose / keypoint data classes used across the pipeline. |
| `logging` | `PerformanceLogger` | Buffered CSV writer for benchmarks. |
| `experiment` | `BenchmarkConfig` | Declarative configs for automated benchmark suites. |
| `ui` | `MainScreen` (`PoseDashboard`) | Activity, controls, model/delegate selection, run sessions. |

---

## Optimization Knobs (and Why They Matter)

| Knob | What it does | Trade-off |
| --- | --- | --- |
| **Model variant** (Lightning vs. Thunder, FP32/FP16/INT8) | Picks accuracy vs. latency vs. file size. | INT8 is smallest but cannot run on the GPU delegate. |
| **Delegate** (CPU / GPU / NNAPI) | Which hardware runs the model. | GPU rejects INT8; NNAPI is device-dependent and blacklisted on `SM-G990*`. |
| **Dynamic ROI** | Crops a tight box around the person before inference. | Needs smoothing + reset logic, otherwise it drifts on fast motion. |
| **EMA smoothing** | Stabilizes keypoints (α = 0.6), ROI box (α = 0.7), and knee angle (α = 0.2). | Too much smoothing adds latency; low-confidence joints are skipped. |
| **Frame skipping** | Skips inference on alternate frames; redraws the last overlay on the live preview. | Pose updates pause briefly — can miss fast transitions at the bottom of a squat. |
| **Confidence gates** | Requires ≥8/17 keypoints above 0.3 for a frame to be valid; ROI needs ≥6. | Better to say nothing than give wrong feedback. |

---

## Models

The app ships several MoveNet TFLite assets in `app/src/main/assets/`:

| File | Variant | Size |
| --- | --- | --- |
| `movenet_lightning.tflite` | Lightning (bundled) | 4.54 MB |
| `movenet_singlepose_lightning_fp16.tflite` | Lightning FP16 | 4.54 MB |
| `movenet_singlepose_lightning_int8.tflite` | Lightning INT8 | 2.76 MB |
| `movenet_thunder.tflite` | Thunder (bundled) | 12.00 MB |
| `movenet_singlepose_thunder_fp16.tflite` | Thunder FP16 | 12.00 MB |
| `movenet_singlepose_thunder_int8.tflite` | Thunder INT8 | 6.80 MB |

> The bundled `*_lightning.tflite` and `*_thunder.tflite` files are byte-identical in size to the FP16 downloads, so the "FP32" label is inherited from the original sample naming rather than verified precision.

---

## Tech Stack

- **Language:** Kotlin
- **UI:** Android Views + `SurfaceView` for low-latency drawing
- **Camera:** Camera2 API
- **ML runtime:** TensorFlow Lite 2.14.0 (`tensorflow-lite`, `tensorflow-lite-gpu`, `tensorflow-lite-support`)
- **Models:** Google MoveNet SinglePose (Lightning + Thunder)
- **Min SDK:** 24 · **Target/Compile SDK:** 35 · **Java/Kotlin target:** 11
- **Tests:** JUnit + Robolectric

---

## Getting Started

### Prerequisites

- Android Studio Ladybug or newer
- Android SDK 35
- A physical Android device (API 24+) with a back camera — emulators are not recommended for real-time pose work
- A `local.properties` file with your SDK path:

  ```properties
  sdk.dir=/path/to/Android/sdk
  ```

### Build & Run

```bash
git clone https://github.com/yashsanap14/RepSenseAI.git
cd RepSenseAI
./gradlew :app:assembleDebug
./gradlew :app:installDebug
```

Or simply open the project in Android Studio and click **Run**.

When the app launches, grant the camera permission. Use the bottom sheet to switch model, delegate, and pipeline toggles. Tap **Start Session** to begin logging metrics, or run an automated benchmark suite to sweep configurations.

### Running Tests

```bash
./gradlew :app:testDebugUnitTest
```

Unit tests cover `PoseFrame`, `JointPoint`, and `BodyScaleMetrics` validation logic.

---

## Permissions

- `android.permission.CAMERA` — required for the live preview and inference.
- `android.permission.WRITE_EXTERNAL_STORAGE` — used by `PerformanceLogger` to write CSV traces (legacy storage on older devices).

---

## Project Layout

```
RepSenseAI/
├── app/
│   ├── src/main/
│   │   ├── assets/              # MoveNet TFLite models
│   │   ├── java/com/android/test/repsenseai/
│   │   │   ├── core/            # Camera capture
│   │   │   ├── data/            # Pose data classes
│   │   │   ├── experiment/      # Benchmark configs
│   │   │   ├── inference/       # TFLite engine + delegates
│   │   │   ├── logging/         # CSV metrics
│   │   │   ├── motion/          # Pipeline, smoothing, rep logic
│   │   │   ├── ui/              # Activity / dashboard
│   │   │   └── utils/           # Image + drawing helpers
│   │   ├── res/                 # Layouts, themes, drawables
│   │   └── AndroidManifest.xml
│   └── src/test/                # Unit tests
├── gradle/                      # Gradle wrapper + version catalog
├── build.gradle
├── settings.gradle
└── README.md
```

---

## Roadmap

- Adaptive per-joint smoothing
- Optical-flow / Kalman-based ROI tracker
- Additional exercises (push-ups, lunges, deadlifts)
- MoveNet MultiPose support
- Cross-device benchmark dashboard

---

## Acknowledgements

- Google's [MoveNet](https://www.tensorflow.org/hub/tutorials/movenet) SinglePose Lightning and Thunder models.
- TensorFlow Lite team for the on-device inference runtime, GPU delegate, and NNAPI delegate.
- The original Android pose-estimation sample that seeded the project structure.

---

## License

Distributed under the [MIT License](LICENSE). See `LICENSE` for details.
