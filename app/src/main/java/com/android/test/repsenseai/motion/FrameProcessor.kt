package com.android.test.repsenseai.motion

import android.graphics.Bitmap
import android.graphics.Rect
import android.graphics.RectF
import android.os.SystemClock
import com.android.test.repsenseai.data.BodyPart
import com.android.test.repsenseai.data.KeyPoint
import com.android.test.repsenseai.data.Person
import com.android.test.repsenseai.inference.InferenceEngine

class FrameProcessor(
    private val detector: InferenceEngine,
    private val smoother: PoseSmoother = PoseSmoother(alpha = 0.6f),
    private val analyzer: ExerciseAnalyzer = ExerciseAnalyzer(),
    private val inferenceMaxSize: Int = 256
) {
    data class Result(
        val annotatedBitmap: Bitmap,
        val analysis: ExerciseAnalyzer.Analysis,
        val fps: Float,
        val latencyMs: Float,
        val confidence: Float,
        val meanKeypointConfidence: Float
    )

    private var lastFpsWindowStartMs: Long = 0L
    private var framesInWindow: Int = 0
    private var fps: Float = 0f
    private var useROI: Boolean = false
    private var temporalSmoothingEnabled: Boolean = false
    private var previousPersonForRoi: Person? = null
    private var smoothedRoiRect: RectF? = null
    private val roiSmoothingAlpha = 0.7f
    private var lastPersonForOverlay: Person? = null
    private var lastAnalysisForOverlay: ExerciseAnalyzer.Analysis? = null

    fun reset() {
        smoother.reset()
        analyzer.reset()
        lastFpsWindowStartMs = 0L
        framesInWindow = 0
        fps = 0f
        previousPersonForRoi = null
        smoothedRoiRect = null
        lastPersonForOverlay = null
        lastAnalysisForOverlay = null
    }

    fun setUseROI(enabled: Boolean) {
        if (useROI == enabled) return
        useROI = enabled
        // We'll do dynamic ROI externally; disable MoveNet's internal square ROI tracking.
        detector.setUseROI(false)
        detector.resetCropRegion()
        smoother.reset()
        previousPersonForRoi = null
        smoothedRoiRect = null
    }

    fun setTemporalSmoothingEnabled(enabled: Boolean) {
        if (temporalSmoothingEnabled == enabled) return
        temporalSmoothingEnabled = enabled
        // Angle-based smoothing is handled inside ExerciseAnalyzer now.
        analyzer.setAngleSmoothingEnabled(enabled)
    }

    /**
     * Rep counting runs only while enabled (metrics session active). Enabling resets squat state/reps.
     */
    fun setRepCountingEnabled(enabled: Boolean) {
        if (enabled) {
            analyzer.reset()
        }
        analyzer.setRepCountingEnabled(enabled)
    }

    fun isROIEnabled(): Boolean = useROI

    fun summary(): ExerciseAnalyzer.Summary = analyzer.summary()

    /**
     * For frame skipping: reuse the last inferred pose/analysis and just re-render on the new frame.
     * Returns null if we haven't inferred a pose yet.
     */
    fun renderWithLastPose(frame: Bitmap): Bitmap? {
        val person = lastPersonForOverlay ?: return null
        val analysis = lastAnalysisForOverlay ?: return null
        val roiRect: RectF? = if (useROI) smoothedRoiRect else null
        return DrawingUtils.drawAnnotatedFrame(
            baseFrame = frame,
            person = person,
            analysis = analysis,
            showAngles = true,
            roiRectPixels = roiRect
        )
    }

    fun processFrame(frame: Bitmap): Result {
        val startNs = SystemClock.elapsedRealtimeNanos()

        // Dynamic ROI (non-square): crop around previous person's keypoints, then resize for inference.
        val (sourceBitmap, offsetX, offsetY) = if (useROI && previousPersonForRoi != null) {
            val rect = getDynamicBoundingBox(previousPersonForRoi!!, frame.width, frame.height)
            val smoothed = smoothRect(rect, frame.width, frame.height)
            val cropped = Bitmap.createBitmap(
                frame,
                smoothed.left.toInt(),
                smoothed.top.toInt(),
                smoothed.width().toInt().coerceAtLeast(1),
                smoothed.height().toInt().coerceAtLeast(1)
            )
            Triple(cropped, smoothed.left, smoothed.top)
        } else {
            Triple(frame, 0f, 0f)
        }

        val (inferenceBitmap, scaleX, scaleY) = resizeForInference(sourceBitmap, inferenceMaxSize)

        val persons = detector.estimatePoses(inferenceBitmap)
        val person = persons.firstOrNull()
        val mappedToCrop = person?.let { mapPersonToFrame(it, scaleX, scaleY) }
        val mappedPerson = mappedToCrop?.let { mapPersonFromCropToFrame(it, offsetX, offsetY) }
        val personForAnalysis = mappedPerson

        val analysis = analyzer.analyze(personForAnalysis)
        val confidence = personForAnalysis?.score ?: 0f
        val meanKeypointConfidence = personForAnalysis?.keyPoints?.map { it.score }?.average()?.toFloat() ?: 0f

        // Update ROI state
        if (personForAnalysis != null) {
            previousPersonForRoi = personForAnalysis
        } else {
            // Reset ROI if detection fails
            previousPersonForRoi = null
            smoothedRoiRect = null
        }

        // FPS (processed frames, not camera frames)
        val nowMs = SystemClock.elapsedRealtime()
        if (lastFpsWindowStartMs == 0L) lastFpsWindowStartMs = nowMs
        framesInWindow += 1
        val dt = nowMs - lastFpsWindowStartMs
        if (dt >= 1000L) {
            fps = framesInWindow * 1000f / dt.toFloat()
            framesInWindow = 0
            lastFpsWindowStartMs = nowMs
        }

        val latencyMs = (SystemClock.elapsedRealtimeNanos() - startNs) / 1_000_000f

        val roiRect: RectF? = if (useROI) smoothedRoiRect else null
        val annotated = DrawingUtils.drawAnnotatedFrame(
            baseFrame = frame,
            person = personForAnalysis,
            analysis = analysis,
            showAngles = true,
            roiRectPixels = roiRect
        )

        // Cache for frame skipping overlay reuse
        lastPersonForOverlay = personForAnalysis
        lastAnalysisForOverlay = analysis

        return Result(
            annotatedBitmap = annotated,
            analysis = analysis,
            fps = fps,
            latencyMs = latencyMs,
            confidence = confidence,
            meanKeypointConfidence = meanKeypointConfidence
        )
    }

    private data class ResizeResult(val bmp: Bitmap, val scaleX: Float, val scaleY: Float)

    private fun resizeForInference(frame: Bitmap, maxSize: Int): ResizeResult {
        val w = frame.width
        val h = frame.height
        val scale = if (maxOf(w, h) > maxSize) {
            maxSize.toFloat() / maxOf(w, h).toFloat()
        } else {
            1f
        }
        val newW = (w * scale).toInt().coerceAtLeast(1)
        val newH = (h * scale).toInt().coerceAtLeast(1)
        val resized = if (newW != w || newH != h) {
            Bitmap.createScaledBitmap(frame, newW, newH, true)
        } else {
            frame
        }
        val scaleX = w.toFloat() / resized.width.toFloat()
        val scaleY = h.toFloat() / resized.height.toFloat()
        return ResizeResult(resized, scaleX, scaleY)
    }

    private fun mapPersonToFrame(person: Person, scaleX: Float, scaleY: Float): Person {
        val outKeyPoints = person.keyPoints.map { kp ->
            val p = kp.coordinate
            KeyPoint(
                bodyPart = kp.bodyPart,
                coordinate = android.graphics.PointF(p.x * scaleX, p.y * scaleY),
                score = kp.score
            )
        }
        return Person(id = person.id, keyPoints = outKeyPoints, score = person.score)
    }

    private fun mapPersonFromCropToFrame(person: Person, offsetX: Float, offsetY: Float): Person {
        val outKeyPoints = person.keyPoints.map { kp ->
            val p = kp.coordinate
            KeyPoint(
                bodyPart = kp.bodyPart,
                coordinate = android.graphics.PointF(p.x + offsetX, p.y + offsetY),
                score = kp.score
            )
        }
        return Person(id = person.id, keyPoints = outKeyPoints, score = person.score)
    }

    private fun getDynamicBoundingBox(person: Person, width: Int, height: Int): RectF {
        val validKeypoints = person.keyPoints.filter { it.score > 0.3f }
        if (validKeypoints.size < 6) {
            return RectF(0f, 0f, width.toFloat(), height.toFloat())
        }
        // Keypoints are already in pixel coordinates in this pipeline.
        val xs = validKeypoints.map { it.coordinate.x }
        val ys = validKeypoints.map { it.coordinate.y }
        val minX = xs.minOrNull() ?: 0f
        val maxX = xs.maxOrNull() ?: width.toFloat()
        val minY = ys.minOrNull() ?: 0f
        val maxY = ys.maxOrNull() ?: height.toFloat()
        val padX = (maxX - minX) * 0.25f
        val padY = (maxY - minY) * 0.25f
        return RectF(
            (minX - padX).coerceAtLeast(0f),
            (minY - padY).coerceAtLeast(0f),
            (maxX + padX).coerceAtMost(width.toFloat()),
            (maxY + padY).coerceAtMost(height.toFloat())
        )
    }

    private fun smoothRect(current: RectF, width: Int, height: Int): RectF {
        val prev = smoothedRoiRect
        val out = if (prev == null) {
            RectF(current)
        } else {
            RectF(
                roiSmoothingAlpha * current.left + (1f - roiSmoothingAlpha) * prev.left,
                roiSmoothingAlpha * current.top + (1f - roiSmoothingAlpha) * prev.top,
                roiSmoothingAlpha * current.right + (1f - roiSmoothingAlpha) * prev.right,
                roiSmoothingAlpha * current.bottom + (1f - roiSmoothingAlpha) * prev.bottom
            )
        }
        // Clamp and ensure valid box
        out.left = out.left.coerceAtLeast(0f)
        out.top = out.top.coerceAtLeast(0f)
        out.right = out.right.coerceAtMost(width.toFloat()).coerceAtLeast(out.left + 1f)
        out.bottom = out.bottom.coerceAtMost(height.toFloat()).coerceAtLeast(out.top + 1f)
        smoothedRoiRect = out
        return out
    }
}

