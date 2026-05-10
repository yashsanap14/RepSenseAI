package com.android.test.repsenseai.motion

import android.graphics.PointF
import com.android.test.repsenseai.data.JointType
import com.android.test.repsenseai.data.PoseFrame
import kotlin.math.min

class RepTracker(
    // Loosened defaults to improve real-world rep detection:
    // - "down" triggers earlier (users often don't reach a perfect 90° knee angle)
    // - "stand" triggers slightly earlier to avoid requiring a full lockout every time
    private val squatDownThresholdDeg: Float = 120f,
    private val standThresholdDeg: Float = 155f,
    private val backStraightThresholdDeg: Float = 140f,
    private val minKeypointScore: Float = 0.2f
) {
    data class Analysis(
        val kneeAngleDeg: Float?,
        val backAngleDeg: Float?,
        val stateLabel: String,
        val reps: Int,
        val feedback: String?,
        val isFormOk: Boolean,
        val repJustCounted: Boolean
    )

    data class Summary(
        val totalReps: Int,
        val goodReps: Int,
        val badReps: Int,
        val avgDepthDeg: Float?
    )

    private var reps: Int = 0

    // Rep-quality tracking
    private var currentRepMinKnee: Float = 180f
    private var currentRepMinBack: Float = 180f
    private var depthSum = 0f
    private var depthCount = 0
    private var goodReps = 0
    private var badReps = 0

    /** When false, knee/back angles are still computed for display but reps are not counted. */
    private var repCountingEnabled: Boolean = false
    private var angleSmoothingEnabled: Boolean = false
    private var prevSmoothedKneeAngle: Float? = null
    private val kneeAngleAlpha = 0.2f
    private var prevKneeAngleForSpeed: Float? = null

    // Hysteresis rep counting
    private var isDown: Boolean = false
    private var frameIndex: Int = 0
    private var lastRepFrame: Int = -10_000
    // Reduced gap to count reps more responsively at moderate FPS.
    private val minGapFrames: Int = 6

    fun setRepCountingEnabled(enabled: Boolean) {
        repCountingEnabled = enabled
    }

    fun setAngleSmoothingEnabled(enabled: Boolean) {
        angleSmoothingEnabled = enabled
        prevSmoothedKneeAngle = null
    }

    fun reset() {
        reps = 0
        currentRepMinKnee = 180f
        currentRepMinBack = 180f
        depthSum = 0f
        depthCount = 0
        goodReps = 0
        badReps = 0
        isDown = false
        frameIndex = 0
        lastRepFrame = -10_000
        prevSmoothedKneeAngle = null
    }

    fun summary(): Summary {
        val avgDepth = if (depthCount > 0) depthSum / depthCount else null
        return Summary(
            totalReps = reps,
            goodReps = goodReps,
            badReps = badReps,
            avgDepthDeg = avgDepth
        )
    }

    fun analyze(frame: PoseFrame?): Analysis {
        if (frame == null) {
            return Analysis(
                kneeAngleDeg = null,
                backAngleDeg = null,
                stateLabel = "No person",
                reps = reps,
                feedback = null,
                isFormOk = true,
                repJustCounted = false
            )
        }

        val rawLeftKnee = kneeAngle(frame, isLeft = true)
        val rawRightKnee = kneeAngle(frame, isLeft = false)
        val rawKnee = when {
            rawLeftKnee != null && rawRightKnee != null -> (rawLeftKnee + rawRightKnee) / 2f
            rawLeftKnee != null -> rawLeftKnee
            else -> rawRightKnee
        }

        val back = backAngle(frame)

        // Angle-based smoothing (EMA) on knee angle only
        val knee = if (rawKnee == null) {
            prevSmoothedKneeAngle = null
            null
        } else {
            val prev = prevSmoothedKneeAngle
            val smoothed = if (angleSmoothingEnabled && prev != null) {
                kneeAngleAlpha * rawKnee + (1f - kneeAngleAlpha) * prev
            } else {
                rawKnee
            }
            prevSmoothedKneeAngle = smoothed
            smoothed
        }

        if (!repCountingEnabled) {
            var stateLabel = "Standing"
            if (knee != null) {
                if (knee < squatDownThresholdDeg) stateLabel = "Squat Down"
                if (knee > standThresholdDeg) stateLabel = "Standing"
            }
            var feedback: String? = null
            var formOk = true
            if (back != null && back < backStraightThresholdDeg) {
                feedback = "Keep back straight"
                formOk = false
            }
            return Analysis(
                kneeAngleDeg = knee,
                backAngleDeg = back,
                stateLabel = stateLabel,
                reps = reps,
                feedback = feedback,
                isFormOk = formOk,
                repJustCounted = false
            )
        }

        var repJustCounted = false
        var stateLabel = "Standing"
        var feedback: String? = null
        var formOk = true

        frameIndex += 1

        if (knee != null) {
            currentRepMinKnee = min(currentRepMinKnee, knee)
        }
        if (back != null) {
            currentRepMinBack = min(currentRepMinBack, back)
        }

        // Hysteresis rep counting with minimum gap
        if (knee != null) {
            if (!isDown && knee < squatDownThresholdDeg) {
                isDown = true
            }
            if (isDown && knee > standThresholdDeg) {
                if (frameIndex - lastRepFrame > minGapFrames) {
                    reps += 1
                    repJustCounted = true
                    lastRepFrame = frameIndex

                    val goodDepth = currentRepMinKnee < squatDownThresholdDeg
                    val goodBack = currentRepMinBack >= backStraightThresholdDeg
                    if (goodDepth && goodBack) goodReps += 1 else badReps += 1

                    depthSum += currentRepMinKnee
                    depthCount += 1

                    currentRepMinKnee = 180f
                    currentRepMinBack = 180f
                }
                isDown = false
            }
        }

        // Feedback rules (basic)
        // Speed cue: large per-frame knee-angle jumps usually indicate fast/jerky motion or unstable detection.
        if (knee != null) {
            val prev = prevKneeAngleForSpeed
            if (prev != null) {
                val delta = kotlin.math.abs(knee - prev)
                if (delta > 22f) {
                    feedback = "Go slow"
                    formOk = false
                }
            }
            prevKneeAngleForSpeed = knee
        } else {
            prevKneeAngleForSpeed = null
        }

        // Depth cue
        if (feedback == null && isDown && knee != null && knee > squatDownThresholdDeg) {
            feedback = "Go lower"
            formOk = false
        }

        // Lockout cue (encourage full stand)
        if (feedback == null && !isDown && knee != null && knee in (squatDownThresholdDeg..standThresholdDeg)) {
            feedback = "Stand tall"
            formOk = false
        }

        // Back posture cue
        if (back != null && back < backStraightThresholdDeg) {
            feedback = if (feedback == null) "Keep back straight" else "$feedback • Keep back straight"
            formOk = false
        }

        if (knee != null) {
            if (knee < squatDownThresholdDeg) stateLabel = "Squat Down"
            if (knee > standThresholdDeg) stateLabel = "Standing"
        }

        return Analysis(
            kneeAngleDeg = knee,
            backAngleDeg = back,
            stateLabel = stateLabel,
            reps = reps,
            feedback = feedback,
            isFormOk = formOk,
            repJustCounted = repJustCounted
        )
    }

    private fun kp(frame: PoseFrame, part: JointType): Pair<PointF, Float> {
        val k = frame.keyPoints[part.position]
        return Pair(k.coordinate, k.score)
    }

    private fun kneeAngle(frame: PoseFrame, isLeft: Boolean): Float? {
        val hip = if (isLeft) JointType.LEFT_HIP else JointType.RIGHT_HIP
        val knee = if (isLeft) JointType.LEFT_KNEE else JointType.RIGHT_KNEE
        val ankle = if (isLeft) JointType.LEFT_ANKLE else JointType.RIGHT_ANKLE
        val (a, sa) = kp(frame, hip)
        val (b, sb) = kp(frame, knee)
        val (c, sc) = kp(frame, ankle)
        if (sa < minKeypointScore || sb < minKeypointScore || sc < minKeypointScore) return null
        return KinematicsUtils.angleDegrees(a, b, c)
    }

    /**
     * Back angle approximation: angle at HIP formed by SHOULDER - HIP - KNEE.
     */
    private fun backAngle(frame: PoseFrame): Float? {
        val shoulder = averageIfPresent(frame, JointType.LEFT_SHOULDER, JointType.RIGHT_SHOULDER) ?: return null
        val hip = averageIfPresent(frame, JointType.LEFT_HIP, JointType.RIGHT_HIP) ?: return null
        val knee = averageIfPresent(frame, JointType.LEFT_KNEE, JointType.RIGHT_KNEE) ?: return null
        return KinematicsUtils.angleDegrees(shoulder.first, hip.first, knee.first)
    }

    private fun averageIfPresent(frame: PoseFrame, a: JointType, b: JointType): Pair<PointF, Float>? {
        val ka = frame.keyPoints[a.position]
        val kb = frame.keyPoints[b.position]
        if (ka.score < minKeypointScore || kb.score < minKeypointScore) return null
        return Pair(
            PointF(
                (ka.coordinate.x + kb.coordinate.x) / 2f,
                (ka.coordinate.y + kb.coordinate.y) / 2f
            ),
            (ka.score + kb.score) / 2f
        )
    }
}

