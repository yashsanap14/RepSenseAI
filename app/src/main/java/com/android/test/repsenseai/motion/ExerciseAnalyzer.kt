package com.android.test.repsenseai.motion

import android.graphics.PointF
import com.android.test.repsenseai.data.BodyPart
import com.android.test.repsenseai.data.Person
import kotlin.math.min

class ExerciseAnalyzer(
    private val squatDownThresholdDeg: Float = 90f,
    private val standThresholdDeg: Float = 160f,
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

    // Hysteresis rep counting
    private var isDown: Boolean = false
    private var frameIndex: Int = 0
    private var lastRepFrame: Int = -10_000
    private val minGapFrames: Int = 10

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

    fun analyze(person: Person?): Analysis {
        if (person == null) {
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

        val rawLeftKnee = kneeAngle(person, isLeft = true)
        val rawRightKnee = kneeAngle(person, isLeft = false)
        val rawKnee = when {
            rawLeftKnee != null && rawRightKnee != null -> (rawLeftKnee + rawRightKnee) / 2f
            rawLeftKnee != null -> rawLeftKnee
            else -> rawRightKnee
        }

        val back = backAngle(person)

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
        if (isDown && knee != null && knee > squatDownThresholdDeg) {
            feedback = "Go lower"
            formOk = false
        }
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

    private fun kp(person: Person, part: BodyPart): Pair<PointF, Float> {
        val k = person.keyPoints[part.position]
        return Pair(k.coordinate, k.score)
    }

    private fun kneeAngle(person: Person, isLeft: Boolean): Float? {
        val hip = if (isLeft) BodyPart.LEFT_HIP else BodyPart.RIGHT_HIP
        val knee = if (isLeft) BodyPart.LEFT_KNEE else BodyPart.RIGHT_KNEE
        val ankle = if (isLeft) BodyPart.LEFT_ANKLE else BodyPart.RIGHT_ANKLE
        val (a, sa) = kp(person, hip)
        val (b, sb) = kp(person, knee)
        val (c, sc) = kp(person, ankle)
        if (sa < minKeypointScore || sb < minKeypointScore || sc < minKeypointScore) return null
        return AngleUtils.angleDegrees(a, b, c)
    }

    /**
     * Back angle approximation: angle at HIP formed by SHOULDER - HIP - KNEE.
     */
    private fun backAngle(person: Person): Float? {
        val shoulder = averageIfPresent(person, BodyPart.LEFT_SHOULDER, BodyPart.RIGHT_SHOULDER) ?: return null
        val hip = averageIfPresent(person, BodyPart.LEFT_HIP, BodyPart.RIGHT_HIP) ?: return null
        val knee = averageIfPresent(person, BodyPart.LEFT_KNEE, BodyPart.RIGHT_KNEE) ?: return null
        return AngleUtils.angleDegrees(shoulder.first, hip.first, knee.first)
    }

    private fun averageIfPresent(person: Person, a: BodyPart, b: BodyPart): Pair<PointF, Float>? {
        val ka = person.keyPoints[a.position]
        val kb = person.keyPoints[b.position]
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

