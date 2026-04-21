package com.android.test.repsenseai.motion

import android.graphics.PointF
import com.android.test.repsenseai.data.BodyPart
import com.android.test.repsenseai.data.KeyPoint
import com.android.test.repsenseai.data.Person

/**
 * Exponential moving average smoothing for keypoints to reduce jitter.
 */
class PoseSmoother(
    private val alpha: Float = 0.6f,
    private val minScoreToUpdate: Float = 0.2f
) {
    private var previous: Map<BodyPart, PointF>? = null

    fun reset() {
        previous = null
    }

    fun smooth(person: Person): Person {
        val prev = previous
        val currentMap = HashMap<BodyPart, PointF>(17)
        val outKeyPoints = person.keyPoints.map { kp ->
            val prevPoint = prev?.get(kp.bodyPart)
            val cur = kp.coordinate
            val smoothed = if (prevPoint != null && kp.score >= minScoreToUpdate) {
                PointF(
                    alpha * cur.x + (1f - alpha) * prevPoint.x,
                    alpha * cur.y + (1f - alpha) * prevPoint.y
                )
            } else {
                PointF(cur.x, cur.y)
            }
            currentMap[kp.bodyPart] = smoothed
            KeyPoint(kp.bodyPart, smoothed, kp.score)
        }
        previous = currentMap
        return Person(id = person.id, keyPoints = outKeyPoints, score = person.score)
    }
}

