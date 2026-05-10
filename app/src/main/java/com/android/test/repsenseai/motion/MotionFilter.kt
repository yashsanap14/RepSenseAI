package com.android.test.repsenseai.motion

import android.graphics.PointF
import com.android.test.repsenseai.data.JointPoint
import com.android.test.repsenseai.data.JointType
import com.android.test.repsenseai.data.PoseFrame


class MotionFilter(
    private val alpha: Float = 0.6f,
    private val minScoreToUpdate: Float = 0.2f
) {
    private var previous: Map<JointType, PointF>? = null

    fun reset() {
        previous = null
    }

    fun smooth(frame: PoseFrame): PoseFrame {
        val prev = previous
        val currentMap = HashMap<JointType, PointF>(17)
        val outKeyPoints = frame.keyPoints.map { kp ->
            val prevPoint = prev?.get(kp.jointType)
            val cur = kp.coordinate
            val smoothed = if (prevPoint != null && kp.score >= minScoreToUpdate) {
                PointF(
                    alpha * cur.x + (1f - alpha) * prevPoint.x,
                    alpha * cur.y + (1f - alpha) * prevPoint.y
                )
            } else {
                PointF(cur.x, cur.y)
            }
            currentMap[kp.jointType] = smoothed
            JointPoint(kp.jointType, smoothed, kp.score)
        }
        previous = currentMap
        return PoseFrame(id = frame.id, keyPoints = outKeyPoints, score = frame.score)
    }
}

