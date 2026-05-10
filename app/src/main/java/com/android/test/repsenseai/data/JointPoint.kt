package com.android.test.repsenseai.data

import android.graphics.PointF

data class JointPoint(val jointType: JointType, var coordinate: PointF, val score: Float) {
    fun isReliable(threshold: Float = 0.3f): Boolean {
        return score > threshold
    }

    fun normalized(width: Int, height: Int): JointPoint {
        val safeW = width.coerceAtLeast(1)
        val safeH = height.coerceAtLeast(1)
        return JointPoint(
            jointType = jointType,
            coordinate = PointF(coordinate.x / safeW.toFloat(), coordinate.y / safeH.toFloat()),
            score = score
        )
    }
}