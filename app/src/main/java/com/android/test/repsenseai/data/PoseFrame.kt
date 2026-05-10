package com.android.test.repsenseai.data


data class PoseFrame(
    var id: Int = -1, // default id is -1
    val keyPoints: List<JointPoint>,
    val score: Float
) {
    fun meanConfidence(): Float {
        if (keyPoints.isEmpty()) return 0f
        return keyPoints.map { it.score }.average().toFloat()
    }

    fun isValid(minConfidence: Float = 0.3f): Boolean {
        return keyPoints.count { it.score > minConfidence } >= 8
    }
}