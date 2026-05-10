package com.android.test.repsenseai.data

data class BodyScaleMetrics(
    val maxTorsoYDistance: Float,
    val maxTorsoXDistance: Float,
    val maxBodyYDistance: Float,
    val maxBodyXDistance: Float
) {
    fun area(): Float {
        return maxBodyXDistance * maxBodyYDistance
    }

    fun isValid(): Boolean {
        return maxBodyXDistance > 0f && maxBodyYDistance > 0f
    }
}