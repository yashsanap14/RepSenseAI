package com.android.test.repsenseai

import com.android.test.repsenseai.data.BodyScaleMetrics
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(manifest = Config.NONE)
class BodyScaleMetricsTest {

    @Test
    fun testArea() {
        val metrics = BodyScaleMetrics(
            maxTorsoYDistance = 10f,
            maxTorsoXDistance = 5f,
            maxBodyYDistance = 10f,
            maxBodyXDistance = 5f
        )
        assertEquals(50f, metrics.area(), 0.01f)
    }

    @Test
    fun testValidity() {
        val metrics = BodyScaleMetrics(
            maxTorsoYDistance = 10f,
            maxTorsoXDistance = 5f,
            maxBodyYDistance = 10f,
            maxBodyXDistance = 5f
        )
        assertTrue(metrics.isValid())
    }
}

