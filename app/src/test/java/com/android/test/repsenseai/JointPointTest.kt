package com.android.test.repsenseai

import android.graphics.PointF
import com.android.test.repsenseai.data.JointPoint
import com.android.test.repsenseai.data.JointType
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(manifest = Config.NONE)
class JointPointTest {

    @Test
    fun testReliability() {
        val p = PointF().apply { x = 0.5f; y = 0.5f }
        val point = JointPoint(JointType.NOSE, p, 0.9f)
        assertTrue(point.isReliable())
    }

    @Test
    fun testNormalization() {
        val p = PointF().apply { x = 50f; y = 100f }
        val point = JointPoint(JointType.NOSE, p, 0.8f)
        val normalized = point.normalized(100, 200)

        assertEquals(0.5f, normalized.coordinate.x, 0.01f)
        assertEquals(0.5f, normalized.coordinate.y, 0.01f)
    }
}

