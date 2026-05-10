package com.android.test.repsenseai

import android.graphics.PointF
import com.android.test.repsenseai.data.JointPoint
import com.android.test.repsenseai.data.JointType
import com.android.test.repsenseai.data.PoseFrame
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(manifest = Config.NONE)
class PoseFrameTest {

    @Test
    fun testMeanConfidence() {
        val keypoints = listOf(
            JointPoint(JointType.NOSE, PointF().apply { x = 0.5f; y = 0.5f }, 0.8f),
            JointPoint(JointType.LEFT_EYE, PointF().apply { x = 0.4f; y = 0.4f }, 0.6f)
        )
        val pose = PoseFrame(keyPoints = keypoints, score = 1.0f)

        val mean = pose.meanConfidence()
        assertTrue(mean > 0)
    }

    @Test
    fun testIsValid() {
        val keypoints = List(10) { i ->
            JointPoint(JointType.fromInt(i % 17), PointF().apply { x = 0.5f; y = 0.5f }, 0.9f)
        }
        val pose = PoseFrame(keyPoints = keypoints, score = 1.0f)

        assertTrue(pose.isValid())
    }
}

