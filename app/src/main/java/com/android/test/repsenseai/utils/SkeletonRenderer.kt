package com.android.test.repsenseai

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import com.android.test.repsenseai.data.JointType
import com.android.test.repsenseai.data.PoseFrame

object PoseVisualizer {
    /** Radius of circle used to draw keypoints.  */
    private const val CIRCLE_RADIUS = 3f //6f

    /** Width of line used to connected two keypoints.  */
    private const val LINE_WIDTH = 2f //4f

    /** Pair of keypoints to draw lines between.  */
    private val bodyJoints = listOf(
        Pair(JointType.NOSE, JointType.LEFT_EYE),
        Pair(JointType.NOSE, JointType.RIGHT_EYE),
        Pair(JointType.LEFT_EYE, JointType.LEFT_EAR),
        Pair(JointType.RIGHT_EYE, JointType.RIGHT_EAR),
        Pair(JointType.NOSE, JointType.LEFT_SHOULDER),
        Pair(JointType.NOSE, JointType.RIGHT_SHOULDER),
        Pair(JointType.LEFT_SHOULDER, JointType.LEFT_ELBOW),
        Pair(JointType.LEFT_ELBOW, JointType.LEFT_WRIST),
        Pair(JointType.RIGHT_SHOULDER, JointType.RIGHT_ELBOW),
        Pair(JointType.RIGHT_ELBOW, JointType.RIGHT_WRIST),
        Pair(JointType.LEFT_SHOULDER, JointType.RIGHT_SHOULDER),
        Pair(JointType.LEFT_SHOULDER, JointType.LEFT_HIP),
        Pair(JointType.RIGHT_SHOULDER, JointType.RIGHT_HIP),
        Pair(JointType.LEFT_HIP, JointType.RIGHT_HIP),
        Pair(JointType.LEFT_HIP, JointType.LEFT_KNEE),
        Pair(JointType.LEFT_KNEE, JointType.LEFT_ANKLE),
        Pair(JointType.RIGHT_HIP, JointType.RIGHT_KNEE),
        Pair(JointType.RIGHT_KNEE, JointType.RIGHT_ANKLE)
    )

    // Draw line and point indicate body pose
    fun drawBodyKeypoints(
        input: Bitmap,
        persons: List<PoseFrame>
    ): Bitmap {
        val paintCircle = Paint().apply {
            strokeWidth = CIRCLE_RADIUS
            color = Color.RED
            style = Paint.Style.FILL
        }
        val paintLine = Paint().apply {
            strokeWidth = LINE_WIDTH
            color = Color.GREEN // Color.RED
            style = Paint.Style.STROKE
        }

        val output = input.copy(Bitmap.Config.ARGB_8888, true)
        val originalSizeCanvas = Canvas(output)
        persons.forEach { person ->
            bodyJoints.forEach { (a, b) ->
                val pointA = person.keyPoints[a.position].coordinate
                val pointB = person.keyPoints[b.position].coordinate
                originalSizeCanvas.drawLine(pointA.x, pointA.y, pointB.x, pointB.y, paintLine)
            }
            person.keyPoints.forEach { point ->
                originalSizeCanvas.drawCircle(
                    point.coordinate.x,
                    point.coordinate.y,
                    CIRCLE_RADIUS,
                    paintCircle
                )
            }
        }
        return output
    }
}