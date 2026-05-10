package com.android.test.repsenseai.motion

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.PointF
import android.graphics.RectF
import com.android.test.repsenseai.data.JointType
import com.android.test.repsenseai.data.PoseFrame
import kotlin.math.roundToInt

object OverlayRenderer {
    private const val ANGLE_TEXT_SIZE = 34f

    // Skeleton
    private const val JOINT_RADIUS = 7f
    private const val SKELETON_STROKE = 4f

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

    // Reusable paints (avoid allocating every frame)
    private val anglePaint = Paint().apply {
        isAntiAlias = true
        color = Color.WHITE
        textSize = ANGLE_TEXT_SIZE
        style = Paint.Style.FILL
        setShadowLayer(4f, 0f, 0f, Color.BLACK)
    }
    private val skeletonLinePaint = Paint().apply {
        isAntiAlias = true
        strokeWidth = SKELETON_STROKE
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
        color = Color.GREEN
    }
    private val jointPaint = Paint().apply {
        isAntiAlias = true
        style = Paint.Style.FILL
        color = Color.WHITE
    }
    private val roiPaint = Paint().apply {
        isAntiAlias = true
        style = Paint.Style.STROKE
        strokeWidth = 3f
        color = Color.argb(220, 255, 235, 59) // amber
    }

    fun drawAnnotatedFrame(
        baseFrame: Bitmap,
        person: PoseFrame?,
        analysis: RepTracker.Analysis?,
        showAngles: Boolean = true,
        roiRectPixels: RectF? = null
    ): Bitmap {
        val out = baseFrame.copy(Bitmap.Config.ARGB_8888, true)
        val canvas = Canvas(out)

        if (person != null) {
            drawSkeleton(canvas, person, analysis?.isFormOk ?: true)
            if (showAngles && analysis != null) {
                drawAngles(canvas, person, analysis)
            }
        }
        roiRectPixels?.let { canvas.drawRect(it, roiPaint) }
        return out
    }

    fun drawSkeleton(canvas: Canvas, person: PoseFrame, formOk: Boolean) {
        skeletonLinePaint.color = if (formOk) Color.GREEN else Color.RED
        bodyJoints.forEach { (a, b) ->
            val pa = person.keyPoints[a.position]
            val pb = person.keyPoints[b.position]
            canvas.drawLine(
                pa.coordinate.x,
                pa.coordinate.y,
                pb.coordinate.x,
                pb.coordinate.y,
                skeletonLinePaint
            )
        }
        person.keyPoints.forEach { kp ->
            canvas.drawCircle(kp.coordinate.x, kp.coordinate.y, JOINT_RADIUS, jointPaint)
        }
    }

    fun drawAngles(canvas: Canvas, person: PoseFrame, analysis: RepTracker.Analysis) {
        analysis.kneeAngleDeg?.let { knee ->
            val kneePoint = averagePoint(person, JointType.LEFT_KNEE, JointType.RIGHT_KNEE) ?: return@let
            // Offset to reduce overlap with skeleton lines
            canvas.drawText(
                "Knee: ${knee.roundToInt()}°",
                kneePoint.x + 14f,
                kneePoint.y - 18f,
                anglePaint
            )
        }
        analysis.backAngleDeg?.let { back ->
            val hipPoint = averagePoint(person, JointType.LEFT_HIP, JointType.RIGHT_HIP) ?: return@let
            canvas.drawText(
                "Back: ${back.roundToInt()}°",
                hipPoint.x + 14f,
                hipPoint.y - 42f,
                anglePaint
            )
        }
    }

    private fun averagePoint(person: PoseFrame, a: JointType, b: JointType): PointF? {
        val pa = person.keyPoints[a.position].coordinate
        val pb = person.keyPoints[b.position].coordinate
        return PointF((pa.x + pb.x) / 2f, (pa.y + pb.y) / 2f)
    }
}

