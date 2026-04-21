package com.android.test.repsenseai.motion

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.PointF
import android.graphics.RectF
import com.android.test.repsenseai.data.BodyPart
import com.android.test.repsenseai.data.Person
import kotlin.math.roundToInt

object DrawingUtils {
    private const val ANGLE_TEXT_SIZE = 34f

    // Skeleton
    private const val JOINT_RADIUS = 7f
    private const val SKELETON_STROKE = 4f

    private val bodyJoints = listOf(
        Pair(BodyPart.NOSE, BodyPart.LEFT_EYE),
        Pair(BodyPart.NOSE, BodyPart.RIGHT_EYE),
        Pair(BodyPart.LEFT_EYE, BodyPart.LEFT_EAR),
        Pair(BodyPart.RIGHT_EYE, BodyPart.RIGHT_EAR),
        Pair(BodyPart.NOSE, BodyPart.LEFT_SHOULDER),
        Pair(BodyPart.NOSE, BodyPart.RIGHT_SHOULDER),
        Pair(BodyPart.LEFT_SHOULDER, BodyPart.LEFT_ELBOW),
        Pair(BodyPart.LEFT_ELBOW, BodyPart.LEFT_WRIST),
        Pair(BodyPart.RIGHT_SHOULDER, BodyPart.RIGHT_ELBOW),
        Pair(BodyPart.RIGHT_ELBOW, BodyPart.RIGHT_WRIST),
        Pair(BodyPart.LEFT_SHOULDER, BodyPart.RIGHT_SHOULDER),
        Pair(BodyPart.LEFT_SHOULDER, BodyPart.LEFT_HIP),
        Pair(BodyPart.RIGHT_SHOULDER, BodyPart.RIGHT_HIP),
        Pair(BodyPart.LEFT_HIP, BodyPart.RIGHT_HIP),
        Pair(BodyPart.LEFT_HIP, BodyPart.LEFT_KNEE),
        Pair(BodyPart.LEFT_KNEE, BodyPart.LEFT_ANKLE),
        Pair(BodyPart.RIGHT_HIP, BodyPart.RIGHT_KNEE),
        Pair(BodyPart.RIGHT_KNEE, BodyPart.RIGHT_ANKLE)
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
        person: Person?,
        analysis: ExerciseAnalyzer.Analysis?,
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

    fun drawSkeleton(canvas: Canvas, person: Person, formOk: Boolean) {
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

    fun drawAngles(canvas: Canvas, person: Person, analysis: ExerciseAnalyzer.Analysis) {
        analysis.kneeAngleDeg?.let { knee ->
            val kneePoint = averagePoint(person, BodyPart.LEFT_KNEE, BodyPart.RIGHT_KNEE) ?: return@let
            // Offset to reduce overlap with skeleton lines
            canvas.drawText(
                "Knee: ${knee.roundToInt()}°",
                kneePoint.x + 14f,
                kneePoint.y - 18f,
                anglePaint
            )
        }
        analysis.backAngleDeg?.let { back ->
            val hipPoint = averagePoint(person, BodyPart.LEFT_HIP, BodyPart.RIGHT_HIP) ?: return@let
            canvas.drawText(
                "Back: ${back.roundToInt()}°",
                hipPoint.x + 14f,
                hipPoint.y - 42f,
                anglePaint
            )
        }
    }

    private fun averagePoint(person: Person, a: BodyPart, b: BodyPart): PointF? {
        val pa = person.keyPoints[a.position].coordinate
        val pb = person.keyPoints[b.position].coordinate
        return PointF((pa.x + pb.x) / 2f, (pa.y + pb.y) / 2f)
    }
}

