package com.android.test.repsenseai.motion

import android.graphics.PointF
import kotlin.math.acos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

object AngleUtils {
    /**
     * Returns the angle at point [b] formed by points a-b-c in degrees, in range [0, 180].
     */
    fun angleDegrees(a: PointF, b: PointF, c: PointF): Float {
        val abx = a.x - b.x
        val aby = a.y - b.y
        val cbx = c.x - b.x
        val cby = c.y - b.y

        val ab = sqrt(abx * abx + aby * aby)
        val cb = sqrt(cbx * cbx + cby * cby)
        if (ab <= 1e-6f || cb <= 1e-6f) return 180f

        val dot = abx * cbx + aby * cby
        val cos = (dot / (ab * cb)).coerceIn(-1f, 1f)
        return (acos(cos) * (180f / Math.PI.toFloat()))
    }

    fun clamp(v: Float, lo: Float, hi: Float): Float = max(lo, min(hi, v))
}

