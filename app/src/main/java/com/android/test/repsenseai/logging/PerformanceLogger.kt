package com.android.test.repsenseai.logging

import android.content.Context
import android.os.Build
import android.os.SystemClock
import java.io.BufferedWriter
import java.io.File
import java.io.FileWriter
import java.util.UUID
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.max
import kotlin.math.min

/**
 * Buffered CSV logger for per-frame performance metrics and end-of-run aggregates.
 *
 * Writes into app-specific storage (no permissions required).
 */
class PerformanceLogger(
    context: Context,
    private val modelName: String,
    private val delegateName: String,
    private val modelSizeBytes: Long,
    private val groundTruthReps: Int,
    /** If set, file is `run_<timestamp>_<runLabel>.csv` (for automated experiment runs). */
    private val runLabel: String? = null
) {
    private val outFile: File
    private val writer: BufferedWriter

    private var frameCount: Int = 0
    private var confidenceSum: Double = 0.0
    private var jitterSum: Double = 0.0
    private var prevAngleForJitterDeg: Float? = null
    private val latenciesMs: ArrayList<Float> = ArrayList(2048)
    private val sessionId: String = UUID.randomUUID().toString()
    private val deviceName: String = Build.MODEL ?: "unknown"

    // Flush periodically to reduce risk of data loss without too much IO overhead.
    private var pendingSinceFlush: Int = 0
    private val flushEveryN: Int = 30

    init {
        val dir = File(context.getExternalFilesDir(null), "metrics")
        dir.mkdirs()
        val ts = System.currentTimeMillis()
        val safeLabel = runLabel?.replace(Regex("[^a-zA-Z0-9_.-]"), "_")?.take(80)
        val fileBase = if (safeLabel != null) {
            "run_${ts}_${safeLabel}.csv"
        } else {
            "run_${ts}_${modelName}_${delegateName}.csv"
        }
        outFile = File(dir, fileBase)
        writer = BufferedWriter(FileWriter(outFile, true), 64 * 1024)
        if (outFile.length() == 0L) {
            writer.appendLine(
                "timestamp,session_id,device,model,delegate,latency_ms,fps,confidence,ram_mb,model_size_mb,rep_error,angle_jitter,roi_enabled,smoothing_enabled,frame_skip_enabled"
            )
            writer.flush()
        }
        logSessionStart()
    }

    fun filePath(): String = outFile.absolutePath

    fun logSessionStart() {
        val ts = SystemClock.elapsedRealtime()
        writer.appendLine(
            "$ts,$sessionId,$deviceName,$modelName,$delegateName,0,0,0,0,${format2(modelSizeBytes / (1024.0 * 1024.0))},0,0,0,0,0"
        )
        writer.flush()
    }

    fun logFrame(
        latencyMs: Float,
        fps: Float,
        meanConfidence: Float,
        usedRamMb: Float,
        predictedReps: Int,
        kneeAngleDeg: Float?,
        roiEnabled: Boolean,
        smoothingEnabled: Boolean,
        frameSkipEnabled: Boolean
    ) {
        val ts = SystemClock.elapsedRealtime()
        val repError = abs(predictedReps - groundTruthReps)
        val jitter = computeAngleJitterFromStream(kneeAngleDeg)

        writer.append(ts.toString()).append(',')
            .append(sessionId).append(',')
            .append(deviceName).append(',')
            .append(modelName).append(',')
            .append(delegateName).append(',')
            .append(format1(latencyMs)).append(',')
            .append(format1(fps)).append(',')
            .append(format2(meanConfidence)).append(',')
            .append(format1(usedRamMb)).append(',')
            .append(format2(modelSizeBytes / (1024.0 * 1024.0))).append(',')
            .append(repError.toString()).append(',')
            .append(format2(jitter))
            .append(',')
            .append(if (roiEnabled) "1" else "0")
            .append(',')
            .append(if (smoothingEnabled) "1" else "0")
            .append(',')
            .append(if (frameSkipEnabled) "1" else "0")
            .appendLine()

        frameCount += 1
        confidenceSum += meanConfidence.toDouble()
        jitterSum += jitter.toDouble()
        latenciesMs.add(latencyMs)

        pendingSinceFlush += 1
        if (pendingSinceFlush >= flushEveryN) {
            writer.flush()
            pendingSinceFlush = 0
        }
    }

    /**
     * Writes one extra row with aggregate stats (avg + p95) and closes the file.
     */
    fun closeWithSummary() {
        try {
            writer.flush()
            if (frameCount > 0) {
                val avgLatency = latenciesMs.average().toFloat()
                val p95 = percentile(latenciesMs, 0.95f)
                val avgFps = if (avgLatency > 0f) 1000f / avgLatency else 0f
                val avgConfidence = (confidenceSum / frameCount.toDouble()).toFloat()
                val avgJitter = (jitterSum / frameCount.toDouble()).toFloat()

                writer.appendLine(
                    "summary,$sessionId,$deviceName,$modelName,$delegateName," +
                        "${format1(avgLatency)}," +
                        "${format1(avgFps)}," +
                        "${format2(avgConfidence)}," +
                        "-," +
                        "${format2(modelSizeBytes / (1024.0 * 1024.0))}," +
                        "-," +
                        "${format2(avgJitter)}," +
                        "-," +
                        "-," +
                        "-"
                )
                writer.appendLine(
                    "p95_latency_ms,$sessionId,$deviceName,$modelName,$delegateName,${format1(p95)},-,-,-,-,-,-,-,-,-"
                )
            }
            writer.flush()
        } finally {
            writer.close()
        }
    }

    /**
     * Angle jitter is computed from the incoming knee-angle stream (which may already be smoothed
     * by the pipeline). Jitter is |current - prev| using the same stream for both values.
     */
    private fun computeAngleJitterFromStream(currentAngleDeg: Float?): Float {
        if (currentAngleDeg == null) {
            prevAngleForJitterDeg = null
            return 0f
        }
        val prev = prevAngleForJitterDeg
        val jitter = if (prev != null) abs(currentAngleDeg - prev) else 0f
        prevAngleForJitterDeg = currentAngleDeg
        return jitter
    }

    private fun percentile(values: List<Float>, p: Float): Float {
        if (values.isEmpty()) return 0f
        val sorted = values.sorted()
        val idx = (ceil(p * sorted.size.toDouble()) - 1.0).toInt()
        val clamped = max(0, min(sorted.lastIndex, idx))
        return sorted[clamped]
    }

    private fun format1(v: Float): String = String.format("%.1f", v)
    private fun format2(v: Float): String = String.format("%.2f", v)
    private fun format2(v: Double): String = String.format("%.2f", v)
}

