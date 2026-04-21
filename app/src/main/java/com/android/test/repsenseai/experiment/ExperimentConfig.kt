package com.android.test.repsenseai.experiment

import com.android.test.repsenseai.inference.DelegateType
import com.android.test.repsenseai.inference.ModelVariant

data class ExperimentConfig(
    val model: ModelVariant,
    val delegate: DelegateType,
    val roiEnabled: Boolean,
    val smoothingEnabled: Boolean,
    val frameSkipEnabled: Boolean,
    val name: String
)

/**
 * Automated benchmarks: **model** comparisons first (same pipeline: ROI/smoothing/skip off),
 * then **pipeline** comparisons on a fixed best model (THUNDER_INT8 + CPU).
 *
 * GPU/NNAPI are omitted from automation (SIGSEGV risk on some devices); use manual delegate selection to test them.
 */
object ExperimentSuite {

    /** Compare MoveNet variants on CPU with pipeline optimizations disabled. */
    val modelExperiments: List<ExperimentConfig> = listOf(
        ExperimentConfig(ModelVariant.LIGHTNING_FP32, DelegateType.CPU, false, false, false, "lightning_fp32_cpu"),
        ExperimentConfig(ModelVariant.LIGHTNING_FP16, DelegateType.CPU, false, false, false, "lightning_fp16_cpu"),
        ExperimentConfig(ModelVariant.THUNDER_FP32, DelegateType.CPU, false, false, false, "thunder_fp32_cpu"),
        ExperimentConfig(ModelVariant.THUNDER_FP16, DelegateType.CPU, false, false, false, "thunder_fp16_cpu"),
        ExperimentConfig(ModelVariant.THUNDER_INT8, DelegateType.CPU, false, false, false, "thunder_int8_cpu")
    )

    /**
     * Pipeline ablation on **THUNDER_INT8 + CPU** (assumed best trade-off for this project).
     * Change one variable at a time from [best_base] → final.
     */
    val pipelineExperiments: List<ExperimentConfig> = listOf(
        ExperimentConfig(ModelVariant.THUNDER_INT8, DelegateType.CPU, false, false, false, "best_base"),
        ExperimentConfig(ModelVariant.THUNDER_INT8, DelegateType.CPU, true, false, false, "best_roi"),
        ExperimentConfig(ModelVariant.THUNDER_INT8, DelegateType.CPU, true, true, false, "best_roi_smoothing"),
        ExperimentConfig(ModelVariant.THUNDER_INT8, DelegateType.CPU, true, true, true, "best_final")
    )

    /** Full run order: all model tests, then all pipeline tests. */
    val experiments: List<ExperimentConfig>
        get() = modelExperiments + pipelineExperiments
}
