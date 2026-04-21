package com.android.test.repsenseai.inference

enum class ModelVariant {
    LIGHTNING_FP32,
    LIGHTNING_FP16,
    LIGHTNING_INT8,
    THUNDER_FP32,
    THUNDER_FP16,
    THUNDER_INT8
}

object ModelAssets {
    fun getModelPath(modelVariant: ModelVariant): String =
        when (modelVariant) {
            ModelVariant.LIGHTNING_FP32 -> "movenet_lightning.tflite"
            ModelVariant.LIGHTNING_FP16 -> InferenceEngine.SINGLEPOSE_LIGHTNING_FP16_KAGGLE
            ModelVariant.LIGHTNING_INT8 -> InferenceEngine.SINGLEPOSE_LIGHTNING_INT8_KAGGLE
            ModelVariant.THUNDER_FP32 -> "movenet_thunder.tflite"
            ModelVariant.THUNDER_FP16 -> InferenceEngine.SINGLEPOSE_THUNDER_FP16_KAGGLE
            ModelVariant.THUNDER_INT8 -> InferenceEngine.SINGLEPOSE_THUNDER_INT8_KAGGLE
        }
}

