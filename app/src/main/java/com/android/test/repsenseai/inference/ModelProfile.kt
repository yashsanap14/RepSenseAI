package com.android.test.repsenseai.inference

enum class ModelProfile {
    LIGHTNING_FP32,
    LIGHTNING_FP16,
    LIGHTNING_INT8,
    THUNDER_FP32,
    THUNDER_FP16,
    THUNDER_INT8
}

object ModelAssets {
    fun getModelPath(modelProfile: ModelProfile): String =
        when (modelProfile) {
            ModelProfile.LIGHTNING_FP32 -> "movenet_lightning.tflite"
            ModelProfile.LIGHTNING_FP16 -> PoseInferenceEngine.SINGLEPOSE_LIGHTNING_FP16_KAGGLE
            ModelProfile.LIGHTNING_INT8 -> PoseInferenceEngine.SINGLEPOSE_LIGHTNING_INT8_KAGGLE
            ModelProfile.THUNDER_FP32 -> "movenet_thunder.tflite"
            ModelProfile.THUNDER_FP16 -> PoseInferenceEngine.SINGLEPOSE_THUNDER_FP16_KAGGLE
            ModelProfile.THUNDER_INT8 -> PoseInferenceEngine.SINGLEPOSE_THUNDER_INT8_KAGGLE
        }
}

