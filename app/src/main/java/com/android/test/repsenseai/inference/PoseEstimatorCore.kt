package com.android.test.repsenseai.inference


import android.graphics.Bitmap
import com.android.test.repsenseai.data.PoseFrame

interface PoseEstimatorCore : AutoCloseable {

    fun estimatePoses(bitmap: Bitmap): List<PoseFrame>

    fun lastInferenceTimeNanos(): Long
}