package com.android.test.repsenseai.inference


import android.graphics.Bitmap
import com.android.test.repsenseai.data.Person

interface PoseDetector : AutoCloseable {

    fun estimatePoses(bitmap: Bitmap): List<Person>

    fun lastInferenceTimeNanos(): Long
}