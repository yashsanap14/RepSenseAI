package com.android.test.repsenseai.inference

import android.content.Context
import android.graphics.*
import android.os.Build
import android.os.SystemClock
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import com.android.test.repsenseai.data.*
import org.tensorflow.lite.gpu.GpuDelegate
import org.tensorflow.lite.support.common.FileUtil
import org.tensorflow.lite.support.image.ImageProcessor
import org.tensorflow.lite.support.image.TensorImage
import org.tensorflow.lite.support.image.ops.ResizeOp
import org.tensorflow.lite.support.image.ops.ResizeWithCropOrPadOp
import org.tensorflow.lite.support.tensorbuffer.TensorBuffer
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

enum class DelegateType {
    CPU,
    GPU,
    NNAPI
}

class PoseInferenceEngine(
    private val interpreter: Interpreter,
    private var gpuDelegate: GpuDelegate?,
    val delegateType: DelegateType,
    val modelSizeBytes: Long,
    val modelPath: String
) :
    PoseEstimatorCore {

    companion object {
        private const val MIN_CROP_KEYPOINT_SCORE = .2f
        private const val CPU_NUM_THREADS = 4

        // Parameters that control how large crop region should be expanded from previous frames'
        // body keypoints.
        private const val TORSO_EXPANSION_RATIO = 1.9f
        private const val BODY_EXPANSION_RATIO = 1.2f

        // TFLite file names (assets).
        const val LIGHTNING_FP32_ASSET = "movenet_lightning.tflite"
        const val THUNDER_FP32_ASSET = "movenet_thunder.tflite"
        // Kaggle Hub: google/movenet/tfLite/multipose-lightning-tflite-float16 (not used by this single-pose pipeline).
        // Asset: movenet_multipose_lightning_fp16.tflite — refresh via scripts/download_kaggle_movenet_multipose.py
        const val MULTIPOSE_LIGHTNING_FP16_FILENAME = "movenet_multipose_lightning_fp16.tflite"

        // Kaggle single-pose variants (same I/O layout as bundled lightning/thunder) — refresh via
        // scripts/download_kaggle_movenet_singlepose_all.py
        const val SINGLEPOSE_LIGHTNING_FP16_KAGGLE = "movenet_singlepose_lightning_fp16.tflite"
        const val SINGLEPOSE_LIGHTNING_INT8_KAGGLE = "movenet_singlepose_lightning_int8.tflite"
        const val SINGLEPOSE_THUNDER_FP16_KAGGLE = "movenet_singlepose_thunder_fp16.tflite"
        const val SINGLEPOSE_THUNDER_INT8_KAGGLE = "movenet_singlepose_thunder_int8.tflite"

        fun create(
            context: Context,
            modelPath: String,
            delegateType: DelegateType = DelegateType.NNAPI
        ): PoseInferenceEngine {
            val options = Interpreter.Options()
            var gpuDelegate: GpuDelegate? = null
            var effectiveDelegateType = delegateType

            // Some devices/drivers hard-crash (SIGSEGV) when using NNAPI with MoveNet.
            // This is not catchable in Kotlin; safest is to blacklist and fallback to CPU.
            if (delegateType == DelegateType.NNAPI && isNnapiBlacklistedDevice()) {
                options.setNumThreads(CPU_NUM_THREADS)
                options.setUseNNAPI(false)
                effectiveDelegateType = DelegateType.CPU
            } else {
            try {
                when (delegateType) {
                    DelegateType.CPU -> {
                        options.setNumThreads(CPU_NUM_THREADS)
                        options.setUseNNAPI(false)
                    }
                    DelegateType.NNAPI -> {
                        options.setNumThreads(CPU_NUM_THREADS)
                        options.setUseNNAPI(true)
                    }
                    DelegateType.GPU -> {
                        // GPU delegate does not support INT8 models.
                        if (modelPath.contains("int8", ignoreCase = true)) {
                            throw IllegalArgumentException("GPU does not support INT8")
                        }
                        options.setNumThreads(CPU_NUM_THREADS)
                        options.setUseNNAPI(false) // ensure only one delegate path is active
                        gpuDelegate = GpuDelegate()
                        options.addDelegate(gpuDelegate)
                    }
                }
            } catch (_: Throwable) {
                // Fallback to CPU safely if GPU/NNAPI is unavailable on the device.
                gpuDelegate?.close()
                gpuDelegate = null
                options.setUseNNAPI(false)
                options.setNumThreads(CPU_NUM_THREADS)
                effectiveDelegateType = DelegateType.CPU
            }
            }

            val sizeBytes = try {
                context.assets.openFd(modelPath).length
            } catch (_: Exception) {
                // If openFd fails (compressed asset), fallback to mapped file size when possible.
                try {
                    FileUtil.loadMappedFile(context, modelPath).capacity().toLong()
                } catch (_: Exception) {
                    0L
                }
            }
            return PoseInferenceEngine(
                Interpreter(
                    FileUtil.loadMappedFile(
                        context,
                        modelPath
                    ), options
                ),
                gpuDelegate,
                delegateType = effectiveDelegateType,
                modelSizeBytes = sizeBytes,
                modelPath = modelPath
            )
        }

        // default to lightning fp32.
        fun create(context: Context): PoseInferenceEngine =
            create(context, LIGHTNING_FP32_ASSET, DelegateType.NNAPI)

        private fun isNnapiBlacklistedDevice(): Boolean {
            // SM-G990E (Galaxy S21 FE) has been observed to SIGSEGV in libtensorflowlite_jni.so with NNAPI.
            val model = (Build.MODEL ?: "").uppercase()
            return model.startsWith("SM-G990")
        }
    }

    private var cropRegion: RectF? = null
    private var lastCropRectPixels: RectF? = null
    private var useROI: Boolean = true
    private var lastInferenceTimeNanos: Long = -1
    private val inputWidth = interpreter.getInputTensor(0).shape()[1]
    private val inputHeight = interpreter.getInputTensor(0).shape()[2]
    private var outputShape: IntArray = interpreter.getOutputTensor(0).shape()

    fun setUseROI(enabled: Boolean) {
        if (useROI != enabled) {
            useROI = enabled
            resetCropRegion()
        }
    }

    fun resetCropRegion() {
        cropRegion = null
        lastCropRectPixels = null
    }

    fun lastCropRectPixels(): RectF? = lastCropRectPixels

    override fun estimatePoses(bitmap: Bitmap): List<PoseFrame> {
        val inferenceStartTimeNanos = SystemClock.elapsedRealtimeNanos()
        if (cropRegion == null || !useROI) {
            cropRegion = initRectF(bitmap.width, bitmap.height)
        }
        var totalScore = 0f

        val numKeyPoints = outputShape[2]
        val keyPoints = mutableListOf<JointPoint>()

        cropRegion?.run {
            val rect = RectF(
                (left * bitmap.width),
                (top * bitmap.height),
                (right * bitmap.width),
                (bottom * bitmap.height)
            )
            lastCropRectPixels = if (useROI) rect else null
            val detectBitmap = Bitmap.createBitmap(
                rect.width().toInt(),
                rect.height().toInt(),
                Bitmap.Config.ARGB_8888
            )
            Canvas(detectBitmap).drawBitmap(
                bitmap,
                -rect.left,
                -rect.top,
                null
            )
            val inputTensor = processInputImage(detectBitmap, inputWidth, inputHeight)
            val outputTensor = TensorBuffer.createFixedSize(outputShape, DataType.FLOAT32)
            val widthRatio = detectBitmap.width.toFloat() / inputWidth
            val heightRatio = detectBitmap.height.toFloat() / inputHeight

            val positions = mutableListOf<Float>()

            inputTensor?.let { input ->
                interpreter.run(input.buffer, outputTensor.buffer.rewind())
                val output = outputTensor.floatArray
                for (idx in 0 until numKeyPoints) {
                    val x = output[idx * 3 + 1] * inputWidth * widthRatio
                    val y = output[idx * 3 + 0] * inputHeight * heightRatio

                    positions.add(x)
                    positions.add(y)
                    val score = output[idx * 3 + 2]
                    keyPoints.add(
                        JointPoint(
                            JointType.fromInt(idx),
                            PointF(
                                x,
                                y
                            ),
                            score
                        )
                    )
                    totalScore += score
                }
            }
            val matrix = Matrix()
            val points = positions.toFloatArray()

            matrix.postTranslate(rect.left, rect.top)
            matrix.mapPoints(points)
            keyPoints.forEachIndexed { index, keyPoint ->
                keyPoint.coordinate =
                    PointF(
                        points[index * 2],
                        points[index * 2 + 1]
                    )
            }
            // new crop region (official MoveNet dynamic ROI)
            if (useROI) {
                cropRegion = determineRectF(keyPoints, bitmap.width, bitmap.height)
            } else {
                cropRegion = initRectF(bitmap.width, bitmap.height)
            }
        }
        lastInferenceTimeNanos =
            SystemClock.elapsedRealtimeNanos() - inferenceStartTimeNanos
        return listOf(PoseFrame(keyPoints = keyPoints, score = totalScore / numKeyPoints))
    }

    override fun lastInferenceTimeNanos(): Long = lastInferenceTimeNanos

    override fun close() {
        gpuDelegate?.close()
        interpreter.close()
        cropRegion = null
        lastCropRectPixels = null
    }

    fun modelNameForLogs(): String = modelPath

    fun delegateNameForLogs(): String = when (delegateType) {
        DelegateType.CPU -> "CPU"
        DelegateType.GPU -> "GPU"
        DelegateType.NNAPI -> "NNAPI"
    }

    /**
     * Prepare input image for detection
     */
    private fun processInputImage(bitmap: Bitmap, inputWidth: Int, inputHeight: Int): TensorImage? {
        val width: Int = bitmap.width
        val height: Int = bitmap.height

        val size = if (height > width) width else height
        val imageProcessor = ImageProcessor.Builder().apply {
            add(ResizeWithCropOrPadOp(size, size))
            add(ResizeOp(inputWidth, inputHeight, ResizeOp.ResizeMethod.BILINEAR))
        }.build()
        val tensorImage = TensorImage(DataType.UINT8)
        tensorImage.load(bitmap)
        return imageProcessor.process(tensorImage)
    }

    /**
     * Defines the default crop region.
     * The function provides the initial crop region (pads the full image from both
     * sides to make it a square image) when the algorithm cannot reliably determine
     * the crop region from the previous frame.
     */
    private fun initRectF(imageWidth: Int, imageHeight: Int): RectF {
        val xMin: Float
        val yMin: Float
        val width: Float
        val height: Float
        if (imageWidth > imageHeight) {
            width = 1f
            height = imageWidth.toFloat() / imageHeight
            xMin = 0f
            yMin = (imageHeight / 2f - imageWidth / 2f) / imageHeight
        } else {
            height = 1f
            width = imageHeight.toFloat() / imageWidth
            yMin = 0f
            xMin = (imageWidth / 2f - imageHeight / 2) / imageWidth
        }
        return RectF(
            xMin,
            yMin,
            xMin + width,
            yMin + height
        )
    }

    /**
     * Checks whether there are enough torso keypoints.
     * This function checks whether the model is confident at predicting one of the
     * shoulders/hips which is required to determine a good crop region.
     */
    private fun torsoVisible(keyPoints: List<JointPoint>): Boolean {
        return ((keyPoints[JointType.LEFT_HIP.position].score > MIN_CROP_KEYPOINT_SCORE).or(
            keyPoints[JointType.RIGHT_HIP.position].score > MIN_CROP_KEYPOINT_SCORE
        )).and(
            (keyPoints[JointType.LEFT_SHOULDER.position].score > MIN_CROP_KEYPOINT_SCORE).or(
                keyPoints[JointType.RIGHT_SHOULDER.position].score > MIN_CROP_KEYPOINT_SCORE
            )
        )
    }

    /**
     * Determines the region to crop the image for the model to run inference on.
     * The algorithm uses the detected joints from the previous frame to estimate
     * the square region that encloses the full body of the target person and
     * centers at the midpoint of two hip joints. The crop size is determined by
     * the distances between each joints and the center point.
     * When the model is not confident with the four torso joint predictions, the
     * function returns a default crop which is the full image padded to square.
     */
    private fun determineRectF(
        keyPoints: List<JointPoint>,
        imageWidth: Int,
        imageHeight: Int
    ): RectF {
        val targetKeyPoints = mutableListOf<JointPoint>()
        keyPoints.forEach {
            targetKeyPoints.add(
                JointPoint(
                    it.jointType,
                    PointF(
                        it.coordinate.x,
                        it.coordinate.y
                    ),
                    it.score
                )
            )
        }
        if (torsoVisible(keyPoints)) {
            val centerX =
                (targetKeyPoints[JointType.LEFT_HIP.position].coordinate.x +
                        targetKeyPoints[JointType.RIGHT_HIP.position].coordinate.x) / 2f
            val centerY =
                (targetKeyPoints[JointType.LEFT_HIP.position].coordinate.y +
                        targetKeyPoints[JointType.RIGHT_HIP.position].coordinate.y) / 2f

            val torsoAndBodyDistances =
                determineTorsoAndBodyDistances(keyPoints, targetKeyPoints, centerX, centerY)

            val list = listOf(
                torsoAndBodyDistances.maxTorsoXDistance * TORSO_EXPANSION_RATIO,
                torsoAndBodyDistances.maxTorsoYDistance * TORSO_EXPANSION_RATIO,
                torsoAndBodyDistances.maxBodyXDistance * BODY_EXPANSION_RATIO,
                torsoAndBodyDistances.maxBodyYDistance * BODY_EXPANSION_RATIO
            )

            var cropLengthHalf = list.maxOrNull() ?: 0f
            val tmp = listOf(centerX, imageWidth - centerX, centerY, imageHeight - centerY)
            cropLengthHalf = min(cropLengthHalf, tmp.maxOrNull() ?: 0f)
            val cropCorner = Pair(centerY - cropLengthHalf, centerX - cropLengthHalf)

            return if (cropLengthHalf > max(imageWidth, imageHeight) / 2f) {
                initRectF(imageWidth, imageHeight)
            } else {
                val cropLength = cropLengthHalf * 2
                RectF(
                    cropCorner.second / imageWidth,
                    cropCorner.first / imageHeight,
                    (cropCorner.second + cropLength) / imageWidth,
                    (cropCorner.first + cropLength) / imageHeight,
                )
            }
        } else {
            return initRectF(imageWidth, imageHeight)
        }
    }

    /**
     * Calculates the maximum distance from each keypoints to the center location.
     * The function returns the maximum distances from the two sets of keypoints:
     * full 17 keypoints and 4 torso keypoints. The returned information will be
     * used to determine the crop size. See determineRectF for more detail.
     */
    private fun determineTorsoAndBodyDistances(
        keyPoints: List<JointPoint>,
        targetKeyPoints: List<JointPoint>,
        centerX: Float,
        centerY: Float
    ): BodyScaleMetrics {
        val torsoJoints = listOf(
            JointType.LEFT_SHOULDER.position,
            JointType.RIGHT_SHOULDER.position,
            JointType.LEFT_HIP.position,
            JointType.RIGHT_HIP.position
        )

        var maxTorsoYRange = 0f
        var maxTorsoXRange = 0f
        torsoJoints.forEach { joint ->
            val distY = abs(centerY - targetKeyPoints[joint].coordinate.y)
            val distX = abs(centerX - targetKeyPoints[joint].coordinate.x)
            if (distY > maxTorsoYRange) maxTorsoYRange = distY
            if (distX > maxTorsoXRange) maxTorsoXRange = distX
        }

        var maxBodyYRange = 0f
        var maxBodyXRange = 0f
        for (joint in keyPoints.indices) {
            if (keyPoints[joint].score < MIN_CROP_KEYPOINT_SCORE) continue
            val distY = abs(centerY - keyPoints[joint].coordinate.y)
            val distX = abs(centerX - keyPoints[joint].coordinate.x)

            if (distY > maxBodyYRange) maxBodyYRange = distY
            if (distX > maxBodyXRange) maxBodyXRange = distX
        }
        return BodyScaleMetrics(
            maxTorsoYRange,
            maxTorsoXRange,
            maxBodyYRange,
            maxBodyXRange
        )
    }
}