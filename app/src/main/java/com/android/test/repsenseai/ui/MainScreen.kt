package com.android.test.repsenseai

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import android.os.SystemClock
import android.util.Log
import android.view.View
import android.view.WindowManager
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.ImageView
import android.widget.Spinner
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.appcompat.widget.SwitchCompat
import androidx.coordinatorlayout.widget.CoordinatorLayout
import androidx.core.content.ContextCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import androidx.lifecycle.lifecycleScope
import com.android.test.repsenseai.experiment.BenchmarkConfig
import com.android.test.repsenseai.experiment.ExperimentSuite
import com.android.test.repsenseai.inference.DelegateType
import com.android.test.repsenseai.inference.ModelAssets
import com.android.test.repsenseai.inference.ModelProfile
import com.android.test.repsenseai.inference.PoseInferenceEngine
import com.android.test.repsenseai.logging.PerformanceLogger
import com.android.test.repsenseai.motion.MotionPipeline
import com.google.android.material.bottomsheet.BottomSheetBehavior
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.roundToInt

class PoseDashboard : AppCompatActivity() {
    companion object {
        private const val FRAGMENT_DIALOG = "dialog"
        private const val GROUND_TRUTH_REPS = 10
        private const val MAX_FRAMES = 1000
    }

    /** Thread-safe: read on camera thread, increment on inference thread after each logged frame. */
    private val processedFrames = AtomicInteger(0)

    private lateinit var ivPreview: ImageView

    private lateinit var tvExercise: TextView
    private lateinit var tvReps: TextView
    private lateinit var tvFeedback: TextView
    private lateinit var tvFPS: TextView
    private lateinit var tvLatency: TextView
    private lateinit var tvConfidence: TextView
    private lateinit var modelSpinner: Spinner
    private lateinit var delegateSpinner: Spinner
    private lateinit var switchRoi: SwitchCompat
    private lateinit var smoothingSwitch: SwitchCompat
    private lateinit var frameSkipSwitch: SwitchCompat
    private lateinit var tvRoiIndicator: TextView
    private lateinit var btnStartSession: Button
    private lateinit var btnStopSession: Button
    private lateinit var startTestButton: Button
    private lateinit var bottomSheetExpandedContent: View
    private var cameraController: StreamProcessor? = null
    private var moveNet: PoseInferenceEngine? = null
    private var frameProcessor: MotionPipeline? = null
    private var metricsLogger: PerformanceLogger? = null
    private val isProcessing = AtomicBoolean(false)
    private var selectedModel: ModelProfile = ModelProfile.LIGHTNING_FP32
    private var selectedDelegate: DelegateType = DelegateType.NNAPI
    private var lastFrameTimeMs: Long = 0L
    private var isSessionActive: Boolean = false
    private val modelGeneration = java.util.concurrent.atomic.AtomicLong(0L)
    private val fpsWindow = ArrayDeque<Double>()
    private val FPS_WINDOW_SIZE = 10

    private var smoothingEnabled = false
    private var frameSkipEnabled = false
    private var frameCount = 0
    private var detectedExerciseLabel: String = "Detecting…"

    /** Prevents spinner/switch listeners from firing duplicate recreates during programmatic config. */
    private var suppressConfigCallbacks = false

    /** Automated benchmark run in progress (suppresses toasts / manual session). */
    private var automationInProgress = false

    /** Prevent native crashes by not closing interpreter mid-inference. */
    private var recreateJob: Job? = null
    private val isRecreatingDetector = AtomicBoolean(false)

    private val requestPermissionLauncher =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { isGranted: Boolean ->
            if (isGranted) {
                startCamera()
            } else {
                Toast.makeText(this, "This app needs camera permission.", Toast.LENGTH_SHORT).show()
            }
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableFullscreen()
        setContentView(R.layout.activity_main)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        tvExercise = findViewById(R.id.tvExercise)
        tvReps = findViewById(R.id.tvReps)
        tvFeedback = findViewById(R.id.tvFeedback)
        tvFPS = findViewById(R.id.tvFps)
        tvLatency = findViewById(R.id.tvLatency)
        tvConfidence = findViewById(R.id.tvConfidence)
        modelSpinner = findViewById(R.id.modelSpinner)
        delegateSpinner = findViewById(R.id.delegateSpinner)
        switchRoi = findViewById(R.id.switchRoi)
        smoothingSwitch = findViewById(R.id.smoothingSwitch)
        frameSkipSwitch = findViewById(R.id.frameSkipSwitch)
        tvRoiIndicator = findViewById(R.id.tvRoiIndicator)
        btnStartSession = findViewById(R.id.btnStartSession)
        btnStopSession = findViewById(R.id.btnStopSession)
        startTestButton = findViewById(R.id.startTestButton)
        ivPreview = findViewById(R.id.ivPreview)
        bottomSheetExpandedContent = findViewById(R.id.bottomSheetExpandedContent)
        setupBottomSheet()
        tvExercise.text = detectedExerciseLabel
        setRoiUi(false)
        smoothingEnabled = smoothingSwitch.isChecked
        frameSkipEnabled = frameSkipSwitch.isChecked
        smoothingSwitch.setOnCheckedChangeListener { _, isChecked ->
            if (suppressConfigCallbacks) return@setOnCheckedChangeListener
            smoothingEnabled = isChecked
            frameProcessor?.setTemporalSmoothingEnabled(isChecked)
        }
        frameSkipSwitch.setOnCheckedChangeListener { _, isChecked ->
            if (suppressConfigCallbacks) return@setOnCheckedChangeListener
            frameSkipEnabled = isChecked
        }
        switchRoi.setOnCheckedChangeListener { _, isChecked ->
            if (suppressConfigCallbacks) return@setOnCheckedChangeListener
            frameProcessor?.setUseROI(isChecked)
            setRoiUi(isChecked)
        }
        btnStartSession.setOnClickListener {
            if (automationInProgress) return@setOnClickListener
            startMetricsSession(showToast = true, csvRunLabel = null)
        }
        btnStopSession.setOnClickListener { stopMetricsSession(showToast = true) }
        startTestButton.setOnClickListener {
            if (automationInProgress) return@setOnClickListener
            startTestButton.isEnabled = false
            Toast.makeText(this, "Starting automated testing...", Toast.LENGTH_SHORT).show()
            lifecycleScope.launch {
                runExperiments()
            }
        }
        updateSessionButtons()
        setupSpinners()
        checkCameraPermission()
    }

    private fun setupBottomSheet() {
        val bottomSheet = findViewById<View>(R.id.bottom_panel)
        val behavior = ensureBottomSheetBehavior(bottomSheet)
        behavior.isHideable = false
        behavior.peekHeight = resources.getDimensionPixelSize(R.dimen.bottom_sheet_peek_height)
        behavior.state = BottomSheetBehavior.STATE_COLLAPSED

        bottomSheetExpandedContent.alpha = 0f
        bottomSheetExpandedContent.visibility = View.GONE

        behavior.addBottomSheetCallback(object : BottomSheetBehavior.BottomSheetCallback() {
            override fun onStateChanged(bottomSheet: View, newState: Int) {
                when (newState) {
                    BottomSheetBehavior.STATE_EXPANDED -> {
                        bottomSheetExpandedContent.visibility = View.VISIBLE
                        bottomSheetExpandedContent.animate().alpha(1f).setDuration(120).start()
                    }
                    BottomSheetBehavior.STATE_COLLAPSED -> {
                        bottomSheetExpandedContent.animate().alpha(0f).setDuration(120).withEndAction {
                            bottomSheetExpandedContent.visibility = View.GONE
                        }.start()
                    }
                    else -> Unit
                }
            }

            override fun onSlide(bottomSheet: View, slideOffset: Float) {
                // Optional: fade the expanded controls in as the sheet is dragged up.
                if (slideOffset > 0f) {
                    if (bottomSheetExpandedContent.visibility != View.VISIBLE) {
                        bottomSheetExpandedContent.visibility = View.VISIBLE
                    }
                    bottomSheetExpandedContent.alpha = slideOffset.coerceIn(0f, 1f)
                }
            }
        })
    }

    /**
     * Some layouts (especially when inflated via <include>) can lose the XML layout_behavior wiring at runtime.
     * Ensure the view has a BottomSheetBehavior attached before calling BottomSheetBehavior.from(view).
     */
    private fun ensureBottomSheetBehavior(bottomSheet: View): BottomSheetBehavior<View> {
        val lp = bottomSheet.layoutParams
        if (lp is CoordinatorLayout.LayoutParams) {
            val existing = lp.behavior
            if (existing is BottomSheetBehavior<*>) {
                @Suppress("UNCHECKED_CAST")
                return existing as BottomSheetBehavior<View>
            }
            val newBehavior = BottomSheetBehavior<View>()
            lp.behavior = newBehavior
            bottomSheet.layoutParams = lp
            return newBehavior
        }
        // Fallback: if not in CoordinatorLayout for any reason, try the standard lookup (will throw if invalid).
        return BottomSheetBehavior.from(bottomSheet)
    }

    /**
     * @param csvRunLabel if non-null, CSV file is `run_<timestamp>_<label>.csv` (automation).
     * @return true if session started
     */
    private fun startMetricsSession(showToast: Boolean = true, csvRunLabel: String? = null): Boolean {
        if (isSessionActive) return false
        val detector = moveNet
        if (detector == null) {
            if (showToast) Toast.makeText(this, "Model not ready yet", Toast.LENGTH_SHORT).show()
            return false
        }
        metricsLogger = PerformanceLogger(
            context = this,
            modelName = selectedModel.name,
            delegateName = selectedDelegate.name,
            modelSizeBytes = detector.modelSizeBytes,
            groundTruthReps = GROUND_TRUTH_REPS,
            runLabel = csvRunLabel
        )
        processedFrames.set(0)
        frameProcessor?.setRepCountingEnabled(true)
        fpsWindow.clear()
        lastFrameTimeMs = SystemClock.elapsedRealtime()
        isSessionActive = true
        updateSessionButtons()
        if (showToast) Toast.makeText(this, "Session started", Toast.LENGTH_SHORT).show()
        return true
    }

    private fun stopMetricsSession(showToast: Boolean) {
        if (!isSessionActive) return
        Log.d("TEST", "Processed Frames: ${processedFrames.get()}")
        frameProcessor?.setRepCountingEnabled(false)
        metricsLogger?.closeWithSummary()
        metricsLogger = null
        isSessionActive = false
        updateSessionButtons()
        if (showToast) Toast.makeText(this, "Session stopped (CSV saved)", Toast.LENGTH_SHORT).show()
    }

    private fun updateSessionButtons() {
        if (!::btnStartSession.isInitialized || !::btnStopSession.isInitialized) return
        btnStartSession.isEnabled = !isSessionActive
        btnStopSession.isEnabled = isSessionActive
    }

    private fun setupSpinners() {
        val modelItems = ModelProfile.values().map { it.name }
        modelSpinner.adapter = ArrayAdapter(this, android.R.layout.simple_spinner_dropdown_item, modelItems)

        val delegateItems = DelegateType.values().map { it.name }
        delegateSpinner.adapter = ArrayAdapter(this, android.R.layout.simple_spinner_dropdown_item, delegateItems)

        modelSpinner.setSelection(selectedModel.ordinal, false)
        delegateSpinner.setSelection(selectedDelegate.ordinal, false)

        modelSpinner.onItemSelectedListener = object : android.widget.AdapterView.OnItemSelectedListener {
            override fun onItemSelected(parent: android.widget.AdapterView<*>, view: android.view.View?, position: Int, id: Long) {
                if (suppressConfigCallbacks) return
                val newModel = ModelProfile.values()[position]
                if (newModel != selectedModel) {
                    selectedModel = newModel
                    requestRecreateDetector()
                }
            }
            override fun onNothingSelected(parent: android.widget.AdapterView<*>) {}
        }

        delegateSpinner.onItemSelectedListener = object : android.widget.AdapterView.OnItemSelectedListener {
            override fun onItemSelected(parent: android.widget.AdapterView<*>, view: android.view.View?, position: Int, id: Long) {
                if (suppressConfigCallbacks) return
                val newDelegate = DelegateType.values()[position]
                if (newDelegate != selectedDelegate) {
                    selectedDelegate = newDelegate
                    requestRecreateDetector()
                }
            }
            override fun onNothingSelected(parent: android.widget.AdapterView<*>) {}
        }
    }

    private fun applyExperimentConfig(config: BenchmarkConfig) {
        suppressConfigCallbacks = true
        try {
            selectedModel = config.model
            selectedDelegate = config.delegate
            modelSpinner.setSelection(config.model.ordinal, false)
            delegateSpinner.setSelection(config.delegate.ordinal, false)
            smoothingEnabled = config.smoothingEnabled
            smoothingSwitch.isChecked = config.smoothingEnabled
            frameSkipEnabled = config.frameSkipEnabled
            frameSkipSwitch.isChecked = config.frameSkipEnabled
            switchRoi.isChecked = config.roiEnabled
            setRoiUi(config.roiEnabled)
        } finally {
            suppressConfigCallbacks = false
        }
    }

    private fun resetExperimentCounters() {
        processedFrames.set(0)
        frameCount = 0
        fpsWindow.clear()
        lastFrameTimeMs = SystemClock.elapsedRealtime()
    }

    private fun setAutomationUiLocked(locked: Boolean) {
        if (!::modelSpinner.isInitialized) return
        modelSpinner.isEnabled = !locked
        delegateSpinner.isEnabled = !locked
        switchRoi.isEnabled = !locked
        smoothingSwitch.isEnabled = !locked
        frameSkipSwitch.isEnabled = !locked
        if (::startTestButton.isInitialized) {
            startTestButton.isEnabled = !locked
        }
        if (locked) {
            btnStartSession.isEnabled = false
            btnStopSession.isEnabled = false
        } else {
            updateSessionButtons()
        }
    }

    private suspend fun runExperiments() {
        withContext(Dispatchers.Main) {
            automationInProgress = true
            setAutomationUiLocked(true)
        }
        try {
            Log.d("EXPERIMENT", "Starting MODEL comparison (${ExperimentSuite.modelExperiments.size} runs, CPU, pipeline off)")
            for (config in ExperimentSuite.modelExperiments) {
                Log.d("EXPERIMENT", "Running: ${config.name}")
                runSingleConfig(config)
                delay(2000)
            }
            Log.d("EXPERIMENT", "MODEL comparison complete")

            Log.d(
                "EXPERIMENT",
                "Starting PIPELINE testing (${ExperimentSuite.pipelineExperiments.size} runs) — best model: THUNDER_INT8 on CPU"
            )
            for (config in ExperimentSuite.pipelineExperiments) {
                Log.d("EXPERIMENT", "Running: ${config.name}")
                runSingleConfig(config)
                delay(2000)
            }
            Log.d("EXPERIMENT", "All experiments completed")
            withContext(Dispatchers.Main) {
                Toast.makeText(this@PoseDashboard, "All experiments completed", Toast.LENGTH_LONG).show()
            }
        } finally {
            withContext(Dispatchers.Main) {
                automationInProgress = false
                setAutomationUiLocked(false)
            }
        }
    }

    private suspend fun runSingleConfig(config: BenchmarkConfig) {
        withContext(Dispatchers.Main) {
            applyExperimentConfig(config)
            resetExperimentCounters()
        }
        recreateDetectorSafely()
        delay(500)
        val started = withContext(Dispatchers.Main) {
            startMetricsSession(showToast = false, csvRunLabel = config.name)
        }
        if (!started) {
            Log.e("EXPERIMENT", "Could not start session for ${config.name}")
            return
        }
        while (withContext(Dispatchers.Main) { isSessionActive }) {
            delay(50)
        }
    }

    private fun requestRecreateDetector() {
        recreateJob?.cancel()
        recreateJob = lifecycleScope.launch {
            recreateDetectorSafely()
        }
    }

    /**
     * Recreate interpreter without risking native SIGSEGV by closing mid-inference.
     */
    private suspend fun recreateDetectorSafely() {
        isRecreatingDetector.set(true)
        // Wait for any in-flight frame to finish.
        while (isProcessing.get()) {
            delay(10)
        }
        // Block new frames from starting inference.
        isProcessing.set(true)

        // Stop any active logging session to keep datasets clean per experiment.
        withContext(Dispatchers.Main) {
            stopMetricsSession(showToast = false)
        }

        val newGen = modelGeneration.incrementAndGet()
        moveNet?.close()
        moveNet = null

        val modelPath = ModelAssets.getModelPath(selectedModel)
        val effectiveDelegate =
            if (selectedModel.name.endsWith("INT8") && selectedDelegate == DelegateType.GPU) {
                if (!automationInProgress) {
                    Toast.makeText(this, "GPU disabled for INT8; using NNAPI", Toast.LENGTH_SHORT).show()
                }
                DelegateType.NNAPI
            } else {
                selectedDelegate
            }

        val detector = try {
            PoseInferenceEngine.create(this, modelPath, effectiveDelegate)
        } catch (t: Throwable) {
            if (!automationInProgress) {
                Toast.makeText(this, "Delegate/model not supported: ${t.javaClass.simpleName}", Toast.LENGTH_SHORT).show()
            }
            // Fallback to CPU
            PoseInferenceEngine.create(this, modelPath, DelegateType.CPU)
        }
        withContext(Dispatchers.Main) {
            if (modelGeneration.get() == newGen) {
                moveNet = detector
                frameProcessor = MotionPipeline(detector).also {
                    it.setUseROI(switchRoi.isChecked)
                    it.setTemporalSmoothingEnabled(smoothingSwitch.isChecked)
                }
            } else {
                detector.close()
            }
        }
        fpsWindow.clear()
        lastFrameTimeMs = SystemClock.elapsedRealtime()
        frameCount = 0
        processedFrames.set(0)
        isProcessing.set(false)
        isRecreatingDetector.set(false)
    }

    override fun onStart() {
        super.onStart()
        startCamera()
    }

    override fun onResume() {
        cameraController?.resume()
        super.onResume()
    }

    override fun onPause() {
        frameProcessor?.summary()?.let { s ->
            if (s.totalReps > 0) {
                val avgDepth = s.avgDepthDeg?.let { "%.0f°".format(it) } ?: "-"
                Toast.makeText(
                    this,
                    "Workout summary • Reps: ${s.totalReps} (good ${s.goodReps} / bad ${s.badReps}) • Avg depth: $avgDepth",
                    Toast.LENGTH_LONG
                ).show()
            }
        }
        cameraController?.close()
        cameraController = null
        moveNet?.close()
        moveNet = null
        stopMetricsSession(showToast = false)
        frameProcessor = null
        super.onPause()
    }

    // start camera
    private fun startCamera() {
        if (cameraController == null) {
            // (Re)create detector + processor once per camera session
            val modelPath = ModelAssets.getModelPath(selectedModel)
            val detector = PoseInferenceEngine.create(this, modelPath, selectedDelegate)
            moveNet = detector
            frameProcessor = MotionPipeline(detector).also {
                it.setUseROI(switchRoi.isChecked)
                it.setTemporalSmoothingEnabled(smoothingSwitch.isChecked)
            }
            lastFrameTimeMs = 0L
            frameCount = 0
            processedFrames.set(0)

            cameraController = StreamProcessor(this, object : StreamProcessor.CameraSourceListener {
                override fun onFrame(bitmap: android.graphics.Bitmap) {
                    val genAtStart = modelGeneration.get()
                    val processor = frameProcessor ?: return
                    val detectorRef = moveNet

                    if (isRecreatingDetector.get()) return

                    frameCount++
                    if (frameSkipEnabled && frameCount % 2 != 0) {
                        // Smarter skipping: reuse last inferred pose instead of dropping the frame entirely.
                        if (!isProcessing.compareAndSet(false, true)) return
                        lifecycleScope.launch(Dispatchers.IO) {
                            val overlay = processor.renderWithLastPose(bitmap)
                            if (overlay != null) {
                                withContext(Dispatchers.Main) {
                                    if (modelGeneration.get() == genAtStart) {
                                        ivPreview.setImageBitmap(overlay)
                                    }
                                }
                            }
                            isProcessing.set(false)
                        }
                        return
                    }

                    if (isSessionActive && processedFrames.get() >= MAX_FRAMES) {
                        Log.d("TEST", "Reached 1000 frames, stopping run")
                        return
                    }

                    if (!isProcessing.compareAndSet(false, true)) return // drop frame if busy

                    lifecycleScope.launch(Dispatchers.IO) {
                        val result = processor.processFrame(bitmap)
                        val usedRamMb = run {
                            val rt = Runtime.getRuntime()
                            ((rt.totalMemory() - rt.freeMemory()).toDouble() / (1024.0 * 1024.0)).toFloat()
                        }
                        val inferenceLatencyMs =
                            (detectorRef?.lastInferenceTimeNanos() ?: 0L).toFloat() / 1_000_000f
                        val now = SystemClock.elapsedRealtime()
                        val delta = now - lastFrameTimeMs
                        val instantFps = if (delta > 0L) 1000.0 / delta.toDouble() else 0.0
                        lastFrameTimeMs = now
                        val safeFps = instantFps.coerceIn(0.0, 60.0)
                        fpsWindow.addLast(safeFps)
                        if (fpsWindow.size > FPS_WINDOW_SIZE) fpsWindow.removeFirst()
                        val smoothFps = if (fpsWindow.isNotEmpty()) fpsWindow.average() else 0.0
                        if (isSessionActive) {
                            metricsLogger?.logFrame(
                                latencyMs = inferenceLatencyMs,
                                fps = smoothFps.toFloat(),
                                meanConfidence = result.meanKeypointConfidence,
                                usedRamMb = usedRamMb,
                                predictedReps = result.analysis.reps,
                                kneeAngleDeg = result.analysis.kneeAngleDeg,
                                roiEnabled = switchRoi.isChecked,
                                smoothingEnabled = smoothingEnabled,
                                frameSkipEnabled = frameSkipEnabled
                            )
                            val countAfter = processedFrames.incrementAndGet()
                            if (countAfter >= MAX_FRAMES) {
                                Log.d("TEST", "Reached 1000 frames, stopping run")
                                withContext(Dispatchers.Main) {
                                    stopMetricsSession(showToast = !automationInProgress)
                                }
                            }
                        }
                        withContext(Dispatchers.Main) {
                            // If model/delegate was swapped mid-flight, drop this frame's UI update.
                            if (modelGeneration.get() == genAtStart) {
                                ivPreview.setImageBitmap(result.annotatedBitmap)
                                tvReps.text = "Reps: ${result.analysis.reps}"
                                // If no person is detected, reset UI labels back to "Detecting…"
                                if (result.analysis.stateLabel == "No person") {
                                    detectedExerciseLabel = "Detecting…"
                                    tvExercise.text = detectedExerciseLabel
                                    tvFeedback.text = ""
                                } else {
                                    tvFeedback.text = prioritizeFeedback(result.analysis.feedback).orEmpty()

                                    // Lightweight exercise detection (non-hardcoded label):
                                    // if we observe a real knee bend, classify as Squat session.
                                    val knee = result.analysis.kneeAngleDeg
                                    if (knee != null && knee < 145f) {
                                        detectedExerciseLabel = "Squat"
                                    } else if (detectedExerciseLabel == "Detecting…" && knee != null) {
                                        detectedExerciseLabel = "General Pose"
                                    }
                                    tvExercise.text = detectedExerciseLabel
                                }
                                tvFPS.text = "FPS: ${"%.2f".format(smoothFps)}"
                                tvLatency.text = "Latency: ${"%.0f".format(result.latencyMs)} ms"
                                tvConfidence.text = "Conf: ${"%.2f".format(result.meanKeypointConfidence)}"
                            }
                        }
                        isProcessing.set(false)
                    }
                }
            }).apply {
                prepareCamera()
            }

            lifecycleScope.launch(Dispatchers.Main) {
                cameraController?.initCamera()
            }
        }
    }

    private fun enableFullscreen() {
        WindowCompat.setDecorFitsSystemWindows(window, false)
        val controller = WindowInsetsControllerCompat(window, window.decorView)
        controller.systemBarsBehavior = WindowInsetsControllerCompat.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
        controller.hide(WindowInsetsCompat.Type.systemBars())
    }

    private fun prioritizeFeedback(raw: String?): String? {
        if (raw.isNullOrBlank()) return null
        return when {
            raw.contains("Go slow", ignoreCase = true) -> "Go slow"
            raw.contains("Go lower", ignoreCase = true) -> "Go lower"
            raw.contains("Keep back straight", ignoreCase = true) -> "Keep back straight"
            raw.contains("Stand tall", ignoreCase = true) -> "Stand tall"
            else -> raw.lineSequence().firstOrNull()?.trim().takeIf { !it.isNullOrBlank() }
        }
    }

    private fun setRoiUi(enabled: Boolean) {
        if (!::tvRoiIndicator.isInitialized) return
        if (enabled) {
            tvRoiIndicator.text = "ROI MODE ON"
            tvRoiIndicator.setTextColor(0xFF2E7D32.toInt()) // green
        } else {
            tvRoiIndicator.text = "ROI MODE OFF"
            tvRoiIndicator.setTextColor(0xFFD32F2F.toInt()) // red
        }
    }

    private fun checkCameraPermission() {
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            startCamera()
        } else {
            requestPermissionLauncher.launch(Manifest.permission.CAMERA)
        }
    }
}