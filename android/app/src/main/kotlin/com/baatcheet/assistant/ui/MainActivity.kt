package com.baatcheet.assistant.ui

import android.Manifest
import android.animation.ObjectAnimator
import android.animation.PropertyValuesHolder
import android.animation.ValueAnimator
import android.app.Activity
import android.app.KeyguardManager
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.Typeface
import android.media.AudioManager
import android.media.ToneGenerator
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.provider.MediaStore
import android.util.Log
import android.text.TextUtils
import android.view.Gravity
import android.view.KeyEvent
import android.view.View
import android.view.animation.AccelerateDecelerateInterpolator
import android.view.inputmethod.EditorInfo
import android.view.inputmethod.InputMethodManager
import android.widget.Button
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.ImageButton
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.appcompat.widget.SwitchCompat
import androidx.core.content.ContextCompat
import androidx.core.view.WindowInsetsControllerCompat
import com.baatcheet.assistant.R
import com.baatcheet.assistant.actions.AndroidActionExecutor
import com.baatcheet.assistant.assistant.AssistantController
import com.baatcheet.assistant.assistant.BaatcheetAccessibilityService
import com.baatcheet.assistant.assistant.BrainScreenActionMapper
import com.baatcheet.assistant.assistant.OverAppVoiceOverlay
import com.baatcheet.assistant.assistant.WakeServiceState
import com.baatcheet.assistant.assistant.WakeWordForegroundService
import android.net.Uri
import android.provider.Settings
import com.baatcheet.assistant.core.router.ScreenAction
import com.baatcheet.assistant.core.router.ScreenActionParser
import com.baatcheet.assistant.assistant.AssistantUiState
import com.baatcheet.assistant.core.model.ActionCard
import com.baatcheet.assistant.core.model.ActionId
import com.baatcheet.assistant.core.model.DeviceState
import com.baatcheet.assistant.core.model.Source
import com.baatcheet.assistant.core.router.W01CommandRouter
import com.baatcheet.assistant.core.wake.WakeMatch
import com.baatcheet.assistant.core.wake.WakeWordMatcher
import com.baatcheet.assistant.lab.ModelCardSnapshot
import com.baatcheet.assistant.lab.ModelsSnapshot
import com.baatcheet.assistant.lab.VoiceLabClient
import com.baatcheet.assistant.speech.AndroidSpeechRecognizerWrapper
import com.baatcheet.assistant.speech.AndroidTextToSpeechEngine
import com.baatcheet.assistant.speech.LocalWavRecorder
import java.io.ByteArrayOutputStream
import java.util.UUID
import java.util.concurrent.Executors

/**
 * Baatcheet V3 Main Activity:
 * - Warm Porcelain + Espresso Obsidian bottom nav bar with elevated Saffron Ember mic button.
 * - 4 clean views: Home (Hey Mitter wake orb + quick cards), Voice Lab (in-app model inspection
 *   & 1-5 human-feeling DPO ratings), Chat (auto-language switch HI/Hinglish/EN), and Settings.
 * - Phase 1 wake gate ("Hey Mitter") with subtle chime + 8s active window + single-breath commands.
 */
class MainActivity : AppCompatActivity() {
    companion object {
        const val EXTRA_FROM_ASSIST_GESTURE = "extra_from_assist_gesture"
        private const val PREFS_NAME = "baatcheet_v3_prefs"
        private const val PREF_LAB_URL = "pref_lab_url_v2"
        private const val PREF_SELECTED_VOICE = "pref_selected_voice_v1"
        private const val PREF_WAKE_MODE = "pref_wake_mode_v3"
        private const val KEY_MIC_REQUESTED = "key_mic_requested"
        private const val KEY_USER_PAUSED = "key_user_paused"
        private const val SILENCE_RESTART_DELAY_MS = 900L
        private const val POST_COMMAND_RESTART_DELAY_MS = 700L
        private const val POST_TTS_RESTART_DELAY_MS = 350L
        private const val TTS_SAFETY_TIMEOUT_MS = 24000L
        private const val ACTIVE_WAKE_WINDOW_MS = 30000L
        private const val TRANSIENT_ERROR_BASE_DELAY_MS = 850L
        private const val MAX_CONSECUTIVE_ERRORS = 4
        // Default "auto" -> fast crisp Indic-Tiny (indic_hi_male, 100%/100%, 0.18s) for HI/Hinglish + Kokoro hf_alpha for EN!
        // Explicit Studio Indic-Parler-TTS (`parler_divya`/`parler_rohit`) stays live on RTX 3050 (:8790).
        private const val DEFAULT_NEURAL_VOICE = "auto"

        private val CAMERA_READ_PATTERNS = listOf(
            Regex("""camera.*bata""", RegexOption.IGNORE_CASE),
            Regex("""camere.*bata""", RegexOption.IGNORE_CASE),
            Regex("""कैमरा.*बता"""),
            Regex("""कैमरे.*बता"""),
            Regex("""kya\s+likha""", RegexOption.IGNORE_CASE),
            Regex("""क्या\s+लिखा"""),
            Regex("""ye\s+kya\s+hai|yeh\s+kya\s+hai""", RegexOption.IGNORE_CASE),
            Regex("""यह\s+क्या\s+है|ये\s+क्या\s+है"""),
            Regex("""read\s+this|read\s+it|what(?:'s|\s+is)\s+written|what\s+does\s+this\s+say|scan\s+this""", RegexOption.IGNORE_CASE),
            Regex("""photo\s+khinch|photo\s+click|click\s+photo|click\s+a\s+photo|take\s+(?:a\s+)?photo""", RegexOption.IGNORE_CASE),
            Regex("""फोटो\s+खींच|फ़ोटो\s+खींच|फोटो\s+क्लिक|फ़ोटो\s+क्लिक|तस्वीर\s+खींच"""),
            Regex("""padh\s*ke\s*bata|padhkar\s*bata|पढ़\s*कर\s*बता|पढ़कर\s*बता|इसे\s*पढ़|इसको\s*पढ़""", RegexOption.IGNORE_CASE)
        )

        internal fun isCameraReadIntent(rawText: String): Boolean {
            val clean = rawText.trim()
            if (clean.isEmpty()) return false
            return CAMERA_READ_PATTERNS.any { it.containsMatchIn(clean) }
        }

        internal fun mapBrainActionToActionId(action: String): ActionId? {
            return when (action.trim().lowercase()) {
                "open_app" -> ActionId.OPEN_APP
                "torch_on" -> ActionId.TORCH_ON
                "torch_off" -> ActionId.TORCH_OFF
                "set_alarm" -> ActionId.SET_ALARM
                "set_timer" -> ActionId.SET_TIMER
                "set_volume" -> ActionId.SET_VOLUME
                "set_brightness" -> ActionId.SET_BRIGHTNESS
                "toggle_dnd" -> ActionId.TOGGLE_DND
                "open_wifi_settings" -> ActionId.OPEN_WIFI_SETTINGS
                "open_bluetooth_settings" -> ActionId.OPEN_BLUETOOTH_SETTINGS
                "open_data_settings" -> ActionId.OPEN_DATA_SETTINGS
                "call", "call_contact" -> ActionId.CALL_CONTACT
                "draft_message", "draft_sms" -> ActionId.DRAFT_SMS
                "draft_whatsapp" -> ActionId.DRAFT_WHATSAPP
                "open_camera" -> ActionId.OPEN_CAMERA
                "navigate", "navigate_maps" -> ActionId.NAVIGATE_MAPS
                "media_control" -> ActionId.MEDIA_CONTROL
                "read_notifications" -> ActionId.READ_NOTIFICATIONS
                "set_reminder" -> ActionId.SET_REMINDER
                "web_search" -> ActionId.WEB_SEARCH
                "query_battery", "query_time", "query_weather" -> ActionId.QUERY_BATTERY_TIME_WEATHER
                "stop_cancel" -> ActionId.STOP_CANCEL
                "undo_last" -> ActionId.UNDO_LAST
                "delete_item" -> ActionId.DELETE_ITEM
                "post_social" -> ActionId.POST_SOCIAL
                "share_location" -> ActionId.SHARE_LOCATION
                "place_order" -> ActionId.PLACE_ORDER
                "payment", "upi", "payment_open_only", "payment_or_sensitive_open_only" ->
                    ActionId.PAYMENT_OR_SENSITIVE_OPEN_ONLY
                else -> null
            }
        }

        internal fun normalizeBrainArgs(action: String, rawArgs: Map<String, String>): Map<String, String> {
            val args = LinkedHashMap(rawArgs)
            when (action.trim().lowercase()) {
                "query_battery" -> args.putIfAbsent("query_type", "battery")
                "query_time" -> args.putIfAbsent("query_type", "time")
                "query_weather" -> args.putIfAbsent("query_type", "weather")
                "open_app" -> {
                    val alt = args["app"] ?: args["name"]
                    if (args["app_name"].isNullOrBlank() && !alt.isNullOrBlank()) {
                        args["app_name"] = alt
                    }
                }
            }
            return args
        }
    }

    private enum class OrbMode {
        STANDBY,
        LISTENING,
        WORKING,
        PAUSED
    }

    private enum class Tab {
        HOME,
        LAB,
        CHAT,
        SETTINGS
    }

    private lateinit var controller: AssistantController
    private var ttsEngine: AndroidTextToSpeechEngine? = null
    private var speechWrapper: AndroidSpeechRecognizerWrapper? = null
    private val wavRecorder = LocalWavRecorder()
    private val wakeMatcher = WakeWordMatcher()
    private val voiceLabClient = VoiceLabClient()
    private val ioExecutor = Executors.newSingleThreadExecutor()
    private var toneGenerator: ToneGenerator? = null

    private lateinit var statusDot: View
    private lateinit var statusLabel: TextView
    private lateinit var statusPill: LinearLayout

    private lateinit var homeView: ScrollView
    private lateinit var labView: ScrollView
    private lateinit var chatView: LinearLayout
    private lateinit var settingsView: ScrollView

    private lateinit var navHome: LinearLayout
    private lateinit var navLab: LinearLayout
    private lateinit var navChat: LinearLayout
    private lateinit var navSettings: LinearLayout
    private lateinit var navCenterMic: FrameLayout
    private lateinit var navHomeIcon: ImageView
    private lateinit var navLabIcon: ImageView
    private lateinit var navChatIcon: ImageView
    private lateinit var navSettingsIcon: ImageView
    private lateinit var navHomeLabel: TextView
    private lateinit var navLabLabel: TextView
    private lateinit var navChatLabel: TextView
    private lateinit var navSettingsLabel: TextView

    private lateinit var orbRippleOuter: View
    private lateinit var orbRippleInner: View
    private lateinit var voiceOrbButton: FrameLayout
    private lateinit var orbIcon: ImageView
    private lateinit var messageContainer: LinearLayout
    private lateinit var resultHeadlineText: TextView
    private lateinit var transcriptSubText: TextView
    private lateinit var ttsMetaText: TextView
    private lateinit var approvalRow: LinearLayout
    private lateinit var approveButton: Button
    private lateinit var cancelButton: Button
    private lateinit var undoButton: LinearLayout
    private lateinit var homeWakeCard: LinearLayout
    private lateinit var homeWakeSubtitle: TextView
    private lateinit var homeModelsCard: LinearLayout
    private lateinit var homeModelsSubtitle: TextView
    private lateinit var commandInput: EditText
    private lateinit var sendButton: ImageButton

    private lateinit var labConnectionText: TextView
    private lateinit var labRefreshButton: Button
    private lateinit var modelCardsContainer: LinearLayout
    private lateinit var ttsTestInput: EditText
    private lateinit var ttsTestButton: Button
    private lateinit var ttsNormalizedOutput: TextView
    private lateinit var ttsRateStatus: TextView
    private lateinit var ocrUploadPhotoBtn: Button
    private lateinit var ocrCameraScanBtn: Button
    private lateinit var ocrPreviewImage: ImageView
    private lateinit var ocrMetaText: TextView
    private lateinit var ocrVerifyText: TextView
    private lateinit var ocrResultText: TextView
    private lateinit var ocrReadAloudBtn: Button
    private var lastOcrSpokenSummary = ""

    private lateinit var chatLangBadge: TextView
    private lateinit var chatScroll: ScrollView
    private lateinit var chatMessagesContainer: LinearLayout
    private lateinit var chatInput: EditText
    private lateinit var chatSendButton: ImageButton

    private lateinit var wakeModeSwitch: SwitchCompat
    private lateinit var voicePickerStatus: TextView
    private lateinit var btnVoiceAuto: Button
    private lateinit var btnVoiceHiF: Button
    private lateinit var btnVoiceHiM: Button
    private lateinit var btnVoiceEnF: Button
    private lateinit var setupChecklistStatus: TextView
    private lateinit var btnEnableAccessibility: Button
    private lateinit var btnEnableOverlay: Button
    private lateinit var btnGrantOptionalPerms: Button
    private lateinit var labUrlInput: EditText
    private lateinit var saveLabUrlButton: Button
    private lateinit var labUrlStatusText: TextView

    private val mainHandler = Handler(Looper.getMainLooper())
    private var currentTab = Tab.HOME
    private var isResumed = false
    private var userPaused = false
    private var wakeModeEnabled = true
    private var awakeUntilMs = 0L
    private var micPermissionRequested = false
    private var awaitingTtsCompletion = false
    private var hasExecutedCommand = false
    private var consecutiveErrors = 0
    private var currentRms = 0f
    private var lastNormalizedText = ""
    private var labBaseUrl = VoiceLabClient.DEFAULT_BASE_URL
    private var selectedVoice = DEFAULT_NEURAL_VOICE
    private var pendingCameraQuestion = "What is written here? Answer concisely."

    private var breathingAnimator: ObjectAnimator? = null
    private var dotPulseAnimator: ObjectAnimator? = null

    private val restartListeningRunnable = Runnable {
        if (canAutoListen()) {
            startVoiceCapture(updateHeadlineIfIdle = !hasExecutedCommand)
        }
    }

    private val ttsSafetyResumeRunnable = Runnable {
        if (awaitingTtsCompletion) {
            awaitingTtsCompletion = false
            scheduleListeningRestart(POST_TTS_RESTART_DELAY_MS)
        }
    }

    private val wakeWindowTimeoutRunnable = Runnable {
        if (wakeModeEnabled && !userPaused && !awaitingTtsCompletion) {
            awakeUntilMs = 0L
            setOrbMode(OrbMode.STANDBY)
            showHeadline(
                headline = getString(R.string.headline_standby),
                subtext = getString(R.string.hint_standby),
                isBlocked = false,
                animateText = false
            )
        }
    }

    private val requestOptionalPermissions = registerForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions()
    ) {
        updateSetupChecklist()
    }

    private val requestMicPermission = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) {
            userPaused = false
            consecutiveErrors = 0
            if (isResumed) {
                startVoiceCapture(updateHeadlineIfIdle = true)
            }
        } else {
            userPaused = true
            setOrbMode(OrbMode.PAUSED)
            showHeadline(
                headline = getString(R.string.headline_mic_needed),
                subtext = getString(R.string.hint_mic_permission),
                isBlocked = false
            )
        }
    }

    private val requestCameraPermission = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) {
            openCameraCaptureIntent()
        } else {
            val msg = "Camera permission needed to read photos."
            showHeadline(msg, pendingCameraQuestion, isBlocked = false)
            val spoke = controller.speakSafely(msg)
            resumeAfterFeedback(spoke)
        }
    }

    private val ocrGalleryLauncher = registerForActivityResult(
        ActivityResultContracts.GetContent()
    ) { uri: Uri? ->
        if (uri == null) return@registerForActivityResult
        processSelectedOcrUri(uri)
    }

    private val ocrCameraLauncher = registerForActivityResult(
        ActivityResultContracts.StartActivityForResult()
    ) { result ->
        if (result.resultCode != Activity.RESULT_OK) return@registerForActivityResult
        val bmp = extractThumbnailBitmap(result.data) ?: return@registerForActivityResult
        runOcrInspectorOnBitmap(bmp)
    }

    private val cameraCaptureLauncher = registerForActivityResult(
        ActivityResultContracts.StartActivityForResult()
    ) { result ->
        if (result.resultCode != Activity.RESULT_OK) {
            syncIdleOrbMode()
            if (canAutoListen()) {
                scheduleListeningRestart(POST_COMMAND_RESTART_DELAY_MS)
            }
            return@registerForActivityResult
        }
        val bitmap: Bitmap? = extractThumbnailBitmap(result.data)
        if (bitmap == null) {
            val msg = "Couldn't capture that photo. Please try again."
            showHeadline(msg, pendingCameraQuestion, isBlocked = false)
            val spoke = controller.speakSafely(msg)
            resumeAfterFeedback(spoke)
            return@registerForActivityResult
        }
        val jpegBytes = ByteArrayOutputStream().use { baos ->
            bitmap.compress(Bitmap.CompressFormat.JPEG, 85, baos)
            baos.toByteArray()
        }
        val question = pendingCameraQuestion
        val url = labBaseUrl
        setOrbMode(OrbMode.WORKING)
        showHeadline("Reading image…", getString(R.string.you_said_prefix, question), isBlocked = false, animateText = true)
        ioExecutor.execute {
            val res = voiceLabClient.readImage(url, jpegBytes, question)
            runOnUiThread {
                if (isFinishing || isDestroyed) return@runOnUiThread
                val display = when {
                    res.ok && res.answer.isNotBlank() -> res.answer
                    res.ok && res.text.isNotBlank() -> res.text
                    else -> res.error ?: "Couldn't read that image right now."
                }
                val spokenText = res.answerTts?.takeIf { it.isNotBlank() } ?: display
                showHeadline(display, getString(R.string.you_said_prefix, question), isBlocked = false, animateText = true)
                val spoke = controller.speakSafely(spokenText)
                resumeAfterFeedback(spoke)
            }
        }
    }

    private fun processSelectedOcrUri(uri: Uri) {
        ocrMetaText.text = "Loading photo locally…"
        ioExecutor.execute {
            val bmp = runCatching {
                contentResolver.openInputStream(uri)?.use { stream ->
                    android.graphics.BitmapFactory.decodeStream(stream)
                }
            }.getOrNull()
            runOnUiThread {
                if (isFinishing || isDestroyed) return@runOnUiThread
                if (bmp == null) {
                    ocrMetaText.text = "Couldn't decode selected image."
                    return@runOnUiThread
                }
                val scaled = scaleBitmapDown(bmp, maxDim = 1600)
                runOcrInspectorOnBitmap(scaled)
            }
        }
    }

    private fun scaleBitmapDown(src: Bitmap, maxDim: Int): Bitmap {
        val w = src.width
        val h = src.height
        val longest = maxOf(w, h)
        if (longest <= maxDim) return src
        val ratio = maxDim.toFloat() / longest.toFloat()
        val nw = maxOf(1, (w * ratio).toInt())
        val nh = maxOf(1, (h * ratio).toInt())
        return Bitmap.createScaledBitmap(src, nw, nh, true)
    }

    private fun runOcrInspectorOnBitmap(bitmap: Bitmap) {
        ocrPreviewImage.setImageBitmap(bitmap)
        ocrPreviewImage.visibility = View.VISIBLE
        ocrMetaText.text = "Scanning offline with PP-OCRv5 Hybrid ONNX…"
        ocrVerifyText.visibility = View.GONE
        ocrResultText.visibility = View.GONE
        ocrReadAloudBtn.visibility = View.GONE

        val url = labBaseUrl
        ioExecutor.execute {
            val jpegBytes = ByteArrayOutputStream().use { baos ->
                bitmap.compress(Bitmap.CompressFormat.JPEG, 90, baos)
                baos.toByteArray()
            }
            val res = voiceLabClient.readDocGraph(url, jpegBytes, question = "Scan receipt or text", mode = "auto")
            runOnUiThread {
                if (isFinishing || isDestroyed) return@runOnUiThread
                if (!res.ok) {
                    ocrMetaText.text = "OCR Error: ${res.error ?: res.ocrStatus}"
                    return@runOnUiThread
                }
                val latStr = if (res.latencyS > 0.0) String.format(java.util.Locale.US, "%.2fs", res.latencyS) else "—"
                val linesInfo = if (res.lineCount > 0) "${res.lineCount} lines" else "vision"
                val layoutInfo = if (res.rowCount > 0 || res.tableCount > 0 || res.kvCount > 0) {
                    " · ${res.tableCount} tbl · ${res.kvCount} KV"
                } else ""
                ocrMetaText.text = "${res.engineUsed} · $latStr · $linesInfo$layoutInfo · ${res.trustBoundary}"

                val verifyParts = mutableListOf<String>()
                if (res.gstinStatus != "missing") verifyParts.add("GSTIN: ${res.gstinStatus.uppercase(java.util.Locale.US)}")
                if (res.mathStatus != "not_applicable") verifyParts.add("Bill Math: ${res.mathStatus.uppercase(java.util.Locale.US)}")
                if (res.rupeeSuspects > 0) verifyParts.add("₹→7/2 REVIEW NEEDED!")
                if (res.extractedKvSummary.isNotBlank()) verifyParts.add(res.extractedKvSummary)
                if (res.reviewNote.isNotBlank()) verifyParts.add("Note: ${res.reviewNote}")
                if (verifyParts.isNotEmpty()) {
                    ocrVerifyText.text = verifyParts.joinToString("\n")
                    ocrVerifyText.visibility = View.VISIBLE
                }

                val textBody = res.orderedText.ifBlank { res.rawText }.ifBlank { res.reply }.ifBlank { "(No text detected)" }
                ocrResultText.text = textBody
                ocrResultText.visibility = View.VISIBLE
                lastOcrSpokenSummary = res.reply.ifBlank { textBody.take(240) }
                ocrReadAloudBtn.visibility = View.VISIBLE
            }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        val prefs = getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        labBaseUrl = prefs.getString(PREF_LAB_URL, VoiceLabClient.DEFAULT_BASE_URL)
            ?: VoiceLabClient.DEFAULT_BASE_URL
        selectedVoice = prefs.getString(PREF_SELECTED_VOICE, DEFAULT_NEURAL_VOICE)
            ?: DEFAULT_NEURAL_VOICE
        // Continuous hands-free mode ON by default after first activation (zero repeated button clicks!).
        wakeModeEnabled = prefs.getBoolean(PREF_WAKE_MODE, true)
        micPermissionRequested = savedInstanceState?.getBoolean(KEY_MIC_REQUESTED, false) ?: false
        userPaused = savedInstanceState?.getBoolean(KEY_USER_PAUSED, false) ?: false

        WindowInsetsControllerCompat(window, window.decorView).apply {
            isAppearanceLightStatusBars = true
            isAppearanceLightNavigationBars = false
        }

        toneGenerator = try {
            ToneGenerator(AudioManager.STREAM_NOTIFICATION, 48)
        } catch (_: Throwable) {
            null
        }

        bindViews()
        setupEngines()
        setupListeners()
        seedChatWelcome()

        wakeModeSwitch.isChecked = wakeModeEnabled
        labUrlInput.setText(labBaseUrl)
        updateWakeCardCopy()
        switchTab(Tab.HOME)
        refreshVoiceLab(silent = true)
        renderOfflineModelCards()
    }

    private fun bindViews() {
        statusDot = findViewById(R.id.statusDot)
        statusLabel = findViewById(R.id.statusLabel)
        statusPill = findViewById(R.id.statusPill)

        homeView = findViewById(R.id.homeView)
        labView = findViewById(R.id.labView)
        chatView = findViewById(R.id.chatView)
        settingsView = findViewById(R.id.settingsView)

        navHome = findViewById(R.id.navHome)
        navLab = findViewById(R.id.navLab)
        navChat = findViewById(R.id.navChat)
        navSettings = findViewById(R.id.navSettings)
        navCenterMic = findViewById(R.id.navCenterMic)
        navHomeIcon = findViewById(R.id.navHomeIcon)
        navLabIcon = findViewById(R.id.navLabIcon)
        navChatIcon = findViewById(R.id.navChatIcon)
        navSettingsIcon = findViewById(R.id.navSettingsIcon)
        navHomeLabel = findViewById(R.id.navHomeLabel)
        navLabLabel = findViewById(R.id.navLabLabel)
        navChatLabel = findViewById(R.id.navChatLabel)
        navSettingsLabel = findViewById(R.id.navSettingsLabel)

        orbRippleOuter = findViewById(R.id.orbRippleOuter)
        orbRippleInner = findViewById(R.id.orbRippleInner)
        voiceOrbButton = findViewById(R.id.voiceOrbButton)
        orbIcon = findViewById(R.id.orbIcon)
        messageContainer = findViewById(R.id.messageContainer)
        resultHeadlineText = findViewById(R.id.resultHeadlineText)
        transcriptSubText = findViewById(R.id.transcriptSubText)
        ttsMetaText = findViewById(R.id.ttsMetaText)
        approvalRow = findViewById(R.id.approvalRow)
        approveButton = findViewById(R.id.approveButton)
        cancelButton = findViewById(R.id.cancelButton)
        undoButton = findViewById(R.id.undoButton)
        homeWakeCard = findViewById(R.id.homeWakeCard)
        homeWakeSubtitle = findViewById(R.id.homeWakeSubtitle)
        homeModelsCard = findViewById(R.id.homeModelsCard)
        homeModelsSubtitle = findViewById(R.id.homeModelsSubtitle)
        commandInput = findViewById(R.id.commandInput)
        sendButton = findViewById(R.id.sendButton)

        labConnectionText = findViewById(R.id.labConnectionText)
        labRefreshButton = findViewById(R.id.labRefreshButton)
        modelCardsContainer = findViewById(R.id.modelCardsContainer)
        ttsTestInput = findViewById(R.id.ttsTestInput)
        ttsTestButton = findViewById(R.id.ttsTestButton)
        ttsNormalizedOutput = findViewById(R.id.ttsNormalizedOutput)
        ttsRateStatus = findViewById(R.id.ttsRateStatus)
        ocrUploadPhotoBtn = findViewById(R.id.ocrUploadPhotoBtn)
        ocrCameraScanBtn = findViewById(R.id.ocrCameraScanBtn)
        ocrPreviewImage = findViewById(R.id.ocrPreviewImage)
        ocrMetaText = findViewById(R.id.ocrMetaText)
        ocrVerifyText = findViewById(R.id.ocrVerifyText)
        ocrResultText = findViewById(R.id.ocrResultText)
        ocrReadAloudBtn = findViewById(R.id.ocrReadAloudBtn)

        chatLangBadge = findViewById(R.id.chatLangBadge)
        chatScroll = findViewById(R.id.chatScroll)
        chatMessagesContainer = findViewById(R.id.chatMessagesContainer)
        chatInput = findViewById(R.id.chatInput)
        chatSendButton = findViewById(R.id.chatSendButton)

        wakeModeSwitch = findViewById(R.id.wakeModeSwitch)
        voicePickerStatus = findViewById(R.id.voicePickerStatus)
        btnVoiceAuto = findViewById(R.id.btnVoiceAuto)
        btnVoiceHiF = findViewById(R.id.btnVoiceHiF)
        btnVoiceHiM = findViewById(R.id.btnVoiceHiM)
        btnVoiceEnF = findViewById(R.id.btnVoiceEnF)
        setupChecklistStatus = findViewById(R.id.setupChecklistStatus)
        btnEnableAccessibility = findViewById(R.id.btnEnableAccessibility)
        btnEnableOverlay = findViewById(R.id.btnEnableOverlay)
        btnGrantOptionalPerms = findViewById(R.id.btnGrantOptionalPerms)
        labUrlInput = findViewById(R.id.labUrlInput)
        saveLabUrlButton = findViewById(R.id.saveLabUrlButton)
        labUrlStatusText = findViewById(R.id.labUrlStatusText)
    }

    private fun setupEngines() {
        ttsEngine = AndroidTextToSpeechEngine(
            context = this,
            neuralTtsUrlProvider = { labBaseUrl },
            neuralVoiceProvider = { selectedVoice },
            onSpeakingChanged = { speaking ->
                runOnUiThread {
                    if (!isFinishing && !isDestroyed) {
                        handleTtsSpeakingChanged(speaking)
                    }
                }
            },
            onTtsMeta = { vName, lng, normText ->
                runOnUiThread {
                    if (!isFinishing && !isDestroyed && ::ttsMetaText.isInitialized) {
                        val preview = normText.take(64)
                        ttsMetaText.text = "Voice: $vName ($lng) · $preview"
                        ttsMetaText.visibility = View.VISIBLE
                    }
                }
            }
        )

        controller = AssistantController(
            router = W01CommandRouter.emptyProduction(),
            executor = AndroidActionExecutor(this),
            ttsEngine = ttsEngine
        )

        speechWrapper = AndroidSpeechRecognizerWrapper(
            context = this,
            onResultText = { text, _ ->
                runOnUiThread {
                    consecutiveErrors = 0
                    handleRecognizedSpeech(text)
                }
            },
            onPartialText = { partial ->
                runOnUiThread {
                    if (isResumed && !userPaused && !awaitingTtsCompletion) {
                        if (!wakeModeEnabled || isAwakeWindowActive()) {
                            showHeadline(
                                headline = partial,
                                subtext = getString(R.string.headline_hearing),
                                isBlocked = false,
                                animateText = false
                            )
                        } else if (wakeMatcher.match(partial) !is WakeMatch.None) {
                            setOrbMode(OrbMode.LISTENING)
                            showHeadline(
                                headline = partial,
                                subtext = getString(R.string.headline_hearing),
                                isBlocked = false,
                                animateText = false
                            )
                        }
                    }
                }
            },
            onRmsLevel = { level ->
                runOnUiThread {
                    if (!userPaused && (!wakeModeEnabled || isAwakeWindowActive())) {
                        applyLiveRms(level)
                    }
                }
            },
            onReady = {
                runOnUiThread {
                    if (!userPaused && !awaitingTtsCompletion) {
                        syncIdleOrbMode()
                    }
                }
            },
            onRecoverableSilence = {
                runOnUiThread {
                    if (canAutoListen()) {
                        scheduleListeningRestart(SILENCE_RESTART_DELAY_MS)
                    }
                }
            },
            onError = { code, detail ->
                runOnUiThread {
                    handleSpeechError(code, detail)
                }
            },
            localeProvider = {
                when (selectedVoice) {
                    "indic_hi_male", "indic_hi_female" -> "hi-IN"
                    else -> "en-IN"
                }
            }
        )
    }

    private fun setupListeners() {
        navHome.setOnClickListener { switchTab(Tab.HOME) }
        navLab.setOnClickListener {
            switchTab(Tab.LAB)
            refreshVoiceLab(silent = false)
        }
        navChat.setOnClickListener { switchTab(Tab.CHAT) }
        navSettings.setOnClickListener { switchTab(Tab.SETTINGS) }
        navCenterMic.setOnClickListener { onCenterVoiceTrigger() }

        homeWakeCard.setOnClickListener { switchTab(Tab.SETTINGS) }
        homeModelsCard.setOnClickListener {
            switchTab(Tab.LAB)
            refreshVoiceLab(silent = false)
        }
        statusPill.setOnClickListener { onCenterVoiceTrigger() }
        voiceOrbButton.setOnClickListener { onOrbTapped() }

        approveButton.setOnClickListener {
            val fp = controller.uiState().pendingFingerprint.orEmpty()
            pauseListeningForExecution()
            setOrbMode(OrbMode.WORKING)
            val ui = controller.approvePending(Source.USER_TOUCH, fp, directCallConfirmed = true)
            hasExecutedCommand = true
            renderState(ui)
            resumeAfterFeedback(ui.ttsSpoken)
        }

        cancelButton.setOnClickListener {
            val ui = controller.cancelActive()
            renderState(ui)
            if (canAutoListen()) scheduleListeningRestart(POST_COMMAND_RESTART_DELAY_MS)
        }

        undoButton.setOnClickListener {
            pauseListeningForExecution()
            setOrbMode(OrbMode.WORKING)
            val ui = controller.undoLastAction()
            renderState(ui)
            resumeAfterFeedback(ui.ttsSpoken)
        }

        sendButton.setOnClickListener { submitTypedCommand() }
        commandInput.setOnEditorActionListener { _, actionId, event ->
            val isEnter = event?.keyCode == KeyEvent.KEYCODE_ENTER && event.action == KeyEvent.ACTION_DOWN
            if (actionId == EditorInfo.IME_ACTION_SEND || actionId == EditorInfo.IME_ACTION_DONE || isEnter) {
                submitTypedCommand()
                true
            } else false
        }

        labRefreshButton.setOnClickListener { refreshVoiceLab(silent = false) }
        ttsTestButton.setOnClickListener { runTtsNormalizationTest() }
        findViewById<Button>(R.id.rate1Btn).setOnClickListener { submitTtsRating(1) }
        findViewById<Button>(R.id.rate2Btn).setOnClickListener { submitTtsRating(2) }
        findViewById<Button>(R.id.rate3Btn).setOnClickListener { submitTtsRating(3) }
        findViewById<Button>(R.id.rate4Btn).setOnClickListener { submitTtsRating(4) }
        findViewById<Button>(R.id.rate5Btn).setOnClickListener { submitTtsRating(5) }
        ocrUploadPhotoBtn.setOnClickListener { ocrGalleryLauncher.launch("image/*") }
        ocrCameraScanBtn.setOnClickListener {
            val intent = Intent(MediaStore.ACTION_IMAGE_CAPTURE)
            if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
                runCatching { ocrCameraLauncher.launch(intent) }
                    .onFailure { ocrMetaText.text = "Camera unavailable — try Upload Photo." }
            } else {
                requestCameraPermission.launch(Manifest.permission.CAMERA)
            }
        }
        ocrReadAloudBtn.setOnClickListener {
            val toSpeak = lastOcrSpokenSummary.ifBlank { ocrResultText.text.toString() }
            if (toSpeak.isNotBlank()) controller.speakSafely(toSpeak)
        }

        chatSendButton.setOnClickListener { submitChatMessage() }
        chatInput.setOnEditorActionListener { _, actionId, event ->
            val isEnter = event?.keyCode == KeyEvent.KEYCODE_ENTER && event.action == KeyEvent.ACTION_DOWN
            if (actionId == EditorInfo.IME_ACTION_SEND || actionId == EditorInfo.IME_ACTION_DONE || isEnter) {
                submitChatMessage()
                true
            } else false
        }

        wakeModeSwitch.setOnCheckedChangeListener { _, checked ->
            wakeModeEnabled = checked
            getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
                .edit()
                .putBoolean(PREF_WAKE_MODE, checked)
                .apply()
            awakeUntilMs = 0L
            updateWakeCardCopy()
            if (!checked) {
                cancelPendingTimers()
                speechWrapper?.cancel()
                stopWakeForegroundService()
            } else {
                ensureWakeForegroundServiceRunning()
            }
            updateSetupChecklist()
            if (!userPaused) {
                syncIdleOrbMode()
                if (!checked) {
                    showHeadline(getString(R.string.headline_standby), getString(R.string.hint_standby), false)
                } else {
                    showHeadline(getString(R.string.headline_standby), getString(R.string.hint_standby), false)
                    if (canAutoListen()) startVoiceCapture(updateHeadlineIfIdle = false)
                }
            }
        }

        btnEnableAccessibility.setOnClickListener {
            runCatching {
                startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
            }
        }

        btnEnableOverlay.setOnClickListener {
            if (OverAppVoiceOverlay.canShowSystemOverlay(this)) {
                OverAppVoiceOverlay.triggerFromWake(this)
                updateSetupChecklist()
            } else {
                runCatching {
                    val intent = Intent(
                        Settings.ACTION_MANAGE_OVERLAY_PERMISSION,
                        Uri.parse("package:$packageName")
                    ).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                    startActivity(intent)
                }
            }
        }

        btnGrantOptionalPerms.setOnClickListener {
            requestOptionalPermissions.launch(
                arrayOf(
                    Manifest.permission.READ_CONTACTS,
                    Manifest.permission.CAMERA,
                    Manifest.permission.CALL_PHONE
                )
            )
        }

        val voiceButtons = listOf(
            btnVoiceAuto to "auto",
            btnVoiceHiM to "indic_hi_male",
            btnVoiceHiF to "indic_hi_female",
            btnVoiceEnF to "hf_alpha"
        )
        for ((btn, vCode) in voiceButtons) {
            btn.setOnClickListener {
                selectedVoice = vCode
                getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
                    .edit()
                    .putString(PREF_SELECTED_VOICE, vCode)
                    .apply()
                updateVoicePickerUi()
                controller.speakSafely(
                    when (vCode) {
                        "hf_alpha" -> "This is your English voice."
                        else -> "नमस्ते दोस्त, यह आपकी चुनी हुई हिंदी आवाज़ है।"
                    }
                )
            }
        }
        updateVoicePickerUi()

        saveLabUrlButton.setOnClickListener {
            val url = labUrlInput.text?.toString()?.trim().orEmpty().trimEnd('/')
            if (url.isNotEmpty()) {
                labBaseUrl = url
                getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
                    .edit()
                    .putString(PREF_LAB_URL, labBaseUrl)
                    .apply()
                labUrlStatusText.text = "Testing $labBaseUrl…"
                refreshVoiceLab(silent = false)
            }
        }
    }

    private fun switchTab(tab: Tab) {
        currentTab = tab
        homeView.visibility = if (tab == Tab.HOME) View.VISIBLE else View.GONE
        labView.visibility = if (tab == Tab.LAB) View.VISIBLE else View.GONE
        chatView.visibility = if (tab == Tab.CHAT) View.VISIBLE else View.GONE
        settingsView.visibility = if (tab == Tab.SETTINGS) View.VISIBLE else View.GONE
        if (tab == Tab.SETTINGS) {
            updateSetupChecklist()
            updateVoicePickerUi()
        }

        val activeColor = Color.parseColor("#FF8A5B")
        val inactiveColor = Color.parseColor("#9B928A")
        val activeTint = activeColor
        val inactiveTint = Color.parseColor("#BDB4AC")

        navHomeLabel.setTextColor(if (tab == Tab.HOME) activeColor else inactiveColor)
        navLabLabel.setTextColor(if (tab == Tab.LAB) activeColor else inactiveColor)
        navChatLabel.setTextColor(if (tab == Tab.CHAT) activeColor else inactiveColor)
        navSettingsLabel.setTextColor(if (tab == Tab.SETTINGS) activeColor else inactiveColor)

        navHomeIcon.setColorFilter(if (tab == Tab.HOME) activeTint else inactiveTint)
        navLabIcon.setColorFilter(if (tab == Tab.LAB) activeTint else inactiveTint)
        navChatIcon.setColorFilter(if (tab == Tab.CHAT) activeTint else inactiveTint)
        navSettingsIcon.setColorFilter(if (tab == Tab.SETTINGS) activeTint else inactiveTint)

        if (tab != Tab.HOME) {
            // Stop continuous SpeechRecognizer on non-Home tabs to eliminate unwanted mic chimes.
            cancelPendingTimers()
            speechWrapper?.cancel()
        } else if (canAutoListen()) {
            startVoiceCapture(updateHeadlineIfIdle = false)
        }
    }

    private fun onCenterVoiceTrigger() {
        switchTab(Tab.HOME)
        if (!hasMicPermission()) {
            micPermissionRequested = true
            requestMicPermission.launch(Manifest.permission.RECORD_AUDIO)
            return
        }
        userPaused = false
        awaitingTtsCompletion = false
        consecutiveErrors = 0
        ttsEngine?.stop()
        openActiveWakeWindow(playChime = true)
        startVoiceCapture(updateHeadlineIfIdle = true, forceReset = true)
    }

    private fun onOrbTapped() {
        if (!hasMicPermission()) {
            micPermissionRequested = true
            requestMicPermission.launch(Manifest.permission.RECORD_AUDIO)
            return
        }
        if (userPaused) {
            userPaused = false
            awaitingTtsCompletion = false
            consecutiveErrors = 0
            openActiveWakeWindow(playChime = true)
            startVoiceCapture(updateHeadlineIfIdle = true, forceReset = true)
        } else if (wakeModeEnabled && !isAwakeWindowActive()) {
            awaitingTtsCompletion = false
            openActiveWakeWindow(playChime = true)
            startVoiceCapture(updateHeadlineIfIdle = true, forceReset = true)
        } else {
            userPaused = true
            awakeUntilMs = 0L
            cancelPendingTimers()
            awaitingTtsCompletion = false
            speechWrapper?.cancel()
            ttsEngine?.stop()
            setOrbMode(OrbMode.PAUSED)
            showHeadline(
                headline = getString(R.string.headline_paused),
                subtext = getString(R.string.hint_tap_to_resume),
                isBlocked = false
            )
        }
    }

    private fun handleRecognizedSpeech(rawText: String) {
        if (awaitingTtsCompletion || userPaused) return

        // Direct mode OR inside an active rolling 30s conversation window:
        if (!wakeModeEnabled || isAwakeWindowActive()) {
            // Even if awake, strip optional leading "Hey Avi" cleanly.
            val cleaned = when (val m = wakeMatcher.match(rawText)) {
                is WakeMatch.WakeOnly -> {
                    openActiveWakeWindow(playChime = true)
                    scheduleListeningRestart(SILENCE_RESTART_DELAY_MS)
                    return
                }
                is WakeMatch.WakeWithCommand -> m.commandText
                WakeMatch.None -> rawText
            }
            // Keep rolling 30s window alive so the user NEVER has to tap the button between turns!
            awakeUntilMs = System.currentTimeMillis() + ACTIVE_WAKE_WINDOW_MS
            mainHandler.removeCallbacks(wakeWindowTimeoutRunnable)
            mainHandler.postDelayed(wakeWindowTimeoutRunnable, ACTIVE_WAKE_WINDOW_MS)
            executeCommand(cleaned, Source.USER_VOICE)
            return
        }

        // Standby Wake Mode: ignore everyday chatter unless utterance starts with "Hey Mitter".
        when (val match = wakeMatcher.match(rawText)) {
            WakeMatch.None -> {
                setOrbMode(OrbMode.STANDBY)
                if (canAutoListen()) {
                    scheduleListeningRestart(SILENCE_RESTART_DELAY_MS)
                }
            }
            is WakeMatch.WakeOnly -> {
                openActiveWakeWindow(playChime = true)
                if (canAutoListen()) {
                    scheduleListeningRestart(SILENCE_RESTART_DELAY_MS)
                }
            }
            is WakeMatch.WakeWithCommand -> {
                playWakeChime()
                executeCommand(match.commandText, Source.USER_VOICE)
            }
        }
    }

    private fun openActiveWakeWindow(playChime: Boolean) {
        awakeUntilMs = System.currentTimeMillis() + ACTIVE_WAKE_WINDOW_MS
        if (playChime) playWakeChime()
        mainHandler.removeCallbacks(wakeWindowTimeoutRunnable)
        mainHandler.postDelayed(wakeWindowTimeoutRunnable, ACTIVE_WAKE_WINDOW_MS)
        setOrbMode(OrbMode.LISTENING)
        showHeadline(
            headline = getString(R.string.headline_listening),
            subtext = getString(R.string.hint_tap_to_pause),
            isBlocked = false,
            animateText = true
        )
    }

    private fun playWakeChime() {
        try {
            toneGenerator?.startTone(ToneGenerator.TONE_PROP_BEEP, 80)
        } catch (_: Throwable) {
            // Safe ignore if device audio stream is restricted.
        }
    }

    private fun isAwakeWindowActive(): Boolean = System.currentTimeMillis() < awakeUntilMs

    private fun updateWakeCardCopy() {
        homeWakeSubtitle.text = if (wakeModeEnabled) "Hands-free · Say Hey Avi" else "Quiet standby · Tap orb"
    }

    // --- Voice Lab Network Calls ---

    private fun refreshVoiceLab(silent: Boolean) {
        if (!silent) labConnectionText.text = "Connecting to $labBaseUrl…"
        val url = labBaseUrl
        ioExecutor.execute {
            val snap = voiceLabClient.fetchModels(url)
            runOnUiThread {
                if (isFinishing || isDestroyed) return@runOnUiThread
                applyModelsSnapshot(snap)
            }
        }
    }

    private fun applyModelsSnapshot(snap: ModelsSnapshot) {
        if (snap.connected) {
            labConnectionText.text = "Connected · ${snap.benchmarkClips} benchmark clips · ${snap.ttsRatingsCount}/${snap.ttsDpoTarget} DPO ratings"
            val liveUrl = VoiceLabClient.activeBaseUrl ?: labBaseUrl
            labUrlStatusText.text = "Connected to $liveUrl"
            homeModelsSubtitle.text = "${snap.ttsRatingsCount}/${snap.ttsDpoTarget} ratings"
            ttsRateStatus.text = "Saved ratings: ${snap.ttsRatingsCount}/${snap.ttsDpoTarget} (Vol 1 §10 DPO target)."
            renderModelCards(snap.cards)
        } else {
            labConnectionText.text = snap.error ?: "Offline — start PC Voice Lab"
            labUrlStatusText.text = "Couldn't reach $labBaseUrl (same Wi-Fi required)"
            homeModelsSubtitle.text = "Offline · Tap Lab"
            renderOfflineModelCards()
        }
    }

    private fun renderOfflineModelCards() {
        val fallback = listOf(
            ModelCardSnapshot("stt-indic", "Baatcheet-STT · Indic", "IndicConformer 120M (MIT)", "Awaiting Kaggle GPU", null, null),
            ModelCardSnapshot("stt-qwen", "Baatcheet-STT · Qwen3", "Qwen3-ASR (Apache-2.0)", "Awaiting Kaggle GPU", null, null),
            ModelCardSnapshot("tts", "Baatcheet-TTS · Voice", "T1 Normalizer (417 rules) + DPO", "Connect LAN for ratings", null, null),
            ModelCardSnapshot("wake", "Baatcheet-Wake · Hey Avi", "Phase 1 Fuzzy Gate · Phase 2 ONNX", "Phase 1", null, null)
        )
        renderModelCards(fallback)
    }

    private fun renderModelCards(cards: List<ModelCardSnapshot>) {
        modelCardsContainer.removeAllViews()
        for (c in cards) {
            val card = LinearLayout(this).apply {
                orientation = LinearLayout.VERTICAL
                setBackgroundResource(R.drawable.bg_card_white)
                val pad = dpToPx(16)
                setPadding(pad, pad, pad, pad)
                layoutParams = LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT,
                    LinearLayout.LayoutParams.WRAP_CONTENT
                ).apply { bottomMargin = dpToPx(10) }
            }

            val topRow = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
            }
            val title = TextView(this).apply {
                text = c.name
                textSize = 15f
                maxLines = 1
                ellipsize = TextUtils.TruncateAt.END
                setTextColor(Color.parseColor("#141210"))
                typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
                layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply {
                    marginEnd = dpToPx(8)
                }
            }
            val badge = TextView(this).apply {
                text = c.status
                textSize = 10f
                setTextColor(Color.parseColor("#C83414"))
                setBackgroundResource(R.drawable.bg_pill_soft_ember)
                setPadding(dpToPx(9), dpToPx(3), dpToPx(9), dpToPx(3))
            }
            topRow.addView(title)
            topRow.addView(badge)

            val baseText = TextView(this).apply {
                text = c.base
                textSize = 12f
                setTextColor(Color.parseColor("#786E65"))
                setPadding(0, dpToPx(4), 0, 0)
            }

            val metricsStr = when {
                c.postFtAccPct != null && c.baselineAccPct != null ->
                    "Accuracy: ${c.baselineAccPct}% -> ${c.postFtAccPct}%"
                c.baselineAccPct != null ->
                    "Baseline Accuracy: ${c.baselineAccPct}% (Post-FT pending)"
                c.id.contains("stt") ->
                    "Accuracy: Not measured yet (run Kaggle 2×T4)"
                else -> "Private on-device target"
            }
            val metricsView = TextView(this).apply {
                text = metricsStr
                textSize = 12f
                setTextColor(Color.parseColor("#3E3731"))
                setPadding(0, dpToPx(6), 0, 0)
            }

            card.addView(topRow)
            card.addView(baseText)
            card.addView(metricsView)
            modelCardsContainer.addView(card)
        }
    }

    private fun runTtsNormalizationTest() {
        val text = ttsTestInput.text?.toString()?.trim().orEmpty()
        if (text.isEmpty()) return
        hideKeyboard(ttsTestInput)
        ttsNormalizedOutput.text = "Normalizing via Baatcheet-TTS T1…"
        val url = labBaseUrl
        ioExecutor.execute {
            val res = voiceLabClient.normalizeForTts(url, text)
            runOnUiThread {
                if (isFinishing || isDestroyed) return@runOnUiThread
                if (res.ok) {
                    lastNormalizedText = res.normalizedText
                    ttsNormalizedOutput.text = "[${res.languageLabel}]\n${res.normalizedText}"
                    controller.speakSafely(res.normalizedText)
                } else {
                    lastNormalizedText = text
                    ttsNormalizedOutput.text = "Offline preview (speaking raw text): $text"
                    controller.speakSafely(text)
                }
            }
        }
    }

    private fun submitTtsRating(score: Int) {
        val text = ttsTestInput.text?.toString()?.trim().orEmpty()
        if (text.isEmpty()) return
        val norm = lastNormalizedText.ifBlank { text }
        ttsRateStatus.text = "Saving rating $score/5…"
        val url = labBaseUrl
        ioExecutor.execute {
            val res = voiceLabClient.rateTtsHumanFeeling(url, text, norm, score)
            runOnUiThread {
                if (isFinishing || isDestroyed) return@runOnUiThread
                if (res.ok) {
                    ttsRateStatus.text = "Saved $score/5! Total DPO ratings: ${res.totalRatings}/200"
                    homeModelsSubtitle.text = "${res.totalRatings}/200 ratings"
                } else {
                    ttsRateStatus.text = res.error ?: "Couldn't save rating"
                }
            }
        }
    }

    // --- Auto-Language-Switch Chat ---

    private fun seedChatWelcome() {
        addChatBubble(
            text = "Hi! Talk naturally in Hindi, Hinglish, or English — I'll detect the language and either run phone commands safely or reply here.",
            isUser = false
        )
    }

    private fun submitChatMessage() {
        val msg = chatInput.text?.toString()?.trim().orEmpty()
        if (msg.isEmpty()) return
        chatInput.text?.clear()
        hideKeyboard(chatInput)
        addChatBubble(msg, isUser = true)

        // Check if it maps cleanly to a known phone action first.
        val routed = W01CommandRouter().route(msg, Source.USER_TOUCH)
        if (routed.card.action != ActionId.ASK_USER && routed.card.action != ActionId.UNSUPPORTED && routed.clarifyQuestion == null) {
            val ui = controller.handleCommand(msg, Source.USER_TOUCH, readDeviceState())
            addChatBubble("Action: ${ui.displayMessage}", isUser = false)
            return
        }

        val url = labBaseUrl
        ioExecutor.execute {
            val res = voiceLabClient.chat(url, msg)
            runOnUiThread {
                if (isFinishing || isDestroyed) return@runOnUiThread
                chatLangBadge.text = res.detectedLangLabel
                val replyText = if (res.backendConnected && !res.reply.isNullOrBlank()) {
                    res.reply
                } else {
                    res.detail ?: "Voice Lab offline — run Ollama (qwen2.5:1.5b) or train Baatcheet-Brain on Kaggle for open-ended replies."
                }
                addChatBubble(replyText, isUser = false)
                if (res.backendConnected) {
                    controller.speakSafely(res.replyTts?.takeIf { it.isNotBlank() } ?: replyText)
                }
            }
        }
    }

    private fun addChatBubble(text: String, isUser: Boolean) {
        val row = LinearLayout(this).apply {
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply { bottomMargin = dpToPx(8) }
            gravity = if (isUser) Gravity.END else Gravity.START
        }
        val bubble = TextView(this).apply {
            this.text = text
            textSize = 14f
            setLineSpacing(0f, 1.2f)
            setTextColor(if (isUser) Color.WHITE else Color.parseColor("#141210"))
            setBackgroundResource(if (isUser) R.drawable.bg_chat_bubble_user else R.drawable.bg_chat_bubble_bot)
            setPadding(dpToPx(14), dpToPx(10), dpToPx(14), dpToPx(10))
            maxWidth = dpToPx(276)
        }
        row.addView(bubble)
        chatMessagesContainer.addView(row)
        chatScroll.post { chatScroll.fullScroll(View.FOCUS_DOWN) }
    }

    // --- Existing Core Command Execution & Lifecycle ---

    override fun onSaveInstanceState(outState: Bundle) {
        super.onSaveInstanceState(outState)
        outState.putBoolean(KEY_MIC_REQUESTED, micPermissionRequested)
        outState.putBoolean(KEY_USER_PAUSED, userPaused)
    }

    override fun onResume() {
        super.onResume()
        isResumed = true
        consecutiveErrors = 0

        if (!hasMicPermission()) {
            if (!micPermissionRequested) {
                micPermissionRequested = true
                requestMicPermission.launch(Manifest.permission.RECORD_AUDIO)
            } else {
                setOrbMode(OrbMode.PAUSED)
                showHeadline(
                    headline = getString(R.string.headline_mic_needed),
                    subtext = getString(R.string.hint_mic_permission),
                    isBlocked = false,
                    animateText = false
                )
            }
            return
        }

        if (canAutoListen()) {
            // Hand mic cleanly to foreground Activity SpeechRecognizer (avoids Android 11 AudioRecord conflict).
            pauseWakeForegroundService()
            syncIdleOrbMode()
            startVoiceCapture(updateHeadlineIfIdle = !hasExecutedCommand)
        } else if (userPaused) {
            setOrbMode(OrbMode.PAUSED)
        } else {
            // Calm standby with ZERO looping Google mic-on chimes until user taps the orb/mic.
            setOrbMode(OrbMode.STANDBY)
            if (!hasExecutedCommand) {
                showHeadline(getString(R.string.headline_standby), getString(R.string.hint_standby), false, false)
            }
        }
        updateSetupChecklist()
    }

    private fun pauseWakeForegroundService() {
        if (WakeWordForegroundService.currentState == WakeServiceState.LISTENING) {
            runCatching { startService(WakeWordForegroundService.createPauseIntent(this)) }
        }
    }

    private fun ensureWakeForegroundServiceRunning() {
        if (!wakeModeEnabled || !hasMicPermission() || userPaused) return
        if (WakeWordForegroundService.currentState == WakeServiceState.LISTENING) return
        runCatching {
            ContextCompat.startForegroundService(this, WakeWordForegroundService.createStartIntent(this))
            Log.i("BaatcheetAct", "Started WakeWordForegroundService (Hey Avi ONNX)")
        }.onFailure { t ->
            Log.w("BaatcheetAct", "Failed to start WakeWordForegroundService", t)
        }
    }

    private fun stopWakeForegroundService() {
        runCatching {
            startService(WakeWordForegroundService.createStopIntent(this))
        }
    }

    private fun updateVoicePickerUi() {
        if (!::voicePickerStatus.isInitialized) return
        voicePickerStatus.text = when (selectedVoice) {
            "indic_hi_female" -> "Active: indic_hi_female (92–93% WordAcc · 0.23s)"
            "indic_hi_male" -> "Active: indic_hi_male (100% WordAcc · 0.18s!)"
            "hf_alpha" -> "Active: hf_alpha (Kokoro EN)"
            else -> "Active: auto (HI indic_hi_male 100% · EN hf_alpha)"
        }
        val mapping = listOf(
            btnVoiceAuto to "auto",
            btnVoiceHiM to "indic_hi_male",
            btnVoiceHiF to "indic_hi_female",
            btnVoiceEnF to "hf_alpha"
        )
        for ((btn, vCode) in mapping) {
            val active = selectedVoice == vCode
            btn.setBackgroundResource(if (active) R.drawable.bg_btn_ember_pill else R.drawable.bg_pill_outline)
            btn.setTextColor(if (active) Color.WHITE else Color.parseColor("#141210"))
        }
    }

    private fun updateSetupChecklist() {
        if (!::setupChecklistStatus.isInitialized) return
        val mic = hasMicPermission()
        val wake = WakeWordForegroundService.currentState == WakeServiceState.LISTENING
        val a11y = BaatcheetAccessibilityService.isConnected()
        val overlay = OverAppVoiceOverlay.canShowSystemOverlay(this)
        val contacts = ContextCompat.checkSelfPermission(this, Manifest.permission.READ_CONTACTS) == PackageManager.PERMISSION_GRANTED
        val cam = ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED
        val call = ContextCompat.checkSelfPermission(this, Manifest.permission.CALL_PHONE) == PackageManager.PERMISSION_GRANTED
        fun badge(ok: Boolean) = if (ok) "ON" else "OFF"
        setupChecklistStatus.text = buildString {
            append("• Mic: ${badge(mic)}\n")
            append("• Background “Hey Avi”: ${badge(wake)}\n")
            append("• Screen Control (Accessibility): ${badge(a11y)}\n")
            append("• Floating Pill Over Apps: ${badge(overlay)}\n")
            append("• Contacts: ${badge(contacts)}  ·  Camera: ${badge(cam)}  ·  Call: ${badge(call)}")
        }
    }

    override fun onPause() {
        isResumed = false
        cancelPendingTimers()
        mainHandler.removeCallbacks(wakeWindowTimeoutRunnable)
        awaitingTtsCompletion = false
        speechWrapper?.cancel()
        ttsEngine?.stop()
        stopAmbientAnimations()
        // Hand mic to background WakeWordForegroundService ("Hey Avi" ONNX) so
        // Baatcheet stays alive over Dialer / WhatsApp / YouTube / Home screen!
        ensureWakeForegroundServiceRunning()
        super.onPause()
    }

    override fun onDestroy() {
        cancelPendingTimers()
        mainHandler.removeCallbacks(wakeWindowTimeoutRunnable)
        stopAmbientAnimations()
        speechWrapper?.close()
        speechWrapper = null
        ttsEngine?.close()
        ttsEngine = null
        toneGenerator?.release()
        toneGenerator = null
        ioExecutor.shutdownNow()
        super.onDestroy()
    }

    private fun submitTypedCommand() {
        val text = commandInput.text?.toString()?.trim().orEmpty()
        if (text.isEmpty()) return
        commandInput.text?.clear()
        hideKeyboard(commandInput)
        val cleaned = when (val m = wakeMatcher.match(text)) {
            is WakeMatch.WakeWithCommand -> m.commandText
            is WakeMatch.WakeOnly -> {
                openActiveWakeWindow(playChime = true)
                return
            }
            WakeMatch.None -> text
        }
        executeCommand(cleaned, Source.USER_TOUCH)
    }

    private fun executeCommand(rawText: String, source: Source) {
        pauseListeningForExecution()
        if (!userPaused) setOrbMode(OrbMode.WORKING)
        hasExecutedCommand = true

        // Direct camera-read / photo-click intents go straight to the camera vision flow.
        if (isCameraReadIntent(rawText)) {
            Log.i("BaatcheetAct", "camera_read_intent text='$rawText'")
            launchCameraReadFlow(rawText)
            return
        }

        // Voice-Access-style on-screen actions ("click 7", "press 4", "scroll down", "go back", "type ...").
        val screenAction = ScreenActionParser.parse(rawText)
        if (screenAction != null) {
            Log.i("BaatcheetAct", "screen_action=$screenAction text='$rawText'")
            val (ok, replyMsg) = BaatcheetAccessibilityService.execute(screenAction)
            val isBlocked = screenAction is ScreenAction.Blocked
            showHeadline(replyMsg, getString(R.string.you_said_prefix, rawText), isBlocked = isBlocked, animateText = true)
            if (!ok && !BaatcheetAccessibilityService.isConnected() && !isBlocked) {
                runCatching {
                    startActivity(Intent(android.provider.Settings.ACTION_ACCESSIBILITY_SETTINGS).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
                }
            }
            val spoke = controller.speakSafely(replyMsg)
            resumeAfterFeedback(spoke)
            return
        }

        val ui = controller.handleCommand(
            rawText = rawText,
            source = source,
            deviceState = readDeviceState(),
            speakFallback = false
        )
        Log.i("BaatcheetAct", "w01 action=${ui.lastCard?.action} proof=${ui.proofStatus} msg='${ui.displayMessage}'")
        val isFallbackMiss = ui.lastCard?.action == ActionId.UNSUPPORTED ||
            ui.displayMessage == "I didn't quite catch that — say it another way?" ||
            ui.displayMessage == "समझ नहीं आया — दोबारा बोलेंगे?"

        if (isFallbackMiss) {
            // Do NOT flash/speak fake "didn't catch that" before the real AI Brain plans/replies!
            ttsEngine?.stop()
            showHeadline("Thinking…", getString(R.string.you_said_prefix, rawText), false, animateText = true)
            val url = labBaseUrl
            ioExecutor.execute {
                val res = voiceLabClient.planAction(url, rawText)
                runOnUiThread {
                    if (isFinishing || isDestroyed) return@runOnUiThread
                    handleBrainActionResult(res, rawText, source)
                }
            }
            return
        }

        renderState(ui)
        resumeAfterFeedback(ui.ttsSpoken)
    }

    private fun handleBrainActionResult(
        res: com.baatcheet.assistant.lab.BrainActionResult,
        rawText: String,
        source: Source
    ) {
        if (!res.backendConnected) {
            val offlineMsg = res.error ?: "PC Voice Lab offline — connect Wi-Fi to chat with Baatcheet Brain."
            showHeadline(offlineMsg, getString(R.string.you_said_prefix, rawText), false, animateText = true)
            val spoke = controller.speakSafely("I couldn't reach Baatcheet Brain on Wi-Fi.")
            resumeAfterFeedback(spoke)
            return
        }
        if (res.safetyBlocked) {
            val blockedMsg = res.reply.ifBlank { "This action isn't allowed for safety" }
            showHeadline(blockedMsg, getString(R.string.you_said_prefix, rawText), isBlocked = true, animateText = true)
            val spoke = controller.speakSafely(blockedMsg)
            resumeAfterFeedback(spoke)
            return
        }
        if (res.action == "camera_read") {
            launchCameraReadFlow(rawText)
            return
        }
        val brainScreen = BrainScreenActionMapper.toScreenAction(res.action, res.args)
        if (brainScreen != null) {
            val (ok, replyMsg) = BaatcheetAccessibilityService.execute(brainScreen)
            val isBlocked = brainScreen is ScreenAction.Blocked
            val shown = if (ok) (res.reply.ifBlank { replyMsg }) else replyMsg
            showHeadline(shown, getString(R.string.you_said_prefix, rawText), isBlocked = isBlocked, animateText = true)
            if (!ok && !BaatcheetAccessibilityService.isConnected() && !isBlocked) {
                runCatching {
                    startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
                }
            }
            val spoke = controller.speakSafely(shown)
            resumeAfterFeedback(spoke)
            return
        }
        val mappedAction = mapBrainActionToActionId(res.action)
        if (mappedAction != null) {
            val normalizedArgs = normalizeBrainArgs(res.action, res.args)
            val card = ActionCard(
                id = UUID.randomUUID().toString(),
                action = mappedAction,
                args = normalizedArgs,
                source = source,
                confidence = res.confidence,
                requiresConfirmation = res.requiresConfirmation
            )
            // Always pass through TrustFirewall -> AndroidActionExecutor (zero bypass!).
            val preferredReply = res.replyTts?.takeIf { it.isNotBlank() } ?: res.reply.takeIf { it.isNotBlank() }
            val brainUi = controller.handleActionCard(
                card = card,
                transcript = rawText,
                deviceState = readDeviceState(),
                preferredReply = preferredReply
            )
            renderState(brainUi)
            resumeAfterFeedback(brainUi.ttsSpoken)
            return
        }
        val display = res.reply.ifBlank { "I didn't quite catch that — say it another way?" }
        val spokenText = res.replyTts?.takeIf { it.isNotBlank() } ?: display
        showHeadline(display, getString(R.string.you_said_prefix, rawText), false, animateText = true)
        val spoke = controller.speakSafely(spokenText)
        resumeAfterFeedback(spoke)
    }

    private fun launchCameraReadFlow(question: String) {
        pendingCameraQuestion = question.trim().ifBlank { "What is written here? Answer concisely." }
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            openCameraCaptureIntent()
        } else {
            requestCameraPermission.launch(Manifest.permission.CAMERA)
        }
    }

    private fun openCameraCaptureIntent() {
        val intent = Intent(MediaStore.ACTION_IMAGE_CAPTURE)
        try {
            showHeadline("Opening camera…", pendingCameraQuestion, isBlocked = false, animateText = true)
            cameraCaptureLauncher.launch(intent)
        } catch (_: Throwable) {
            val msg = "No camera app available on this device."
            showHeadline(msg, pendingCameraQuestion, isBlocked = false, animateText = true)
            val spoke = controller.speakSafely(msg)
            resumeAfterFeedback(spoke)
        }
    }

    private fun extractThumbnailBitmap(data: Intent?): Bitmap? {
        if (data == null) return null
        return try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                data.getParcelableExtra("data", Bitmap::class.java)
            } else {
                @Suppress("DEPRECATION")
                data.extras?.get("data") as? Bitmap
            }
        } catch (_: Throwable) {
            null
        }
    }

    private fun pauseListeningForExecution() {
        cancelPendingTimers()
        mainHandler.removeCallbacks(wakeWindowTimeoutRunnable)
        awaitingTtsCompletion = false
        wavRecorder.stop()
        speechWrapper?.cancel()
    }

    private fun shouldUseIndicConformerStt(): Boolean {
        // Use fast Telegram TinyASR INT4 (41.8× RT, real digits + WhatsApp/GST) with automatic
        // IndicConformer-HI empty-output fallback across ALL active modes when awake!
        return isAwakeWindowActive()
    }

    private fun startVoiceCapture(updateHeadlineIfIdle: Boolean, forceReset: Boolean = false) {
        if (!canAutoListen()) return
        cancelPendingTimers()
        syncIdleOrbMode()
        if (updateHeadlineIfIdle) {
            if (wakeModeEnabled && !isAwakeWindowActive()) {
                showHeadline(getString(R.string.headline_standby), getString(R.string.hint_standby), false, false)
            } else {
                showHeadline(getString(R.string.headline_listening), getString(R.string.hint_tap_to_pause), false, false)
            }
        }
        if (shouldUseIndicConformerStt()) {
            speechWrapper?.cancel()
            val sttLang = if (selectedVoice == "hf_alpha") "en" else "hi"
            wavRecorder.startOnce(
                onRmsLevel = { lvl -> runOnUiThread { currentRms = lvl } },
                onWavReady = { wavBytes ->
                    runOnUiThread {
                        if (isFinishing || isDestroyed) return@runOnUiThread
                        showHeadline("Thinking…", "TinyASR INT4 · IndicConformer", false, true)
                    }
                    ioExecutor.execute {
                        val txt = voiceLabClient.transcribeWav(wavBytes, lang = sttLang, engine = "auto", baseUrl = labBaseUrl)
                        runOnUiThread {
                            if (isFinishing || isDestroyed) return@runOnUiThread
                            if (!txt.isNullOrBlank()) {
                                consecutiveErrors = 0
                                Log.i("BaatcheetSTT", "indic_conformer_result='$txt'")
                                handleRecognizedSpeech(txt)
                            } else {
                                Log.w("BaatcheetSTT", "indic_conformer_empty_or_offline_fallback")
                                speechWrapper?.startListening(forceReset = true)
                            }
                        }
                    }
                },
                onSilence = {
                    runOnUiThread {
                        if (canAutoListen()) scheduleListeningRestart(SILENCE_RESTART_DELAY_MS)
                    }
                },
                onError = { msg ->
                    runOnUiThread {
                        Log.w("BaatcheetSTT", "wav_recorder_err=$msg fallback_sr")
                        speechWrapper?.startListening(forceReset = true)
                    }
                },
            )
            return
        }
        wavRecorder.stop()
        speechWrapper?.startListening(forceReset = forceReset)
    }

    private fun syncIdleOrbMode() {
        if (userPaused || !hasMicPermission()) {
            setOrbMode(OrbMode.PAUSED)
        } else if (wakeModeEnabled && !isAwakeWindowActive()) {
            setOrbMode(OrbMode.STANDBY)
        } else {
            setOrbMode(OrbMode.LISTENING)
        }
    }

    private fun resumeAfterFeedback(ttsSpoken: Boolean) {
        if (userPaused || !hasMicPermission() || !isResumed) {
            syncIdleOrbMode()
            return
        }
        if (ttsSpoken) {
            awaitingTtsCompletion = true
            mainHandler.removeCallbacks(ttsSafetyResumeRunnable)
            mainHandler.postDelayed(ttsSafetyResumeRunnable, TTS_SAFETY_TIMEOUT_MS)
        } else {
            awaitingTtsCompletion = false
            scheduleListeningRestart(POST_COMMAND_RESTART_DELAY_MS)
        }
    }

    private fun handleTtsSpeakingChanged(speaking: Boolean) {
        if (speaking) {
            if (!userPaused) {
                awaitingTtsCompletion = true
                speechWrapper?.cancel()
                mainHandler.removeCallbacks(restartListeningRunnable)
                setOrbMode(OrbMode.WORKING)
            }
        } else if (awaitingTtsCompletion) {
            awaitingTtsCompletion = false
            mainHandler.removeCallbacks(ttsSafetyResumeRunnable)
            if (canAutoListen()) {
                scheduleListeningRestart(POST_TTS_RESTART_DELAY_MS)
            } else {
                syncIdleOrbMode()
            }
        }
    }

    private fun handleSpeechError(code: String, detail: String) {
        if (code == "AUD-02") {
            userPaused = true
            setOrbMode(OrbMode.PAUSED)
            showHeadline(getString(R.string.headline_mic_needed), getString(R.string.hint_mic_permission), false)
            return
        }
        if (code == "STT-01") {
            userPaused = true
            setOrbMode(OrbMode.PAUSED)
            showHeadline(detail, getString(R.string.hint_command), false)
            return
        }
        consecutiveErrors++
        if (canAutoListen()) {
            // Calm capped backoff so quiet rooms never auto-pause Standby unexpectedly.
            val delayMs = when {
                consecutiveErrors <= 1 -> 900L
                consecutiveErrors == 2 -> 1800L
                consecutiveErrors == 3 -> 3500L
                else -> 6500L
            }
            scheduleListeningRestart(delayMs)
        }
    }

    private fun scheduleListeningRestart(delayMs: Long) {
        mainHandler.removeCallbacks(restartListeningRunnable)
        mainHandler.postDelayed(restartListeningRunnable, delayMs)
    }

    private fun cancelPendingTimers() {
        mainHandler.removeCallbacks(restartListeningRunnable)
        mainHandler.removeCallbacks(ttsSafetyResumeRunnable)
    }

    private fun canAutoListen(): Boolean =
        isResumed &&
            !userPaused &&
            !awaitingTtsCompletion &&
            hasMicPermission() &&
            currentTab == Tab.HOME &&
            (wakeModeEnabled || isAwakeWindowActive())

    private fun hasMicPermission(): Boolean = ContextCompat.checkSelfPermission(
        this, Manifest.permission.RECORD_AUDIO
    ) == PackageManager.PERMISSION_GRANTED

    private fun readDeviceState(): DeviceState {
        val kg = getSystemService(Context.KEYGUARD_SERVICE) as KeyguardManager
        return DeviceState(locked = kg.isKeyguardLocked)
    }

    private fun renderState(ui: AssistantUiState) {
        val subtext = ui.lastTranscript?.takeIf { it.isNotBlank() }?.let {
            getString(R.string.you_said_prefix, it)
        }
        showHeadline(ui.displayMessage, subtext, ui.isBlocked, animateText = true)
        if (ui.awaitingApproval) {
            approveButton.text = if (ui.awaitingTouchOnly) getString(R.string.btn_confirm_touch) else getString(R.string.btn_confirm)
            fadeVisibility(approvalRow, true)
            fadeVisibility(undoButton, false)
        } else {
            fadeVisibility(approvalRow, false)
            fadeVisibility(undoButton, ui.undoAvailable)
        }
    }

    private fun showHeadline(headline: String, subtext: String?, isBlocked: Boolean, animateText: Boolean = true) {
        if (isBlocked) {
            messageContainer.setBackgroundResource(R.drawable.bg_alert_blocked)
            messageContainer.setPadding(dpToPx(18), dpToPx(14), dpToPx(18), dpToPx(14))
            resultHeadlineText.textSize = 18f
            resultHeadlineText.setTextColor(Color.parseColor("#991B1B"))
            transcriptSubText.setTextColor(Color.parseColor("#7F1D1D"))
        } else {
            messageContainer.background = null
            messageContainer.setPadding(dpToPx(10), dpToPx(4), dpToPx(10), dpToPx(4))
            resultHeadlineText.textSize = 24f
            resultHeadlineText.setTextColor(Color.parseColor("#141210"))
            transcriptSubText.setTextColor(Color.parseColor("#6F665D"))
        }
        val textChanged = resultHeadlineText.text.toString() != headline
        resultHeadlineText.text = headline
        if (subtext.isNullOrBlank()) {
            transcriptSubText.visibility = View.GONE
        } else {
            transcriptSubText.visibility = View.VISIBLE
            transcriptSubText.text = subtext
        }
        if (animateText && textChanged) {
            messageContainer.animate().cancel()
            messageContainer.alpha = 0.35f
            messageContainer.animate().alpha(1f).setDuration(220L).start()
        } else {
            messageContainer.alpha = 1f
        }
    }

    private fun fadeVisibility(view: View, show: Boolean) {
        if (show) {
            if (view.visibility != View.VISIBLE) {
                view.alpha = 0f
                view.visibility = View.VISIBLE
                view.animate().alpha(1f).setDuration(200L).start()
            }
        } else {
            if (view.visibility == View.VISIBLE) {
                view.animate().cancel()
                view.visibility = View.GONE
            }
        }
    }

    private fun setOrbMode(mode: OrbMode) {
        when (mode) {
            OrbMode.STANDBY -> {
                statusDot.setBackgroundResource(R.drawable.bg_status_dot_standby)
                statusLabel.text = getString(R.string.status_standby)
                voiceOrbButton.setBackgroundResource(R.drawable.bg_voice_orb_standby)
                voiceOrbButton.contentDescription = getString(R.string.cd_voice_orb_resume)
                orbIcon.setImageResource(R.drawable.ic_mic)
                orbRippleOuter.setBackgroundResource(R.drawable.bg_orb_ripple_idle)
                orbRippleInner.setBackgroundResource(R.drawable.bg_orb_ripple_idle)
                stopAmbientAnimations()
                resetOrbScale()
            }
            OrbMode.LISTENING -> {
                statusDot.setBackgroundResource(R.drawable.bg_status_dot_listening)
                statusLabel.text = getString(R.string.status_listening)
                voiceOrbButton.setBackgroundResource(R.drawable.bg_voice_orb_active)
                voiceOrbButton.contentDescription = getString(R.string.cd_voice_orb_pause)
                orbIcon.setImageResource(R.drawable.ic_mic)
                orbRippleOuter.setBackgroundResource(R.drawable.bg_orb_ripple_outer)
                orbRippleInner.setBackgroundResource(R.drawable.bg_orb_ripple_inner)
                startAmbientAnimations()
            }
            OrbMode.WORKING -> {
                statusDot.setBackgroundResource(R.drawable.bg_status_dot_working)
                statusLabel.text = getString(R.string.status_working)
                voiceOrbButton.setBackgroundResource(R.drawable.bg_voice_orb_active)
                orbIcon.setImageResource(R.drawable.ic_mic)
                orbRippleOuter.setBackgroundResource(R.drawable.bg_orb_ripple_outer)
                orbRippleInner.setBackgroundResource(R.drawable.bg_orb_ripple_inner)
                startAmbientAnimations()
            }
            OrbMode.PAUSED -> {
                statusDot.setBackgroundResource(R.drawable.bg_status_dot_paused)
                statusLabel.text = getString(R.string.status_paused)
                voiceOrbButton.setBackgroundResource(R.drawable.bg_voice_orb_idle)
                voiceOrbButton.contentDescription = getString(R.string.cd_voice_orb_resume)
                orbIcon.setImageResource(R.drawable.ic_mic_off)
                orbRippleOuter.setBackgroundResource(R.drawable.bg_orb_ripple_idle)
                orbRippleInner.setBackgroundResource(R.drawable.bg_orb_ripple_idle)
                stopAmbientAnimations()
                resetOrbScale()
            }
        }
    }

    private fun applyLiveRms(level: Float) {
        if (userPaused) return
        currentRms = (currentRms * 0.52f) + (level * 0.48f)
        val orbScale = 1.0f + (currentRms * 0.09f)
        val innerScale = 1.0f + (currentRms * 0.16f)
        val outerScale = 1.0f + (currentRms * 0.25f)
        voiceOrbButton.animate().scaleX(orbScale).scaleY(orbScale).setDuration(80L).start()
        orbRippleInner.animate().scaleX(innerScale).scaleY(innerScale).setDuration(90L).start()
        orbRippleOuter.animate().scaleX(outerScale).scaleY(outerScale).setDuration(110L).start()
    }

    private fun startAmbientAnimations() {
        if (breathingAnimator == null) {
            val alpha = PropertyValuesHolder.ofFloat(View.ALPHA, 0.45f, 1.0f)
            breathingAnimator = ObjectAnimator.ofPropertyValuesHolder(orbRippleOuter, alpha).apply {
                duration = 2100L
                repeatCount = ValueAnimator.INFINITE
                repeatMode = ValueAnimator.REVERSE
                interpolator = AccelerateDecelerateInterpolator()
                start()
            }
        }
        if (dotPulseAnimator == null) {
            dotPulseAnimator = ObjectAnimator.ofFloat(statusDot, View.ALPHA, 0.45f, 1.0f).apply {
                duration = 1200L
                repeatCount = ValueAnimator.INFINITE
                repeatMode = ValueAnimator.REVERSE
                interpolator = AccelerateDecelerateInterpolator()
                start()
            }
        }
    }

    private fun stopAmbientAnimations() {
        breathingAnimator?.cancel()
        breathingAnimator = null
        dotPulseAnimator?.cancel()
        dotPulseAnimator = null
        statusDot.alpha = 1f
    }

    private fun resetOrbScale() {
        voiceOrbButton.animate().scaleX(1f).scaleY(1f).setDuration(180L).start()
        orbRippleInner.animate().scaleX(1f).scaleY(1f).setDuration(180L).start()
        orbRippleOuter.animate().scaleX(1f).scaleY(1f).alpha(0.75f).setDuration(180L).start()
        currentRms = 0f
    }

    private fun hideKeyboard(view: View) {
        val imm = getSystemService(Context.INPUT_METHOD_SERVICE) as? InputMethodManager
        imm?.hideSoftInputFromWindow(view.windowToken, 0)
        view.clearFocus()
    }

    private fun dpToPx(dp: Int): Int = (dp * resources.displayMetrics.density).toInt()
}
