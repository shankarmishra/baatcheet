package com.baatcheet.assistant.assistant

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Color
import android.graphics.PixelFormat
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.provider.Settings
import android.util.Log
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.WindowManager
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.TextView
import com.baatcheet.assistant.R
import com.baatcheet.assistant.actions.AndroidActionExecutor
import com.baatcheet.assistant.core.model.ActionCard
import com.baatcheet.assistant.core.model.ActionId
import com.baatcheet.assistant.core.model.DeviceState
import com.baatcheet.assistant.core.model.Source
import com.baatcheet.assistant.core.router.NavKind
import com.baatcheet.assistant.core.router.ScreenAction
import com.baatcheet.assistant.core.router.ScreenActionParser
import com.baatcheet.assistant.core.router.W01CommandRouter
import com.baatcheet.assistant.lab.VoiceLabClient
import com.baatcheet.assistant.speech.AndroidSpeechRecognizerWrapper
import com.baatcheet.assistant.speech.AndroidTextToSpeechEngine
import java.util.UUID
import java.util.concurrent.Executors

/**
 * Pure-Kotlin mapper turning structured AI Brain `screen_*` actions into
 * safe [ScreenAction] commands routed through [BaatcheetAccessibilityService].
 */
object BrainScreenActionMapper {
    fun toScreenAction(action: String, args: Map<String, String>): ScreenAction? {
        return when (action.trim().lowercase()) {
            "screen_click" -> {
                val target = (args["target"] ?: args["label"] ?: args["button"] ?: "").trim()
                if (target.isEmpty()) null
                else if (ScreenActionParser.isBlockedLabel(target)) {
                    ScreenAction.Blocked("sensitive_button_blocked", target)
                } else {
                    ScreenAction.Click(target)
                }
            }
            "screen_scroll" -> {
                val dir = (args["direction"] ?: "down").trim().lowercase()
                ScreenAction.Scroll(forward = dir != "up")
            }
            "screen_nav" -> {
                val kind = when ((args["kind"] ?: args["nav"] ?: "back").trim().lowercase()) {
                    "home" -> NavKind.HOME
                    "recents", "recent" -> NavKind.RECENTS
                    else -> NavKind.BACK
                }
                ScreenAction.GlobalNav(kind)
            }
            "screen_type" -> {
                val text = (args["text"] ?: args["value"] ?: "").trim()
                if (text.isEmpty()) null
                else if (ScreenActionParser.isBlockedLabel(text)) {
                    ScreenAction.Blocked("sensitive_text_blocked", text)
                } else {
                    ScreenAction.TypeText(text)
                }
            }
            else -> null
        }
    }
}

/**
 * Compact draggable floating "Avi" voice pill & transcript chip that stays OVER any open app
 * (Dialer, YouTube, WhatsApp, Instagram, Settings) so `rootInActiveWindow` stays that target app!
 *
 * Uses `TYPE_ACCESSIBILITY_OVERLAY` when [BaatcheetAccessibilityService] is connected (no extra
 * draw-over-apps dialog needed!), or falls back to `TYPE_APPLICATION_OVERLAY` when
 * `Settings.canDrawOverlays(context)` is granted by the user.
 */
class OverAppVoiceOverlay(
    private val context: Context,
    private val useAccessibilityWindow: Boolean
) {
    companion object {
        private const val TAG = "BaatcheetOverlay"
        private const val PREFS_NAME = "baatcheet_v3_prefs"
        private const val PREF_LAB_URL = "pref_lab_url_v2"
        private const val SESSION_TTL_MS = 30_000L

        @Volatile
        var activeInstance: OverAppVoiceOverlay? = null
            private set

        fun isShowing(): Boolean = activeInstance?.rootView != null

        fun canShowSystemOverlay(context: Context): Boolean =
            Settings.canDrawOverlays(context) || BaatcheetAccessibilityService.isConnected()

        fun triggerFromWake(context: Context): Boolean {
            val existing = activeInstance
            if (existing != null) {
                existing.activateListeningWindow()
                return true
            }
            val a11yCtx = BaatcheetAccessibilityService.serviceContext()
            if (a11yCtx != null) {
                val overlay = OverAppVoiceOverlay(a11yCtx, useAccessibilityWindow = true)
                overlay.show(startListeningNow = true)
                return true
            }
            if (Settings.canDrawOverlays(context)) {
                val overlay = OverAppVoiceOverlay(context.applicationContext, useAccessibilityWindow = false)
                overlay.show(startListeningNow = true)
                return true
            }
            return false
        }
    }

    private val mainHandler = Handler(Looper.getMainLooper())
    private val ioExecutor = Executors.newSingleThreadExecutor()
    private val windowManager = context.getSystemService(Context.WINDOW_SERVICE) as WindowManager
    private val voiceLabClient = VoiceLabClient()
    private val controller = AssistantController(
        router = W01CommandRouter.emptyProduction(),
        executor = AndroidActionExecutor(context),
        ttsEngine = null
    )

    private var ttsEngine: AndroidTextToSpeechEngine? = null
    private var speechWrapper: AndroidSpeechRecognizerWrapper? = null
    private var rootView: LinearLayout? = null
    private var pillIcon: ImageView? = null
    private var statusChip: TextView? = null
    private var listening = false
    private var awaitingTts = false
    private var activeUntilMs = 0L

    private val restartRunnable = Runnable {
        if (listening && !awaitingTts && System.currentTimeMillis() < activeUntilMs) {
            speechWrapper?.startListening(forceReset = false)
        } else if (listening && System.currentTimeMillis() >= activeUntilMs) {
            stopListening()
        }
    }

    private val ttsSafetyRunnable = Runnable {
        if (awaitingTts) {
            awaitingTts = false
            scheduleNextTurn()
        }
    }

    private fun readLabUrl(): String {
        val prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        return prefs.getString(PREF_LAB_URL, VoiceLabClient.DEFAULT_BASE_URL)
            ?: VoiceLabClient.DEFAULT_BASE_URL
    }

    fun show(startListeningNow: Boolean = false) {
        mainHandler.post {
            if (rootView != null) {
                if (startListeningNow) activateListeningWindow()
                return@post
            }
            if (!useAccessibilityWindow && !Settings.canDrawOverlays(context)) {
                Log.w(TAG, "Overlay permission not granted")
                return@post
            }
            try {
                initEngines()
                val view = buildView()
                val overlayType = if (useAccessibilityWindow && Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                    WindowManager.LayoutParams.TYPE_ACCESSIBILITY_OVERLAY
                } else {
                    WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY
                }
                val lp = WindowManager.LayoutParams(
                    WindowManager.LayoutParams.WRAP_CONTENT,
                    WindowManager.LayoutParams.WRAP_CONTENT,
                    overlayType,
                    // FLAG_NOT_FOCUSABLE ensures the underlying app keeps focus & remains rootInActiveWindow!
                    WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
                        WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN,
                    PixelFormat.TRANSLUCENT
                ).apply {
                    gravity = Gravity.END or Gravity.CENTER_VERTICAL
                    x = dp(10)
                    y = dp(-40)
                }
                attachDragAndClick(view, lp)
                windowManager.addView(view, lp)
                rootView = view
                activeInstance = this
                WakeWordForegroundService.onWakeOverAppHandler = {
                    activateListeningWindow()
                    true
                }
                Log.i(TAG, "overlay_shown a11yWindow=$useAccessibilityWindow")
                if (startListeningNow) activateListeningWindow()
            } catch (t: Throwable) {
                Log.w(TAG, "Failed to show floating Avi overlay", t)
            }
        }
    }

    fun activateListeningWindow() {
        mainHandler.post {
            // Release WakeWordForegroundService AudioRecord before opening SpeechRecognizer.
            if (WakeWordForegroundService.currentState == WakeServiceState.LISTENING) {
                runCatching { context.startService(WakeWordForegroundService.createPauseIntent(context)) }
            }
            activeUntilMs = System.currentTimeMillis() + SESSION_TTL_MS
            listening = true
            awaitingTts = false
            updateChip("Listening over app…", active = true)
            speechWrapper?.startListening(forceReset = true)
        }
    }

    fun stopListening() {
        mainHandler.post {
            listening = false
            awaitingTts = false
            mainHandler.removeCallbacks(restartRunnable)
            mainHandler.removeCallbacks(ttsSafetyRunnable)
            speechWrapper?.cancel()
            updateChip(null, active = false)
            // Hand mic back to background "Hey Avi" ONNX standby.
            if (WakeWordForegroundService.currentState == WakeServiceState.PAUSED) {
                runCatching { context.startService(WakeWordForegroundService.createStartIntent(context)) }
            }
        }
    }

    fun dismiss() {
        mainHandler.post {
            listening = false
            awaitingTts = false
            mainHandler.removeCallbacks(restartRunnable)
            mainHandler.removeCallbacks(ttsSafetyRunnable)
            speechWrapper?.close()
            speechWrapper = null
            ttsEngine?.close()
            ttsEngine = null
            rootView?.let { v ->
                runCatching { windowManager.removeView(v) }
            }
            rootView = null
            pillIcon = null
            statusChip = null
            if (activeInstance === this) {
                activeInstance = null
                WakeWordForegroundService.onWakeOverAppHandler = null
            }
            ioExecutor.shutdownNow()
            Log.i(TAG, "overlay_dismissed")
        }
    }

    private fun initEngines() {
        ttsEngine = AndroidTextToSpeechEngine(
            context = context,
            neuralTtsUrlProvider = { readLabUrl() },
            neuralVoiceProvider = { "auto" },
            onSpeakingChanged = { speaking ->
                mainHandler.post {
                    if (speaking) {
                        awaitingTts = true
                        speechWrapper?.cancel()
                        mainHandler.removeCallbacks(restartRunnable)
                    } else if (awaitingTts) {
                        awaitingTts = false
                        mainHandler.removeCallbacks(ttsSafetyRunnable)
                        scheduleNextTurn()
                    }
                }
            }
        )
        speechWrapper = AndroidSpeechRecognizerWrapper(
            context = context,
            onResultText = { text, _ ->
                mainHandler.post {
                    handleSpokenCommand(text)
                }
            },
            onPartialText = { partial ->
                mainHandler.post {
                    if (listening && !awaitingTts && partial.isNotBlank()) {
                        updateChip(partial, active = true)
                    }
                }
            },
            onRmsLevel = { _ -> },
            onReady = { },
            onRecoverableSilence = {
                mainHandler.post { scheduleNextTurn(delayMs = 800L) }
            },
            onError = { _, _ ->
                mainHandler.post {
                    if (listening) scheduleNextTurn(delayMs = 1200L)
                }
            }
        )
    }

    private fun handleSpokenCommand(rawText: String) {
        val clean = rawText.trim()
        if (clean.isEmpty()) {
            scheduleNextTurn()
            return
        }
        val low = clean.lowercase()
        if (low == "stop" || low == "ruko" || low == "band karo" || low == "close" || low == "बंद करो" || low == "रुको") {
            stopListening()
            return
        }

        // Refresh rolling active window on every turn so user can chain commands naturally!
        activeUntilMs = System.currentTimeMillis() + SESSION_TTL_MS
        speechWrapper?.cancel()
        updateChip("“$clean”", active = true)

        // 1. Direct safe on-screen action ("click 7", "4 dabao", "scroll down", "go back", "type hi")
        val directScreen = ScreenActionParser.parse(clean)
        if (directScreen != null) {
            val (ok, reply) = BaatcheetAccessibilityService.execute(directScreen)
            Log.i(TAG, "overlay_screen_action ok=$ok action=$directScreen reply='$reply'")
            updateChip(reply, active = true)
            speakAndContinue(reply)
            return
        }

        // 2. Dynamic fast-lane device command (zero fake contacts!)
        val ui = controller.handleCommand(
            rawText = clean,
            source = Source.USER_VOICE,
            deviceState = DeviceState(locked = false),
            speakFallback = false
        )
        val isMiss = ui.lastCard?.action == ActionId.UNSUPPORTED ||
            ui.displayMessage == "I didn't quite catch that — say it another way?" ||
            ui.displayMessage == "समझ नहीं आया — दोबारा बोलेंगे?"
        if (!isMiss) {
            updateChip(ui.displayMessage, active = true)
            speakAndContinue(ui.displayMessage)
            return
        }

        // 3. AI Brain planner (supports screen_click / screen_scroll / screen_nav / screen_type + chat!)
        updateChip("Thinking…", active = true)
        val url = readLabUrl()
        ioExecutor.execute {
            val res = voiceLabClient.planAction(url, clean)
            mainHandler.post {
                if (rootView == null) return@post
                if (!res.backendConnected) {
                    val msg = "Voice Lab offline — tap pill to retry."
                    updateChip(msg, active = true)
                    speakAndContinue(msg)
                    return@post
                }
                if (res.safetyBlocked) {
                    val msg = res.reply.ifBlank { "Blocked for safety." }
                    updateChip(msg, active = true)
                    speakAndContinue(msg)
                    return@post
                }
                val brainScreen = BrainScreenActionMapper.toScreenAction(res.action, res.args)
                if (brainScreen != null) {
                    val (ok, reply) = BaatcheetAccessibilityService.execute(brainScreen)
                    Log.i(TAG, "overlay_brain_screen ok=$ok action=$brainScreen reply='$reply'")
                    val finalMsg = if (ok) (res.reply.ifBlank { reply }) else reply
                    updateChip(finalMsg, active = true)
                    speakAndContinue(finalMsg)
                    return@post
                }
                val mapped = com.baatcheet.assistant.ui.MainActivity.mapBrainActionToActionId(res.action)
                if (mapped != null) {
                    val card = ActionCard(
                        id = UUID.randomUUID().toString(),
                        action = mapped,
                        args = com.baatcheet.assistant.ui.MainActivity.normalizeBrainArgs(res.action, res.args),
                        source = Source.USER_VOICE,
                        confidence = res.confidence,
                        requiresConfirmation = res.requiresConfirmation
                    )
                    val brainUi = controller.handleActionCard(
                        card = card,
                        transcript = clean,
                        deviceState = DeviceState(locked = false),
                        preferredReply = res.replyTts?.takeIf { it.isNotBlank() } ?: res.reply.takeIf { it.isNotBlank() }
                    )
                    updateChip(brainUi.displayMessage, active = true)
                    speakAndContinue(brainUi.displayMessage)
                    return@post
                }
                val reply = res.reply.ifBlank { "Okay." }
                val spoken = res.replyTts?.takeIf { it.isNotBlank() } ?: reply
                updateChip(reply, active = true)
                speakAndContinue(spoken)
            }
        }
    }

    private fun speakAndContinue(text: String) {
        val engine = ttsEngine
        if (engine != null && text.isNotBlank()) {
            awaitingTts = true
            mainHandler.removeCallbacks(ttsSafetyRunnable)
            mainHandler.postDelayed(ttsSafetyRunnable, 18_000L)
            engine.speak(text)
        } else {
            scheduleNextTurn()
        }
    }

    private fun scheduleNextTurn(delayMs: Long = 450L) {
        mainHandler.removeCallbacks(restartRunnable)
        if (listening && System.currentTimeMillis() < activeUntilMs) {
            mainHandler.postDelayed(restartRunnable, delayMs)
        } else if (listening) {
            stopListening()
        }
    }

    private fun buildView(): LinearLayout {
        val container = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        val chip = TextView(context).apply {
            visibility = View.GONE
            textSize = 13f
            typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
            setTextColor(Color.parseColor("#FAF6F0"))
            maxWidth = dp(215)
            maxLines = 2
            setPadding(dp(12), dp(8), dp(12), dp(8))
            background = GradientDrawable().apply {
                setColor(Color.parseColor("#E61C1714"))
                cornerRadius = dp(18).toFloat()
            }
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply { marginEnd = dp(8) }
        }
        val pill = LinearLayout(context).apply {
            gravity = Gravity.CENTER
            val size = dp(52)
            layoutParams = LinearLayout.LayoutParams(size, size)
            elevation = dp(8).toFloat()
            background = GradientDrawable().apply {
                shape = GradientDrawable.OVAL
                setColor(Color.parseColor("#1C1714"))
                setStroke(dp(2), Color.parseColor("#E85D2A"))
            }
        }
        val icon = ImageView(context).apply {
            setImageResource(R.drawable.ic_mic)
            layoutParams = LinearLayout.LayoutParams(dp(24), dp(24))
        }
        pill.addView(icon)
        container.addView(chip)
        container.addView(pill)
        statusChip = chip
        pillIcon = icon
        return container
    }

    private fun updateChip(text: String?, active: Boolean) {
        val chip = statusChip ?: return
        val parentPill = (pillIcon?.parent as? View)
        (parentPill?.background as? GradientDrawable)?.setColor(
            if (active) Color.parseColor("#E85D2A") else Color.parseColor("#1C1714")
        )
        if (text.isNullOrBlank()) {
            chip.visibility = View.GONE
        } else {
            chip.text = text
            chip.visibility = View.VISIBLE
        }
    }

    @SuppressLint("ClickableViewAccessibility")
    private fun attachDragAndClick(view: View, lp: WindowManager.LayoutParams) {
        var initX = 0
        var initY = 0
        var touchX = 0f
        var touchY = 0f
        var moved = false
        view.setOnTouchListener { _, ev ->
            when (ev.action) {
                MotionEvent.ACTION_DOWN -> {
                    initX = lp.x
                    initY = lp.y
                    touchX = ev.rawX
                    touchY = ev.rawY
                    moved = false
                    true
                }
                MotionEvent.ACTION_MOVE -> {
                    val dx = (touchX - ev.rawX).toInt()
                    val dy = (ev.rawY - touchY).toInt()
                    if (kotlin.math.abs(dx) > dp(6) || kotlin.math.abs(dy) > dp(6)) moved = true
                    lp.x = initX + dx
                    lp.y = initY + dy
                    runCatching { windowManager.updateViewLayout(view, lp) }
                    true
                }
                MotionEvent.ACTION_UP -> {
                    if (!moved) {
                        if (listening) stopListening() else activateListeningWindow()
                    }
                    true
                }
                else -> false
            }
        }
    }

    private fun dp(v: Int): Int = (v * context.resources.displayMetrics.density).toInt()
}
