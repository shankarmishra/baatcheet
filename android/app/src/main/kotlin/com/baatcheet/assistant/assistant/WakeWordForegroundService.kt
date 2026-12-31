package com.baatcheet.assistant.assistant

import android.Manifest
import android.annotation.SuppressLint
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.content.pm.ServiceInfo
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.Build
import android.os.IBinder
import android.os.PowerManager
import android.util.Log
import androidx.core.app.NotificationCompat
import androidx.core.content.ContextCompat
import com.baatcheet.assistant.R
import com.baatcheet.assistant.lab.VoiceLabClient
import com.baatcheet.assistant.ui.MainActivity
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Explicit lifecycle states for [WakeWordForegroundService].
 */
enum class WakeServiceState {
    STOPPED,
    STARTING,
    STANDBY_ENGINE_UNAVAILABLE,
    LISTENING,
    PAUSED,
    ERROR
}

enum class WakeServiceAction {
    START,
    PAUSE,
    RESUME,
    STOP,
    SET_TTS_SPEAKING,
    UNKNOWN
}

enum class WakeEngineStatus {
    READY,
    ENGINE_NOT_BUNDLED,
    ERROR
}

data class WakeEngineResult(
    val status: WakeEngineStatus,
    val detected: Boolean = false,
    val probability: Double = 0.0,
    val threshold: Double = WakeWordForegroundService.DEFAULT_WAKE_THRESHOLD,
    val detail: String = ""
)

/**
 * Pure-Kotlin hook for an on-device wake-word model (`hey_avi_v1.onnx` via ORT Mobile).
 * Implementations MUST never fake wake detections when unavailable.
 */
interface WakeEngine {
    val modelId: String
    val isAvailable: Boolean
    fun scoreWindow(pcm16Mono16k: ShortArray, ttsSpeaking: Boolean): WakeEngineResult
    fun close()
}

/**
 * Default honest standby engine returned when ORT Mobile / `hey_avi_v1.onnx`
 * is not bundled inside the APK.
 */
class UnbundledWakeEngine(
    override val modelId: String = VoiceLabClient.WAKE_MODEL_ID
) : WakeEngine {
    override val isAvailable: Boolean = false

    override fun scoreWindow(pcm16Mono16k: ShortArray, ttsSpeaking: Boolean): WakeEngineResult {
        return WakeEngineResult(
            status = WakeEngineStatus.ENGINE_NOT_BUNDLED,
            detected = false,
            probability = 0.0,
            threshold = WakeWordForegroundService.effectiveThreshold(ttsSpeaking),
            detail = WakeWordForegroundService.STATUS_ENGINE_NOT_BUNDLED
        )
    }

    override fun close() = Unit
}

/**
 * Pure-Kotlin description of the foreground standby notification so copy and
 * action buttons are directly JVM unit-testable.
 */
data class WakeNotificationSpec(
    val title: String,
    val text: String,
    val primaryActionLabel: String,
    val primaryActionIntent: String,
    val stopActionLabel: String,
    val stopActionIntent: String,
    val isOngoing: Boolean
)

/**
 * Pure-Kotlin, RAM-only circular PCM ring buffer.
 * - Fixed capacity (default 2.0 seconds @ 16 kHz = 32,000 Short samples = 64 KB RAM).
 * - ZERO disk writes and ZERO network uploads of pre-wake audio.
 * - [clear] overwrites samples with zeroes so discarded audio does not linger in RAM.
 */
class PcmRingBuffer(
    val capacitySamples: Int = WakeWordForegroundService.BUFFER_CAPACITY_SAMPLES
) {
    init {
        require(capacitySamples > 0) { "capacitySamples must be positive" }
    }

    private val buffer = ShortArray(capacitySamples)
    private var writeIndex = 0
    private var filled = 0
    private var totalWritten = 0L

    @get:Synchronized
    val size: Int
        get() = filled

    @get:Synchronized
    val isFull: Boolean
        get() = filled == capacitySamples

    @get:Synchronized
    val totalSamplesWritten: Long
        get() = totalWritten

    @Synchronized
    fun write(samples: ShortArray, offset: Int = 0, length: Int = samples.size - offset) {
        require(offset >= 0 && length >= 0 && offset + length <= samples.size) {
            "Invalid write slice: offset=$offset, length=$length, size=${samples.size}"
        }
        if (length == 0) return

        // If caller writes more than capacity, keep only the most recent capacitySamples.
        var srcPos = offset
        var remaining = length
        if (remaining > capacitySamples) {
            val skip = remaining - capacitySamples
            srcPos += skip
            remaining = capacitySamples
        }

        val firstChunk = minOf(remaining, capacitySamples - writeIndex)
        samples.copyInto(buffer, destinationOffset = writeIndex, startIndex = srcPos, endIndex = srcPos + firstChunk)
        writeIndex = (writeIndex + firstChunk) % capacitySamples

        val secondChunk = remaining - firstChunk
        if (secondChunk > 0) {
            samples.copyInto(
                buffer,
                destinationOffset = 0,
                startIndex = srcPos + firstChunk,
                endIndex = srcPos + firstChunk + secondChunk
            )
            writeIndex = secondChunk
        }

        filled = minOf(capacitySamples, filled + length)
        totalWritten += length.toLong()
    }

    /**
     * Returns a chronological copy (oldest → newest) of the buffered samples in RAM.
     */
    @Synchronized
    fun snapshot(): ShortArray {
        val out = ShortArray(filled)
        if (filled == 0) return out
        val start = if (filled < capacitySamples) 0 else writeIndex
        val firstChunk = minOf(filled, capacitySamples - start)
        buffer.copyInto(out, destinationOffset = 0, startIndex = start, endIndex = start + firstChunk)
        val secondChunk = filled - firstChunk
        if (secondChunk > 0) {
            buffer.copyInto(out, destinationOffset = firstChunk, startIndex = 0, endIndex = secondChunk)
        }
        return out
    }

    /**
     * Returns chronological little-endian PCM16 bytes in RAM (zero disk I/O).
     */
    @Synchronized
    fun snapshotPcm16LeBytes(): ByteArray {
        val samples = snapshot()
        val bytes = ByteArray(samples.size * 2)
        for (i in samples.indices) {
            val v = samples[i].toInt()
            bytes[i * 2] = (v and 0xFF).toByte()
            bytes[i * 2 + 1] = ((v ushr 8) and 0xFF).toByte()
        }
        return bytes
    }

    @Synchronized
    fun clear() {
        buffer.fill(0)
        writeIndex = 0
        filled = 0
    }
}

/**
 * Pure-Kotlin state machine governing [WakeWordForegroundService] transitions.
 */
class WakeServiceStateMachine(initialState: WakeServiceState = WakeServiceState.STOPPED) {
    var state: WakeServiceState = initialState
        private set

    fun onStartRequested(): WakeServiceState {
        state = WakeServiceState.STARTING
        return state
    }

    fun onEngineReady(): WakeServiceState {
        state = WakeServiceState.LISTENING
        return state
    }

    fun onEngineUnavailable(): WakeServiceState {
        state = WakeServiceState.STANDBY_ENGINE_UNAVAILABLE
        return state
    }

    fun onPauseRequested(): WakeServiceState {
        state = when (state) {
            WakeServiceState.LISTENING,
            WakeServiceState.STARTING,
            WakeServiceState.STANDBY_ENGINE_UNAVAILABLE -> WakeServiceState.PAUSED
            else -> state
        }
        return state
    }

    fun onResumeRequested(engineAvailable: Boolean): WakeServiceState {
        state = when (state) {
            WakeServiceState.PAUSED,
            WakeServiceState.STANDBY_ENGINE_UNAVAILABLE ->
                if (engineAvailable) WakeServiceState.LISTENING else WakeServiceState.STANDBY_ENGINE_UNAVAILABLE
            WakeServiceState.STOPPED -> WakeServiceState.STARTING
            else -> state
        }
        return state
    }

    fun onError(): WakeServiceState {
        state = WakeServiceState.ERROR
        return state
    }

    fun onStopRequested(): WakeServiceState {
        state = WakeServiceState.STOPPED
        return state
    }
}

/**
 * Honest Android 11+ microphone foreground service (`foregroundServiceType="microphone"`).
 * - Displays a persistent low-importance notification ("Hey Avi ready") with Pause/Resume & Stop.
 * - Captures 16 kHz mono PCM16 into a RAM-only 2.0s circular ring buffer (no disk writes, no uploads).
 * - Enforces TTS-speaking barge-in guard threshold (`0.78` vs `0.50`).
 * - Uses [WakeEngine] hook for `hey_avi_v1.onnx`; reports explicit `ENGINE_NOT_BUNDLED` when
 *   ONNX Runtime Mobile is not packaged — never fakes wake detections.
 */
class WakeWordForegroundService : Service() {

    companion object {
        const val ACTION_START = "com.baatcheet.assistant.action.WAKE_START"
        const val ACTION_PAUSE = "com.baatcheet.assistant.action.WAKE_PAUSE"
        const val ACTION_RESUME = "com.baatcheet.assistant.action.WAKE_RESUME"
        const val ACTION_STOP = "com.baatcheet.assistant.action.WAKE_STOP"
        const val ACTION_SET_TTS_SPEAKING = "com.baatcheet.assistant.action.SET_TTS_SPEAKING"
        const val EXTRA_TTS_SPEAKING = "extra_tts_speaking"

        const val CHANNEL_ID = "baatcheet_wake_standby"
        const val NOTIFICATION_ID = 4102

        const val SAMPLE_RATE_HZ = 16_000
        const val BUFFER_SECONDS = 2
        const val BUFFER_CAPACITY_SAMPLES = SAMPLE_RATE_HZ * BUFFER_SECONDS

        const val DEFAULT_WAKE_THRESHOLD = VoiceLabClient.WAKE_DEFAULT_THRESHOLD
        const val TTS_GUARD_THRESHOLD = VoiceLabClient.WAKE_TTS_SPEAKING_THRESHOLD
        const val STATUS_ENGINE_NOT_BUNDLED = "ENGINE_NOT_BUNDLED"

        private const val LOG_TAG = "BaatcheetWakeSvc"
        private const val WAKELOCK_TAG = "baatcheet:wake_standby"
        private const val READ_CHUNK_SAMPLES = 1_280 // 80 ms @ 16 kHz
        private const val WAKELOCK_TIMEOUT_MS = 10 * 60 * 1000L

        @Volatile
        var currentState: WakeServiceState = WakeServiceState.STOPPED
            private set

        @Volatile
        var ttsSpeakingGuard: Boolean = false

        /**
         * Optional hook registered by the floating over-app overlay controller.
         * Returns true if the wake trigger was handled without pulling focus away from the active app.
         */
        @Volatile
        var onWakeOverAppHandler: (() -> Boolean)? = null

        fun effectiveThreshold(ttsSpeaking: Boolean): Double =
            VoiceLabClient.effectiveWakeThreshold(ttsSpeaking)

        fun shouldTriggerWake(
            probability: Double,
            ttsSpeaking: Boolean,
            engineAvailable: Boolean
        ): Boolean {
            if (!engineAvailable) return false
            return probability >= effectiveThreshold(ttsSpeaking)
        }

        fun resolveAction(action: String?): WakeServiceAction = when (action) {
            ACTION_START -> WakeServiceAction.START
            ACTION_PAUSE -> WakeServiceAction.PAUSE
            ACTION_RESUME -> WakeServiceAction.RESUME
            ACTION_STOP -> WakeServiceAction.STOP
            ACTION_SET_TTS_SPEAKING -> WakeServiceAction.SET_TTS_SPEAKING
            else -> WakeServiceAction.UNKNOWN
        }

        fun buildNotificationSpec(
            state: WakeServiceState,
            ttsSpeaking: Boolean
        ): WakeNotificationSpec {
            val thr = effectiveThreshold(ttsSpeaking)
            val guardLabel = if (ttsSpeaking) " · TTS guard $thr" else ""
            return when (state) {
                WakeServiceState.LISTENING -> WakeNotificationSpec(
                    title = "Hey Avi ready",
                    text = "On-device RAM-only standby (16 kHz)$guardLabel",
                    primaryActionLabel = "Pause",
                    primaryActionIntent = ACTION_PAUSE,
                    stopActionLabel = "Stop",
                    stopActionIntent = ACTION_STOP,
                    isOngoing = true
                )
                WakeServiceState.PAUSED -> WakeNotificationSpec(
                    title = "Hey Avi paused",
                    text = "Microphone standby paused",
                    primaryActionLabel = "Resume",
                    primaryActionIntent = ACTION_RESUME,
                    stopActionLabel = "Stop",
                    stopActionIntent = ACTION_STOP,
                    isOngoing = true
                )
                WakeServiceState.STANDBY_ENGINE_UNAVAILABLE -> WakeNotificationSpec(
                    title = "Hey Avi standby",
                    text = "$STATUS_ENGINE_NOT_BUNDLED — tap Pause or Stop anytime$guardLabel",
                    primaryActionLabel = "Pause",
                    primaryActionIntent = ACTION_PAUSE,
                    stopActionLabel = "Stop",
                    stopActionIntent = ACTION_STOP,
                    isOngoing = true
                )
                WakeServiceState.STARTING -> WakeNotificationSpec(
                    title = "Hey Avi ready",
                    text = "Starting on-device standby…",
                    primaryActionLabel = "Pause",
                    primaryActionIntent = ACTION_PAUSE,
                    stopActionLabel = "Stop",
                    stopActionIntent = ACTION_STOP,
                    isOngoing = true
                )
                WakeServiceState.ERROR -> WakeNotificationSpec(
                    title = "Hey Avi paused",
                    text = "Microphone permission or audio unavailable",
                    primaryActionLabel = "Resume",
                    primaryActionIntent = ACTION_RESUME,
                    stopActionLabel = "Stop",
                    stopActionIntent = ACTION_STOP,
                    isOngoing = false
                )
                WakeServiceState.STOPPED -> WakeNotificationSpec(
                    title = "Hey Avi stopped",
                    text = "Standby is off",
                    primaryActionLabel = "Resume",
                    primaryActionIntent = ACTION_RESUME,
                    stopActionLabel = "Stop",
                    stopActionIntent = ACTION_STOP,
                    isOngoing = false
                )
            }
        }

        fun createStartIntent(context: Context): Intent =
            Intent(context, WakeWordForegroundService::class.java).setAction(ACTION_START)

        fun createStopIntent(context: Context): Intent =
            Intent(context, WakeWordForegroundService::class.java).setAction(ACTION_STOP)

        fun createPauseIntent(context: Context): Intent =
            Intent(context, WakeWordForegroundService::class.java).setAction(ACTION_PAUSE)

        fun createTtsGuardIntent(context: Context, speaking: Boolean): Intent =
            Intent(context, WakeWordForegroundService::class.java)
                .setAction(ACTION_SET_TTS_SPEAKING)
                .putExtra(EXTRA_TTS_SPEAKING, speaking)
    }

    private val stateMachine = WakeServiceStateMachine()
    private val ringBuffer = PcmRingBuffer(BUFFER_CAPACITY_SAMPLES)
    private val captureRunning = AtomicBoolean(false)

    private var wakeEngine: WakeEngine = UnbundledWakeEngine()
    private var captureThread: Thread? = null
    private var audioRecord: AudioRecord? = null
    private var wakeLock: PowerManager.WakeLock? = null

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        ensureNotificationChannel()
        val ort = OrtWakeEngine(this)
        if (ort.isAvailable) {
            wakeEngine = ort
        }
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (resolveAction(intent?.action)) {
            WakeServiceAction.START, WakeServiceAction.UNKNOWN -> handleStart()
            WakeServiceAction.PAUSE -> handlePause()
            WakeServiceAction.RESUME -> handleResume()
            WakeServiceAction.STOP -> {
                handleStop()
                return START_NOT_STICKY
            }
            WakeServiceAction.SET_TTS_SPEAKING -> {
                ttsSpeakingGuard = intent?.getBooleanExtra(EXTRA_TTS_SPEAKING, false) ?: false
                if (stateMachine.state != WakeServiceState.STOPPED) {
                    updateNotification(stateMachine.state)
                }
            }
        }
        return START_STICKY
    }

    override fun onDestroy() {
        stopAudioCapture()
        ringBuffer.clear()
        wakeEngine.close()
        releaseWakeLock()
        updateState(stateMachine.onStopRequested())
        super.onDestroy()
    }

    private fun handleStart() {
        updateState(stateMachine.onStartRequested())
        val initialNotif = buildNotification(stateMachine.state)
        if (!promoteToForeground(initialNotif)) {
            updateState(stateMachine.onError())
            stopSelf()
            return
        }

        if (!hasMicrophonePermission()) {
            Log.w(LOG_TAG, "RECORD_AUDIO not granted; stopping WakeWordForegroundService")
            updateState(stateMachine.onError())
            updateNotification(stateMachine.state)
            stopSelf()
            return
        }

        if (!wakeEngine.isAvailable) {
            // Honest standby: no fake wake detections when ORT Mobile model isn't bundled.
            Log.i(LOG_TAG, "WakeEngine unavailable: $STATUS_ENGINE_NOT_BUNDLED")
            updateState(stateMachine.onEngineUnavailable())
            updateNotification(stateMachine.state)
            return
        }

        updateState(stateMachine.onEngineReady())
        updateNotification(stateMachine.state)
        startAudioCapture()
    }

    private fun handlePause() {
        stopAudioCapture()
        ringBuffer.clear()
        releaseWakeLock()
        updateState(stateMachine.onPauseRequested())
        updateNotification(stateMachine.state)
    }

    private fun handleResume() {
        val next = stateMachine.onResumeRequested(engineAvailable = wakeEngine.isAvailable)
        updateState(next)
        if (!promoteToForeground(buildNotification(next))) {
            updateState(stateMachine.onError())
            stopSelf()
            return
        }
        if (next == WakeServiceState.LISTENING && hasMicrophonePermission()) {
            startAudioCapture()
        } else {
            updateNotification(next)
        }
    }

    private fun handleStop() {
        stopAudioCapture()
        ringBuffer.clear()
        releaseWakeLock()
        updateState(stateMachine.onStopRequested())
        stopForeground(STOP_FOREGROUND_REMOVE)
        stopSelf()
    }

    private fun promoteToForeground(notification: Notification): Boolean {
        return try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                startForeground(
                    NOTIFICATION_ID,
                    notification,
                    ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE
                )
            } else {
                startForeground(NOTIFICATION_ID, notification)
            }
            true
        } catch (t: Throwable) {
            Log.w(LOG_TAG, "Unable to enter microphone foreground mode", t)
            false
        }
    }

    @SuppressLint("MissingPermission")
    private fun startAudioCapture() {
        if (captureRunning.get()) return
        if (!hasMicrophonePermission() || !wakeEngine.isAvailable) return

        val minBuf = AudioRecord.getMinBufferSize(
            SAMPLE_RATE_HZ,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT
        )
        if (minBuf <= 0) {
            Log.w(LOG_TAG, "Invalid AudioRecord minBufferSize=$minBuf")
            updateState(stateMachine.onError())
            updateNotification(stateMachine.state)
            return
        }

        val record = try {
            AudioRecord(
                MediaRecorder.AudioSource.VOICE_RECOGNITION,
                SAMPLE_RATE_HZ,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT,
                maxOf(minBuf, READ_CHUNK_SAMPLES * 4)
            )
        } catch (t: Throwable) {
            Log.w(LOG_TAG, "AudioRecord creation failed", t)
            updateState(stateMachine.onError())
            updateNotification(stateMachine.state)
            return
        }

        if (record.state != AudioRecord.STATE_INITIALIZED) {
            record.release()
            updateState(stateMachine.onError())
            updateNotification(stateMachine.state)
            return
        }

        audioRecord = record
        acquireWakeLock()
        captureRunning.set(true)

        captureThread = Thread({
            val chunk = ShortArray(READ_CHUNK_SAMPLES)
            try {
                record.startRecording()
                while (captureRunning.get()) {
                    val read = record.read(chunk, 0, chunk.size)
                    if (read > 0) {
                        // RAM-only ring buffer write; never written to disk or uploaded.
                        ringBuffer.write(chunk, 0, read)
                        if (ringBuffer.isFull && wakeEngine.isAvailable) {
                            val result = wakeEngine.scoreWindow(ringBuffer.snapshot(), ttsSpeakingGuard)
                            if (result.status == WakeEngineStatus.READY &&
                                shouldTriggerWake(result.probability, ttsSpeakingGuard, wakeEngine.isAvailable) &&
                                result.detected
                            ) {
                                Log.i(LOG_TAG, "Wake detected prob=${result.probability} thr=${result.threshold}")
                                ringBuffer.clear()
                                launchAssistActivity()
                            }
                        }
                    }
                }
            } catch (t: Throwable) {
                Log.w(LOG_TAG, "Audio capture loop error", t)
            } finally {
                try {
                    record.stop()
                } catch (_: Throwable) {
                }
                record.release()
                chunk.fill(0)
            }
        }, "BaatcheetWakeCapture").apply {
            isDaemon = true
            start()
        }
    }

    private fun stopAudioCapture() {
        captureRunning.set(false)
        try {
            audioRecord?.stop()
        } catch (_: Throwable) {
        }
        captureThread?.let { t ->
            try {
                t.join(400L)
            } catch (_: InterruptedException) {
                Thread.currentThread().interrupt()
            }
        }
        captureThread = null
        audioRecord = null
    }

    private fun launchAssistActivity() {
        val handledOverApp = try {
            onWakeOverAppHandler?.invoke() == true || OverAppVoiceOverlay.triggerFromWake(this)
        } catch (t: Throwable) {
            Log.w(LOG_TAG, "Over-app wake handler error", t)
            false
        }
        if (handledOverApp) {
            Log.i(LOG_TAG, "Wake handled via floating over-app overlay (target app stays active)")
            return
        }
        val intent = Intent(this, MainActivity::class.java).apply {
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_SINGLE_TOP)
            putExtra(MainActivity.EXTRA_FROM_ASSIST_GESTURE, true)
        }
        try {
            startActivity(intent)
        } catch (t: Throwable) {
            Log.w(LOG_TAG, "Failed to launch MainActivity from wake trigger", t)
        }
    }

    private fun acquireWakeLock() {
        if (wakeLock?.isHeld == true) return
        val pm = getSystemService(Context.POWER_SERVICE) as? PowerManager ?: return
        wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, WAKELOCK_TAG).apply {
            setReferenceCounted(false)
            acquire(WAKELOCK_TIMEOUT_MS)
        }
    }

    private fun releaseWakeLock() {
        try {
            if (wakeLock?.isHeld == true) {
                wakeLock?.release()
            }
        } catch (_: Throwable) {
        }
        wakeLock = null
    }

    private fun hasMicrophonePermission(): Boolean = ContextCompat.checkSelfPermission(
        this,
        Manifest.permission.RECORD_AUDIO
    ) == PackageManager.PERMISSION_GRANTED

    private fun ensureNotificationChannel() {
        val nm = getSystemService(Context.NOTIFICATION_SERVICE) as? NotificationManager ?: return
        val channel = NotificationChannel(
            CHANNEL_ID,
            getString(R.string.wake_notif_channel_name),
            NotificationManager.IMPORTANCE_LOW
        ).apply {
            description = getString(R.string.wake_notif_channel_desc)
            setShowBadge(false)
            enableVibration(false)
            setSound(null, null)
        }
        nm.createNotificationChannel(channel)
    }

    private fun buildNotification(state: WakeServiceState): Notification {
        val spec = buildNotificationSpec(state, ttsSpeakingGuard)
        val openAppIntent = PendingIntent.getActivity(
            this,
            10,
            Intent(this, MainActivity::class.java).apply {
                addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_SINGLE_TOP)
            },
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )
        val primaryIntent = PendingIntent.getService(
            this,
            11,
            Intent(this, WakeWordForegroundService::class.java).setAction(spec.primaryActionIntent),
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )
        val stopIntent = PendingIntent.getService(
            this,
            12,
            Intent(this, WakeWordForegroundService::class.java).setAction(spec.stopActionIntent),
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )

        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(R.drawable.ic_mic)
            .setContentTitle(spec.title)
            .setContentText(spec.text)
            .setContentIntent(openAppIntent)
            .setOngoing(spec.isOngoing)
            .setSilent(true)
            .setPriority(NotificationCompat.PRIORITY_LOW)
            .setCategory(NotificationCompat.CATEGORY_SERVICE)
            .addAction(0, spec.primaryActionLabel, primaryIntent)
            .addAction(0, spec.stopActionLabel, stopIntent)
            .build()
    }

    private fun updateNotification(state: WakeServiceState) {
        val nm = getSystemService(Context.NOTIFICATION_SERVICE) as? NotificationManager ?: return
        nm.notify(NOTIFICATION_ID, buildNotification(state))
    }

    private fun updateState(next: WakeServiceState) {
        currentState = next
    }
}
