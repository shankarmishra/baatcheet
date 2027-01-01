package com.baatcheet.assistant.speech

import android.content.Context
import android.content.Intent
import android.media.AudioAttributes
import android.media.MediaPlayer
import android.os.Bundle
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import android.util.Log
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.flow
import org.json.JSONObject
import java.io.File
import java.io.OutputStreamWriter
import java.net.HttpURLConnection
import java.net.URL
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicInteger

data class ModelSpec(
    val id: String,
    val version: String,
    val modelDir: String,
    val numThreads: Int = 2,
    val provider: String = "cpu"
)

data class Transcript(
    val text: String,
    val confidence: Float,
    val audioMs: Long
)

sealed interface SttEvent {
    data class Partial(val text: String) : SttEvent
    data class Final(val transcript: Transcript) : SttEvent
    data class Failed(val errorCode: String, val detail: String) : SttEvent
}

/**
 * Pluggable STT interface (Vol 2 §2).
 * V0.1 uses Android SpeechRecognizer or LocalStub; later drops in sherpa-onnx / Baatcheet-STT.
 */
interface SttEngine : AutoCloseable {
    suspend fun load(spec: ModelSpec): Result<Unit>
    fun transcribe(audio: Flow<ShortArray>): Flow<SttEvent>
}

/**
 * Pluggable TTS interface (Vol 2 §2).
 * V0.1 uses Android TextToSpeech; later drops in Baatcheet-TTS.
 */
interface TtsEngine : AutoCloseable {
    fun speak(text: String)
    fun stop()
}

/**
 * Pluggable Wake Word interface (Vol 1 §11 / M7: "Hey Mitter").
 * Phase 1 uses fuzzy transcript gating; Phase 2 drops in private <5 MB openWakeWord ONNX.
 */
interface WakeWordEngine : AutoCloseable {
    val phrase: String
    fun setThreshold(threshold: Float)
    fun reset()
}

class AndroidTextToSpeechEngine(
    context: Context,
    private val neuralTtsUrlProvider: (() -> String?)? = null,
    private val neuralVoiceProvider: (() -> String)? = null,
    private val onSpeakingChanged: ((Boolean) -> Unit)? = null,
    private val onTtsMeta: ((voice: String, lang: String, normalizedText: String) -> Unit)? = null
) : TtsEngine {
    companion object {
        private val DEVA_RANGE = '\u0900'..'\u097F'
        private val ABBREV_DOT_RE = Regex("""\b(Dr|Mr|Mrs|Ms|Rs|St|Prof)\.""", RegexOption.IGNORE_CASE)
        private val DECIMAL_DOT_RE = Regex("""(\d)\.(\d)""")
        private val SENTENCE_SPLIT_RE = Regex("""(?<=[।.?!\n])\s+""")

        /**
         * Splits multi-sentence text into natural streaming chunks for low-latency TTFA
         * while preserving abbreviations (Dr., Rs.) and decimal numbers (10.30).
         */
        fun splitSpeechChunks(text: String, maxChunkChars: Int = 180): List<String> {
            val clean = text.trim()
            if (clean.isEmpty()) return emptyList()
            if (clean.length <= 100) return listOf(clean)

            val dotToken = "\uE000"
            val masked = DECIMAL_DOT_RE.replace(
                ABBREV_DOT_RE.replace(clean) { it.value.dropLast(1) + dotToken }
            ) { "${it.groupValues[1]}$dotToken${it.groupValues[2]}" }

            val rawParts = masked.split(SENTENCE_SPLIT_RE)
                .map { it.replace(dotToken, ".").trim() }
                .filter { it.isNotEmpty() }

            if (rawParts.size <= 1) return listOf(clean)
            val merged = mutableListOf<String>()
            var buf = StringBuilder()
            for (part in rawParts) {
                if (buf.isEmpty()) {
                    buf.append(part)
                } else if (buf.length < 28 && buf.length + part.length + 1 <= maxChunkChars) {
                    buf.append(' ').append(part)
                } else {
                    merged.add(buf.toString())
                    buf = StringBuilder(part)
                }
            }
            if (buf.isNotEmpty()) merged.add(buf.toString())
            return merged
        }
    }

    private val appContext = context.applicationContext
    private val neuralExecutor = Executors.newSingleThreadExecutor()
    private val prefetchExecutor = Executors.newSingleThreadExecutor()
    private val speakSeq = AtomicInteger(0)

    @Volatile
    private var mediaPlayer: MediaPlayer? = null

    @Volatile
    private var ready = false

    @Volatile
    private var speaking = false

    private val hiInLocale = Locale("hi", "IN")
    private val enInLocale = Locale("en", "IN")
    private var currentLangTag: String? = null

    private val tts: TextToSpeech? = try {
        TextToSpeech(appContext) { status ->
            ready = (status == TextToSpeech.SUCCESS)
            if (ready) {
                configureEngine()
            }
        }
    } catch (_: Throwable) {
        null
    }

    private fun configureEngine() {
        val engine = tts ?: return
        try {
            applyBestLocale(engine, enInLocale)
            engine.setSpeechRate(0.96f)
            engine.setPitch(1.0f)
            engine.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
                override fun onStart(utteranceId: String?) {
                    speaking = true
                    onSpeakingChanged?.invoke(true)
                }

                override fun onDone(utteranceId: String?) {
                    speaking = false
                    onSpeakingChanged?.invoke(false)
                }

                @Deprecated("Deprecated in Java")
                override fun onError(utteranceId: String?) {
                    speaking = false
                    onSpeakingChanged?.invoke(false)
                }

                override fun onError(utteranceId: String?, errorCode: Int) {
                    speaking = false
                    onSpeakingChanged?.invoke(false)
                }

                override fun onStop(utteranceId: String?, interrupted: Boolean) {
                    speaking = false
                    onSpeakingChanged?.invoke(false)
                }
            })
        } catch (_: Throwable) {
            ready = false
        }
    }

    /**
     * Auto-switches between Hindi (hi-IN) for Devanagari utterances and Indian English (en-IN)
     * for Latin utterances, preferring the highest-quality local offline voice installed.
     */
    private fun applyBestLocale(engine: TextToSpeech, preferred: Locale) {
        val tag = preferred.toLanguageTag()
        if (currentLangTag == tag) return
        val res = engine.setLanguage(preferred)
        if (res == TextToSpeech.LANG_MISSING_DATA || res == TextToSpeech.LANG_NOT_SUPPORTED) {
            val fallback = if (preferred == hiInLocale) enInLocale else Locale.US
            engine.setLanguage(fallback)
            currentLangTag = fallback.toLanguageTag()
        } else {
            currentLangTag = tag
        }
        try {
            val bestVoice = engine.voices
                ?.filter { v ->
                    v.locale.language == preferred.language &&
                        !v.isNetworkConnectionRequired &&
                        (preferred.country.isEmpty() || v.locale.country == preferred.country)
                }
                ?.maxByOrNull { it.quality }
            if (bestVoice != null) {
                engine.voice = bestVoice
            }
        } catch (_: Throwable) {
            // OEM TTS may restrict voice enumeration safely.
        }
    }

    fun isSpeaking(): Boolean = speaking

    override fun speak(text: String) {
        if (text.isBlank()) return
        val mySeq = speakSeq.incrementAndGet()
        stopMediaPlayerOnly()
        try {
            tts?.stop()
        } catch (_: Throwable) {
            // Ignore OEM stop race.
        }

        val baseUrl = neuralTtsUrlProvider?.invoke()?.trim()?.trimEnd('/')
        if (!baseUrl.isNullOrEmpty()) {
            speaking = true
            onSpeakingChanged?.invoke(true)
            val voice = neuralVoiceProvider?.invoke()?.takeIf { it.isNotBlank() } ?: "indic_hi_male"
            val chunks = splitSpeechChunks(text)
            neuralExecutor.execute {
                val tStart = System.currentTimeMillis()
                // Sarvam-style pipelined sentence-chunked streaming: play chunk 1 immediately
                // while prefetching chunk i+1 in parallel on prefetchExecutor.
                var nextFuture = prefetchExecutor.submit<ByteArray?> {
                    if (mySeq != speakSeq.get()) null else fetchNeuralWav(baseUrl, chunks[0], voice, reportMeta = true)
                }
                var playedAny = false
                for (i in chunks.indices) {
                    val wavBytes = runCatching { nextFuture.get() }.getOrNull()
                    if (mySeq != speakSeq.get()) return@execute
                    if (i + 1 < chunks.size) {
                        val nextText = chunks[i + 1]
                        nextFuture = prefetchExecutor.submit<ByteArray?> {
                            if (mySeq != speakSeq.get()) null else fetchNeuralWav(baseUrl, nextText, voice, reportMeta = false)
                        }
                    }
                    if (wavBytes == null) {
                        if (!playedAny) {
                            Log.w("BaatcheetTTS", "neural_fallback_to_system_tts")
                            speakWithSystemTts(text, mySeq)
                        }
                        break
                    }
                    val isFirst = !playedAny
                    val isLast = (i == chunks.lastIndex)
                    val ok = playWavBytesBlocking(wavBytes, mySeq, chunkIdx = i, releaseSpeakingOnDone = isLast)
                    if (!ok) {
                        if (!playedAny && mySeq == speakSeq.get()) {
                            Log.w("BaatcheetTTS", "neural_play_fallback_to_system_tts")
                            speakWithSystemTts(text, mySeq)
                        }
                        break
                    }
                    if (isFirst) {
                        Log.i("BaatcheetTTS", "stream_ttfa_ms=${System.currentTimeMillis() - tStart} chunks=${chunks.size} voice=$voice first_bytes=${wavBytes.size}")
                    }
                    playedAny = true
                }
                if (playedAny && mySeq == speakSeq.get()) {
                    speaking = false
                    onSpeakingChanged?.invoke(false)
                }
            }
            return
        }
        speakWithSystemTts(text, mySeq)
    }

    private fun fetchNeuralWav(baseUrl: String, text: String, voice: String, reportMeta: Boolean = true): ByteArray? {
        val candidates = com.baatcheet.assistant.lab.VoiceLabClient.resolveCandidates(baseUrl)
        for (cand in candidates) {
            try {
                val conn = (URL("$cand/api/tts/speak").openConnection() as HttpURLConnection).apply {
                    requestMethod = "POST"
                    doOutput = true
                    connectTimeout = 2000
                    readTimeout = 20000
                    setRequestProperty("Content-Type", "application/json; charset=utf-8")
                }
                try {
                    val payload = JSONObject()
                        .put("text", text)
                        .put("voice", voice)
                        .put("speed", 0.96)
                        .toString()
                    OutputStreamWriter(conn.outputStream, Charsets.UTF_8).use {
                        it.write(payload)
                        it.flush()
                    }
                    val code = conn.responseCode
                    if (code !in 200..299) {
                        Log.w("BaatcheetTTS", "neural_http_err code=$code url=$cand")
                        continue
                    }
                    val eng = conn.getHeaderField("X-Baatcheet-TTS-Engine") ?: "unknown"
                    val vName = conn.getHeaderField("X-Baatcheet-TTS-Voice") ?: voice
                    val lng = conn.getHeaderField("X-Baatcheet-TTS-Lang") ?: "auto"
                    val fb = conn.getHeaderField("X-Baatcheet-TTS-Fallback") ?: "false"
                    val rawNorm = conn.getHeaderField("X-Baatcheet-Normalized-Text").orEmpty()
                    val normDecoded = if (rawNorm.isNotEmpty()) {
                        runCatching { java.net.URLDecoder.decode(rawNorm, "UTF-8") }.getOrDefault(text)
                    } else text
                    val bytes = conn.inputStream.use { it.readBytes() }
                    Log.i("BaatcheetTTS", "neural_hdr url=$cand engine=$eng voice=$vName lang=$lng fallback=$fb bytes=${bytes.size}")
                    if (bytes.size > 44 && bytes[0] == 'R'.code.toByte() && bytes[1] == 'I'.code.toByte()) {
                        com.baatcheet.assistant.lab.VoiceLabClient.activeBaseUrl = cand
                        if (reportMeta) onTtsMeta?.invoke(vName, lng, normDecoded)
                        return bytes
                    }
                } finally {
                    conn.disconnect()
                }
            } catch (t: Throwable) {
                Log.w("BaatcheetTTS", "neural_fetch_err=${t.javaClass.simpleName}:${t.message} url=$cand")
            }
        }
        return null
    }

    private fun playWavBytesBlocking(bytes: ByteArray, mySeq: Int, chunkIdx: Int, releaseSpeakingOnDone: Boolean): Boolean {
        return try {
            val tmp = File(appContext.cacheDir, "baatcheet_tts_chunk_${chunkIdx % 2}.wav")
            tmp.writeBytes(bytes)
            if (mySeq != speakSeq.get()) return false
            val doneLatch = java.util.concurrent.CountDownLatch(1)
            val mp = MediaPlayer()
            mp.setAudioAttributes(
                AudioAttributes.Builder()
                    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                    .setUsage(AudioAttributes.USAGE_ASSISTANT)
                    .build()
            )
            mp.setDataSource(tmp.absolutePath)
            mp.setOnCompletionListener {
                doneLatch.countDown()
            }
            mp.setOnErrorListener { _, _, _ ->
                doneLatch.countDown()
                true
            }
            mp.prepare()
            if (mySeq != speakSeq.get()) {
                runCatching { mp.release() }
                return false
            }
            mediaPlayer = mp
            mp.start()
            val maxWaitMs = (mp.duration.coerceIn(500, 60_000) + 1500).toLong()
            doneLatch.await(maxWaitMs, java.util.concurrent.TimeUnit.MILLISECONDS)
            if (mediaPlayer === mp) {
                stopMediaPlayerOnly()
            } else {
                runCatching { mp.release() }
            }
            if (releaseSpeakingOnDone && mySeq == speakSeq.get()) {
                speaking = false
                onSpeakingChanged?.invoke(false)
            }
            true
        } catch (_: Throwable) {
            stopMediaPlayerOnly()
            false
        }
    }

    private fun stopMediaPlayerOnly() {
        val old = mediaPlayer
        mediaPlayer = null
        if (old != null) {
            runCatching { if (old.isPlaying) old.stop() }
            runCatching { old.reset() }
            runCatching { old.release() }
        }
    }

    private fun speakWithSystemTts(text: String, mySeq: Int) {
        if (!ready || mySeq != speakSeq.get()) {
            if (mySeq == speakSeq.get()) {
                speaking = false
                onSpeakingChanged?.invoke(false)
            }
            return
        }
        val engine = tts ?: return
        try {
            val hasDevanagari = text.any { it in DEVA_RANGE }
            val targetLocale = if (hasDevanagari) hiInLocale else enInLocale
            applyBestLocale(engine, targetLocale)
            Log.i("BaatcheetTTS", "speak lang=${currentLangTag ?: targetLocale.toLanguageTag()} deva=$hasDevanagari voice=${engine.voice?.name}")
            speaking = true
            onSpeakingChanged?.invoke(true)
            val id = "baatcheet_${System.currentTimeMillis()}"
            val result = engine.speak(text, TextToSpeech.QUEUE_FLUSH, null, id)
            if (result == TextToSpeech.ERROR && mySeq == speakSeq.get()) {
                speaking = false
                onSpeakingChanged?.invoke(false)
            }
        } catch (_: Throwable) {
            if (mySeq == speakSeq.get()) {
                speaking = false
                onSpeakingChanged?.invoke(false)
            }
        }
    }

    override fun stop() {
        speakSeq.incrementAndGet()
        stopMediaPlayerOnly()
        try {
            tts?.stop()
        } catch (_: Throwable) {
            // Ignore OEM TTS shutdown races.
        } finally {
            if (speaking) {
                speaking = false
                onSpeakingChanged?.invoke(false)
            }
        }
    }

    override fun close() {
        speakSeq.incrementAndGet()
        stopMediaPlayerOnly()
        neuralExecutor.shutdownNow()
        prefetchExecutor.shutdownNow()
        try {
            tts?.stop()
            tts?.shutdown()
        } catch (_: Throwable) {
            // Ignore OEM TTS shutdown races.
        } finally {
            ready = false
            speaking = false
        }
    }
}

class AndroidSpeechRecognizerWrapper(
    private val context: Context,
    private val onResultText: (String, Float) -> Unit,
    private val onError: (String, String) -> Unit,
    private val onPartialText: (String) -> Unit = {},
    private val onRmsLevel: (Float) -> Unit = {},
    private val onReady: () -> Unit = {},
    private val onRecoverableSilence: () -> Unit = {},
    private val localeProvider: () -> String = { "en-IN" }
) : AutoCloseable {
    private var recognizer: SpeechRecognizer? = null
    private var listening = false
    private var listeningStartedAtMs = 0L
    // Default false so devices missing the offline hi-IN pack (e.g. Infinix X693) work immediately.
    private var preferOffline = false

    fun isListening(): Boolean = listening

    fun startListening(forceReset: Boolean = false) {
        try {
            if (!SpeechRecognizer.isRecognitionAvailable(context)) {
                listening = false
                onError("STT-01", "Voice recognition isn't available on this device.")
                return
            }
        } catch (_: Throwable) {
            listening = false
            onError("STT-01", "Voice recognition isn't available on this device.")
            return
        }

        val now = System.currentTimeMillis()
        if (forceReset || (listening && now - listeningStartedAtMs > 12_000L)) {
            Log.w("BaatcheetSTT", "force_reset_recognizer stuck=${listening}")
            listening = false
            recreateRecognizer()
        }
        if (listening) return

        val sr = ensureRecognizer() ?: run {
            listening = false
            onError("STT-01", "Couldn't start voice recognition.")
            return
        }

        sr.setRecognitionListener(object : RecognitionListener {
            override fun onReadyForSpeech(params: Bundle?) {
                listening = true
                onReady()
            }

            override fun onBeginningOfSpeech() = Unit

            override fun onRmsChanged(rmsdB: Float) {
                // Typical SpeechRecognizer rmsdB ranges roughly from -2 to 10+.
                val normalized = ((rmsdB + 2f) / 11f).coerceIn(0f, 1f)
                onRmsLevel(normalized)
            }

            override fun onBufferReceived(buffer: ByteArray?) = Unit
            override fun onEndOfSpeech() {
                onRmsLevel(0f)
            }

            override fun onError(error: Int) {
                listening = false
                onRmsLevel(0f)
                Log.w("BaatcheetSTT", "onError code=$error preferOffline=$preferOffline")

                when (error) {
                    SpeechRecognizer.ERROR_NO_MATCH,
                    SpeechRecognizer.ERROR_SPEECH_TIMEOUT -> {
                        onRecoverableSilence()
                    }
                    SpeechRecognizer.ERROR_RECOGNIZER_BUSY,
                    SpeechRecognizer.ERROR_CLIENT -> {
                        recreateRecognizer()
                        onError("STT-02", "Voice engine busy. Retrying…")
                    }
                    SpeechRecognizer.ERROR_NETWORK,
                    SpeechRecognizer.ERROR_NETWORK_TIMEOUT,
                    SpeechRecognizer.ERROR_SERVER -> {
                        if (preferOffline) {
                            preferOffline = false
                            onRecoverableSilence()
                        } else {
                            onError("STT-02", "Couldn't reach voice recognition.")
                        }
                    }
                    SpeechRecognizer.ERROR_AUDIO -> {
                        onError("AUD-01", "Couldn't access the microphone.")
                    }
                    SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS -> {
                        onError("AUD-02", "Microphone access needed.")
                    }
                    else -> {
                        // Android 12+ language pack codes (12/13) or OEM quirks: retry online if offline failed.
                        if (preferOffline && (error == 12 || error == 13)) {
                            preferOffline = false
                            onRecoverableSilence()
                        } else {
                            recreateRecognizer()
                            onError("STT-02", "Voice recognition paused.")
                        }
                    }
                }
            }

            override fun onResults(results: Bundle?) {
                listening = false
                onRmsLevel(0f)
                val texts = try {
                    results?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)
                } catch (_: Throwable) {
                    null
                }
                val scores = try {
                    results?.getFloatArray(SpeechRecognizer.CONFIDENCE_SCORES)
                } catch (_: Throwable) {
                    null
                }
                val best = texts?.firstOrNull()?.trim().orEmpty()
                val conf = scores?.firstOrNull()?.takeIf { it > 0f } ?: 0.90f
                Log.i("BaatcheetSTT", "onResults text='$best' conf=$conf")
                if (best.isBlank()) {
                    onRecoverableSilence()
                } else {
                    onResultText(best, conf)
                }
            }

            override fun onPartialResults(partialResults: Bundle?) {
                val partials = try {
                    partialResults?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)
                } catch (_: Throwable) {
                    null
                }
                val partial = partials?.firstOrNull()?.trim().orEmpty()
                if (partial.isNotEmpty()) {
                    onPartialText(partial)
                }
            }

            override fun onEvent(eventType: Int, params: Bundle?) = Unit
        })

        val sttLocale = localeProvider().ifBlank { "en-IN" }
        val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
            putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
            // Use en-IN in Auto mode so English speech stays English (never transliterated to
            // Devanagari!) while Hinglish/Romanized Hindi routes cleanly to Hindi reply + indic_hi_male.
            // Explicit HI-M/HI-F voice selection passes hi-IN.
            // Omit EXTRA_SPEECH_INPUT_* Long extras (Infinix X693 Android 11 logs ClassCastException).
            putExtra(RecognizerIntent.EXTRA_LANGUAGE, sttLocale)
            putExtra(RecognizerIntent.EXTRA_LANGUAGE_PREFERENCE, sttLocale)
            putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true)
            putExtra(RecognizerIntent.EXTRA_MAX_RESULTS, 1)
            putExtra(RecognizerIntent.EXTRA_PREFER_OFFLINE, preferOffline)
            putExtra(RecognizerIntent.EXTRA_CALLING_PACKAGE, context.packageName)
        }

        try {
            listening = true
            listeningStartedAtMs = System.currentTimeMillis()
            sr.startListening(intent)
        } catch (_: Throwable) {
            listening = false
            recreateRecognizer()
            onError("STT-01", "Couldn't start voice recognition.")
        }
    }

    fun stopListening() {
        listening = false
        onRmsLevel(0f)
        try {
            recognizer?.stopListening()
        } catch (_: Throwable) {
            // Ignore OEM stop quirks.
        }
    }

    fun cancel() {
        listening = false
        onRmsLevel(0f)
        try {
            recognizer?.cancel()
        } catch (_: Throwable) {
            // Ignore OEM cancel quirks.
        }
    }

    private fun ensureRecognizer(): SpeechRecognizer? {
        recognizer?.let { return it }
        return try {
            SpeechRecognizer.createSpeechRecognizer(context.applicationContext).also { recognizer = it }
        } catch (_: Throwable) {
            null
        }
    }

    private fun recreateRecognizer() {
        try {
            recognizer?.destroy()
        } catch (_: Throwable) {
            // Ignore OEM destroy quirks.
        } finally {
            recognizer = null
        }
    }

    override fun close() {
        listening = false
        onRmsLevel(0f)
        recreateRecognizer()
    }
}

/**
 * Deterministic stub engine for offline unit tests and future sherpa-onnx drop-in wiring.
 */
class LocalStubSttEngine(
    private val scriptedTranscript: String = "torch on karo",
    private val confidence: Float = 0.95f
) : SttEngine {
    val isLoaded = MutableStateFlow(false)

    override suspend fun load(spec: ModelSpec): Result<Unit> {
        isLoaded.value = true
        return Result.success(Unit)
    }

    override fun transcribe(audio: Flow<ShortArray>): Flow<SttEvent> = flow {
        emit(SttEvent.Partial(scriptedTranscript.substringBefore(" ")))
        emit(SttEvent.Final(Transcript(scriptedTranscript, confidence, 320L)))
    }

    override fun close() {
        isLoaded.value = false
    }
}
