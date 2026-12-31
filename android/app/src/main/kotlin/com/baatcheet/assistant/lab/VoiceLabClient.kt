package com.baatcheet.assistant.lab

import android.util.Log
import org.json.JSONObject
import java.io.BufferedReader
import java.io.InputStreamReader
import java.io.OutputStreamWriter
import java.net.HttpURLConnection
import java.net.URL

data class ModelCardSnapshot(
    val id: String,
    val name: String,
    val base: String,
    val status: String,
    val baselineAccPct: Double?,
    val postFtAccPct: Double?
)

data class ModelsSnapshot(
    val connected: Boolean,
    val wakeWord: String = "Hey Mitter",
    val ttsRatingsCount: Int = 0,
    val ttsDpoTarget: Int = 200,
    val benchmarkClips: Int = 0,
    val cards: List<ModelCardSnapshot> = emptyList(),
    val error: String? = null
)

data class TtsNormalizeResult(
    val ok: Boolean,
    val originalText: String,
    val normalizedText: String,
    val languageLabel: String,
    val error: String? = null
)

data class TtsRateResult(
    val ok: Boolean,
    val totalRatings: Int = 0,
    val error: String? = null
)

data class ChatLabResult(
    val ok: Boolean,
    val detectedLangLabel: String,
    val backendConnected: Boolean,
    val reply: String?,
    val replyTts: String?,
    val detail: String?
)

data class WakeScoreResult(
    val ok: Boolean,
    val phrase: String = "Hey Mitter",
    val detected: Boolean = false,
    val probability: Double = 0.0,
    val threshold: Double = VoiceLabClient.WAKE_DEFAULT_THRESHOLD,
    val ttsSpeaking: Boolean = false,
    val inferMs: Double = 0.0,
    val model: String = VoiceLabClient.WAKE_MODEL_ID,
    val error: String? = null
)

/**
 * Lightweight stdlib client connecting the Android Voice Lab & Chat tabs
 * directly to the user's private local Baatcheet Voice Lab server on LAN.
 */
class VoiceLabClient {
    companion object {
        const val DEFAULT_BASE_URL = "http://192.168.1.22:8787"
        const val WAKE_SCORE_PATH = "/api/wake/score"
        const val WAKE_MODEL_ID = "baatcheet_wake_hey_mitter_v2"
        const val WAKE_DEFAULT_THRESHOLD = 0.50
        const val WAKE_TTS_SPEAKING_THRESHOLD = 0.78
        private const val LOG_TAG = "BaatcheetWake"
        private const val TIMEOUT_MS = 2800
        private const val WAKE_READ_TIMEOUT_MS = 5000

        private fun jsonStringField(raw: String, key: String): String? {
            val regex = Regex(""""${Regex.escape(key)}"\s*:\s*"((?:\\.|[^"\\])*)"""")
            val match = regex.find(raw) ?: return null
            return match.groupValues[1]
                .replace("\\\"", "\"")
                .replace("\\\\", "\\")
                .replace("\\/", "/")
                .replace("\\n", "\n")
                .replace("\\t", "\t")
        }

        private fun jsonBooleanField(raw: String, key: String): Boolean? {
            val regex = Regex(""""${Regex.escape(key)}"\s*:\s*(true|false)\b""")
            return regex.find(raw)?.groupValues?.get(1)?.toBooleanStrictOrNull()
        }

        private fun jsonDoubleField(raw: String, key: String): Double? {
            val regex = Regex(""""${Regex.escape(key)}"\s*:\s*(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)""")
            return regex.find(raw)?.groupValues?.get(1)?.toDoubleOrNull()
        }

        internal fun effectiveWakeThreshold(ttsSpeaking: Boolean): Double =
            if (ttsSpeaking) WAKE_TTS_SPEAKING_THRESHOLD else WAKE_DEFAULT_THRESHOLD

        internal fun buildWakeScoreUrl(baseUrl: String, ttsSpeaking: Boolean): String {
            val cleaned = baseUrl.trim().trimEnd('/')
            val flag = if (ttsSpeaking) "1" else "0"
            return "$cleaned$WAKE_SCORE_PATH?tts_speaking=$flag"
        }

        /**
         * Pure-Kotlin parser for `POST /api/wake/score` responses so both Android runtime
         * and local JVM unit tests (with `isReturnDefaultValues = true`) parse identically.
         */
        internal fun parseWakeScoreResponse(
            raw: String,
            ttsSpeakingFallback: Boolean = false
        ): WakeScoreResult {
            val trimmed = raw.trim()
            if (!trimmed.startsWith("{") || !trimmed.endsWith("}")) {
                return WakeScoreResult(
                    ok = false,
                    threshold = effectiveWakeThreshold(ttsSpeakingFallback),
                    ttsSpeaking = ttsSpeakingFallback,
                    error = "Invalid wake score JSON"
                )
            }
            val serverErr = jsonStringField(trimmed, "error")
            if (serverErr != null && jsonDoubleField(trimmed, "probability") == null) {
                return WakeScoreResult(
                    ok = false,
                    threshold = effectiveWakeThreshold(ttsSpeakingFallback),
                    ttsSpeaking = ttsSpeakingFallback,
                    error = serverErr
                )
            }
            val probability = jsonDoubleField(trimmed, "probability")
                ?: return WakeScoreResult(
                    ok = false,
                    threshold = effectiveWakeThreshold(ttsSpeakingFallback),
                    ttsSpeaking = ttsSpeakingFallback,
                    error = "Missing probability in wake score response"
                )
            val ttsSpeaking = jsonBooleanField(trimmed, "tts_speaking") ?: ttsSpeakingFallback
            val threshold = jsonDoubleField(trimmed, "threshold") ?: effectiveWakeThreshold(ttsSpeaking)
            val detected = jsonBooleanField(trimmed, "detected") ?: (probability >= threshold)
            val phrase = jsonStringField(trimmed, "phrase") ?: "Hey Mitter"
            val inferMs = jsonDoubleField(trimmed, "infer_ms") ?: 0.0
            val model = jsonStringField(trimmed, "model") ?: WAKE_MODEL_ID
            return WakeScoreResult(
                ok = true,
                phrase = phrase,
                detected = detected,
                probability = probability,
                threshold = threshold,
                ttsSpeaking = ttsSpeaking,
                inferMs = inferMs,
                model = model
            )
        }
    }

    fun fetchModels(baseUrl: String): ModelsSnapshot {
        return try {
            val raw = get("${cleanUrl(baseUrl)}/api/models")
            val json = JSONObject(raw)
            val arr = json.optJSONArray("cards")
            val list = mutableListOf<ModelCardSnapshot>()
            if (arr != null) {
                for (i in 0 until arr.length()) {
                    val o = arr.getJSONObject(i)
                    val baseAcc = if (o.isNull("baseline_acc_pct")) null else o.optDouble("baseline_acc_pct")
                    val ftAcc = if (o.isNull("post_ft_acc_pct")) null else o.optDouble("post_ft_acc_pct")
                    list.add(
                        ModelCardSnapshot(
                            id = o.optString("id"),
                            name = o.optString("name"),
                            base = o.optString("base"),
                            status = o.optString("status"),
                            baselineAccPct = baseAcc,
                            postFtAccPct = ftAcc
                        )
                    )
                }
            }
            ModelsSnapshot(
                connected = true,
                wakeWord = json.optString("wake_word", "Hey Mitter"),
                ttsRatingsCount = json.optInt("tts_ratings_count", 0),
                ttsDpoTarget = json.optInt("tts_dpo_round_target", 200),
                benchmarkClips = json.optInt("benchmark_clips", 0),
                cards = list
            )
        } catch (t: Throwable) {
            ModelsSnapshot(
                connected = false,
                error = "Offline — start Voice Lab on PC"
            )
        }
    }

    fun normalizeForTts(baseUrl: String, text: String): TtsNormalizeResult {
        return try {
            val body = JSONObject().put("text", text).toString()
            val raw = post("${cleanUrl(baseUrl)}/api/tts/normalize", body)
            val json = JSONObject(raw)
            val lang = json.optJSONObject("detected_language")?.optString("label", "Auto") ?: "Auto"
            TtsNormalizeResult(
                ok = true,
                originalText = json.optString("original_text", text),
                normalizedText = json.optString("normalized_text", text),
                languageLabel = lang
            )
        } catch (t: Throwable) {
            TtsNormalizeResult(
                ok = false,
                originalText = text,
                normalizedText = text,
                languageLabel = "Offline",
                error = "Couldn't reach Voice Lab server"
            )
        }
    }

    fun rateTtsHumanFeeling(
        baseUrl: String,
        text: String,
        normalizedText: String,
        score: Int,
        note: String = ""
    ): TtsRateResult {
        return try {
            val body = JSONObject()
                .put("text", text)
                .put("normalized_text", normalizedText)
                .put("voice_label", "android_in_app_lab")
                .put("score", score)
                .put("note", note)
                .toString()
            val raw = post("${cleanUrl(baseUrl)}/api/tts/rate", body)
            val json = JSONObject(raw)
            TtsRateResult(
                ok = json.optBoolean("saved", false),
                totalRatings = json.optInt("total_ratings", 0)
            )
        } catch (t: Throwable) {
            TtsRateResult(ok = false, error = "Couldn't save rating — check Wi-Fi URL")
        }
    }

    fun chat(baseUrl: String, message: String): ChatLabResult {
        return try {
            val body = JSONObject().put("message", message).toString()
            val raw = post("${cleanUrl(baseUrl)}/api/chat", body)
            val json = JSONObject(raw)
            val langLabel = json.optJSONObject("detected_language")?.optString("label", "Auto") ?: "Auto"
            val connected = json.optBoolean("connected", false)
            val reply = if (json.isNull("reply")) null else json.optString("reply")
            val replyTts = if (json.isNull("reply_tts")) reply else json.optString("reply_tts")
            val detail = if (json.isNull("detail")) null else json.optString("detail")
            ChatLabResult(
                ok = true,
                detectedLangLabel = langLabel,
                backendConnected = connected,
                reply = reply,
                replyTts = replyTts,
                detail = detail
            )
        } catch (t: Throwable) {
            ChatLabResult(
                ok = false,
                detectedLangLabel = "Offline",
                backendConnected = false,
                reply = null,
                replyTts = null,
                detail = "Voice Lab offline — actions still work locally on phone"
            )
        }
    }

    /**
     * Scores a WAV audio buffer against the private local `hey_mitter_v2.onnx` wake detector
     * served at `POST /api/wake/score`. When [ttsSpeaking] is true, the server enforces the
     * stricter barge-in threshold (0.78 vs 0.50) to reject TTS self-echo.
     */
    fun scoreWakeAudio(
        wavBytes: ByteArray,
        ttsSpeaking: Boolean = false,
        baseUrl: String = DEFAULT_BASE_URL
    ): WakeScoreResult {
        val fallbackThr = effectiveWakeThreshold(ttsSpeaking)
        if (wavBytes.isEmpty()) {
            Log.w(LOG_TAG, "wake_score_empty_audio")
            return WakeScoreResult(
                ok = false,
                threshold = fallbackThr,
                ttsSpeaking = ttsSpeaking,
                error = "Empty audio buffer"
            )
        }
        val url = buildWakeScoreUrl(baseUrl, ttsSpeaking)
        return try {
            val raw = postBinary(
                urlStr = url,
                payload = wavBytes,
                contentType = "audio/wav",
                readTimeoutMs = WAKE_READ_TIMEOUT_MS
            )
            val parsed = parseWakeScoreResponse(raw, ttsSpeakingFallback = ttsSpeaking)
            if (parsed.ok) {
                Log.i(
                    LOG_TAG,
                    "wake_score_ok detected=${parsed.detected} prob=${parsed.probability} thr=${parsed.threshold} tts=${parsed.ttsSpeaking} inferMs=${parsed.inferMs} model=${parsed.model}"
                )
            } else {
                Log.w(LOG_TAG, "wake_score_parse_err=${parsed.error}")
            }
            parsed
        } catch (t: Throwable) {
            Log.w(LOG_TAG, "wake_score_err=${t.javaClass.simpleName}:${t.message} url=$url")
            WakeScoreResult(
                ok = false,
                threshold = fallbackThr,
                ttsSpeaking = ttsSpeaking,
                error = "Couldn't reach wake scorer — ${t.javaClass.simpleName}"
            )
        }
    }

    private fun cleanUrl(url: String): String = url.trim().trimEnd('/')

    private fun get(urlStr: String): String {
        val conn = (URL(urlStr).openConnection() as HttpURLConnection).apply {
            requestMethod = "GET"
            connectTimeout = TIMEOUT_MS
            readTimeout = TIMEOUT_MS
        }
        return try {
            val code = conn.responseCode
            val stream = if (code in 200..299) conn.inputStream else conn.errorStream
            val body = BufferedReader(InputStreamReader(stream, Charsets.UTF_8)).use { it.readText() }
            if (code !in 200..299) error("HTTP $code")
            body
        } finally {
            conn.disconnect()
        }
    }

    private fun post(urlStr: String, jsonBody: String): String {
        val conn = (URL(urlStr).openConnection() as HttpURLConnection).apply {
            requestMethod = "POST"
            doOutput = true
            connectTimeout = TIMEOUT_MS
            readTimeout = 25000
            setRequestProperty("Content-Type", "application/json; charset=utf-8")
        }
        return try {
            OutputStreamWriter(conn.outputStream, Charsets.UTF_8).use {
                it.write(jsonBody)
                it.flush()
            }
            val code = conn.responseCode
            val stream = if (code in 200..299) conn.inputStream else conn.errorStream
            val body = BufferedReader(InputStreamReader(stream, Charsets.UTF_8)).use { it.readText() }
            if (code !in 200..299) error("HTTP $code")
            body
        } finally {
            conn.disconnect()
        }
    }

    private fun postBinary(
        urlStr: String,
        payload: ByteArray,
        contentType: String,
        readTimeoutMs: Int
    ): String {
        val conn = (URL(urlStr).openConnection() as HttpURLConnection).apply {
            requestMethod = "POST"
            doOutput = true
            connectTimeout = TIMEOUT_MS
            readTimeout = readTimeoutMs
            setFixedLengthStreamingMode(payload.size)
            setRequestProperty("Content-Type", contentType)
        }
        return try {
            conn.outputStream.use { out ->
                out.write(payload)
                out.flush()
            }
            val code = conn.responseCode
            val stream = if (code in 200..299) conn.inputStream else conn.errorStream
            val body = stream?.let { BufferedReader(InputStreamReader(it, Charsets.UTF_8)).use { r -> r.readText() } }.orEmpty()
            if (code !in 200..299) {
                Log.w(LOG_TAG, "wake_http_err code=$code body=$body")
                error("HTTP $code")
            }
            body
        } finally {
            conn.disconnect()
        }
    }
}
