package com.baatcheet.assistant.lab

import android.util.Log
import org.json.JSONObject
import java.io.BufferedReader
import java.io.InputStreamReader
import java.io.OutputStreamWriter
import java.net.HttpURLConnection
import java.net.URL
import java.net.URLEncoder
import java.util.Base64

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
    val wakeWord: String = "Hey Avi",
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

data class BrainActionResult(
    val ok: Boolean,
    val action: String,
    val args: Map<String, String> = emptyMap(),
    val reply: String = "",
    val replyTts: String? = null,
    val detectedLangLabel: String = "Auto",
    val confidence: Float = 0.90f,
    val requiresConfirmation: Boolean = false,
    val safetyBlocked: Boolean = false,
    val backendConnected: Boolean = false,
    val error: String? = null
)

data class VisionReadResult(
    val ok: Boolean,
    val text: String = "",
    val answer: String = "",
    val answerTts: String? = null,
    val detectedLangLabel: String = "Auto",
    val engine: String = "",
    val error: String? = null
)

data class DocGraphReadResult(
    val ok: Boolean,
    val mode: String = "auto",
    val engineUsed: String = "",
    val ocrStatus: String = "",
    val docGraphAvailable: Boolean = false,
    val rawText: String = "",
    val orderedText: String = "",
    val reply: String = "",
    val trustBoundary: String = "UNTRUSTED_DATA",
    val accuracyStatus: String = "not_measured",
    val latencyS: Double = 0.0,
    val lineCount: Int = 0,
    val rowCount: Int = 0,
    val tableCount: Int = 0,
    val kvCount: Int = 0,
    val mathStatus: String = "not_applicable",
    val gstinStatus: String = "missing",
    val rupeeSuspects: Int = 0,
    val extractedKvSummary: String = "",
    val reviewNote: String = "",
    val error: String? = null
)

data class WakeScoreResult(
    val ok: Boolean,
    val phrase: String = "Hey Avi",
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
 * directly to the user's private local Baatcheet Voice Lab server on LAN or ADB tunnel.
 */
class VoiceLabClient {
    companion object {
        // Primary: loopback via `adb reverse tcp:8787 tcp:8787` (immune to Wi-Fi DHCP IP changes!).
        // Secondary: current LAN fallback. Last working URL is cached automatically in `activeBaseUrl`.
        const val DEFAULT_BASE_URL = "http://127.0.0.1:8787"
        val FALLBACK_BASE_URLS: List<String> = listOf(
            "http://127.0.0.1:8787",
            "http://192.168.1.2:8787"
        )

        @Volatile
        var activeBaseUrl: String? = null

        internal fun resolveCandidates(preferredUrl: String): List<String> {
            val out = LinkedHashSet<String>()
            activeBaseUrl?.trim()?.trimEnd('/')?.takeIf { it.isNotEmpty() }?.let { out.add(it) }
            preferredUrl.trim().trimEnd('/').takeIf { it.isNotEmpty() }?.let { out.add(it) }
            for (fb in FALLBACK_BASE_URLS) {
                out.add(fb)
            }
            return out.toList()
        }

        const val WAKE_SCORE_PATH = "/api/wake/score"
        const val WAKE_MODEL_ID = "baatcheet_wake_hey_avi_v1"
        const val WAKE_DEFAULT_THRESHOLD = 0.50
        const val WAKE_TTS_SPEAKING_THRESHOLD = 0.78
        private const val LOG_TAG = "BaatcheetWake"
        private const val TIMEOUT_MS = 2800
        private const val WAKE_READ_TIMEOUT_MS = 5000
        private const val VISION_READ_TIMEOUT_MS = 25000
        private const val BRAIN_ACT_PATH = "/api/brain/act"
        private const val VISION_READ_PATH = "/api/vision/read_image"
        private const val OCR_DOCGRAPH_PATH = "/api/ocr/read_docgraph"

        private fun unescapeJsonString(raw: String): String {
            val sb = StringBuilder(raw.length)
            var i = 0
            while (i < raw.length) {
                val c = raw[i]
                if (c == '\\' && i + 1 < raw.length) {
                    val next = raw[i + 1]
                    when (next) {
                        '"' -> { sb.append('"'); i += 2 }
                        '\\' -> { sb.append('\\'); i += 2 }
                        '/' -> { sb.append('/'); i += 2 }
                        'b' -> { sb.append('\b'); i += 2 }
                        'f' -> { sb.append('\u000C'); i += 2 }
                        'n' -> { sb.append('\n'); i += 2 }
                        'r' -> { sb.append('\r'); i += 2 }
                        't' -> { sb.append('\t'); i += 2 }
                        'u' -> {
                            if (i + 5 < raw.length) {
                                val hex = raw.substring(i + 2, i + 6)
                                val codePoint = hex.toIntOrNull(16)
                                if (codePoint != null) {
                                    sb.append(codePoint.toChar())
                                    i += 6
                                } else {
                                    sb.append(c)
                                    i++
                                }
                            } else {
                                sb.append(c)
                                i++
                            }
                        }
                        else -> { sb.append(next); i += 2 }
                    }
                } else {
                    sb.append(c)
                    i++
                }
            }
            return sb.toString()
        }

        private fun jsonStringField(raw: String, key: String): String? {
            val regex = Regex(""""${Regex.escape(key)}"\s*:\s*"((?:\\.|[^"\\])*)"""")
            val match = regex.find(raw) ?: return null
            return unescapeJsonString(match.groupValues[1])
        }

        private fun jsonBooleanField(raw: String, key: String): Boolean? {
            val regex = Regex(""""${Regex.escape(key)}"\s*:\s*(true|false)\b""")
            return regex.find(raw)?.groupValues?.get(1)?.toBooleanStrictOrNull()
        }

        private fun jsonDoubleField(raw: String, key: String): Double? {
            val regex = Regex(""""${Regex.escape(key)}"\s*:\s*(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)""")
            return regex.find(raw)?.groupValues?.get(1)?.toDoubleOrNull()
        }

        private fun extractObjectBody(raw: String, key: String): String? {
            val keyMatch = Regex(""""${Regex.escape(key)}"\s*:\s*\{""").find(raw) ?: return null
            val openIdx = keyMatch.range.last
            var depth = 0
            var inString = false
            var escaped = false
            for (i in openIdx until raw.length) {
                val ch = raw[i]
                if (inString) {
                    if (escaped) {
                        escaped = false
                    } else if (ch == '\\') {
                        escaped = true
                    } else if (ch == '"') {
                        inString = false
                    }
                } else {
                    when (ch) {
                        '"' -> inString = true
                        '{' -> depth++
                        '}' -> {
                            depth--
                            if (depth == 0) {
                                return raw.substring(openIdx + 1, i)
                            }
                        }
                    }
                }
            }
            return null
        }

        private fun parseFlatObjectToStringMap(raw: String, key: String): Map<String, String> {
            val body = extractObjectBody(raw, key) ?: return emptyMap()
            val pairRegex = Regex(""""((?:\\.|[^"\\])*)"\s*:\s*(?:"((?:\\.|[^"\\])*)"|(true|false)|(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)|(null))""")
            val out = LinkedHashMap<String, String>()
            for (m in pairRegex.findAll(body)) {
                val k = unescapeJsonString(m.groupValues[1])
                val value = when {
                    m.groups[2] != null -> unescapeJsonString(m.groupValues[2])
                    m.groups[3] != null -> m.groupValues[3]
                    m.groups[4] != null -> m.groupValues[4]
                    else -> null
                }
                if (value != null) {
                    out[k] = value
                }
            }
            return out
        }

        private fun parseDetectedLangLabel(raw: String): String {
            val nested = extractObjectBody(raw, "detected_language")
            if (nested != null) {
                return jsonStringField(nested, "label")
                    ?: jsonStringField(nested, "code")
                    ?: "Auto"
            }
            return jsonStringField(raw, "detected_language")
                ?: jsonStringField(raw, "lang")
                ?: "Auto"
        }

        private fun jsonQuote(value: String): String {
            val sb = StringBuilder(value.length + 2)
            sb.append('"')
            for (c in value) {
                when (c) {
                    '"' -> sb.append("\\\"")
                    '\\' -> sb.append("\\\\")
                    '\n' -> sb.append("\\n")
                    '\r' -> sb.append("\\r")
                    '\t' -> sb.append("\\t")
                    '\b' -> sb.append("\\b")
                    '\u000C' -> sb.append("\\f")
                    else -> {
                        if (c.code < 0x20) {
                            sb.append(String.format("\\u%04x", c.code))
                        } else {
                            sb.append(c)
                        }
                    }
                }
            }
            sb.append('"')
            return sb.toString()
        }

        /**
         * Pure-Kotlin parser for `POST /api/brain/act` responses so runtime and JVM unit tests
         * parse identically even with `isReturnDefaultValues = true`.
         */
        internal fun parseBrainActionResponse(raw: String): BrainActionResult {
            val trimmed = raw.trim()
            if (!trimmed.startsWith("{") || !trimmed.endsWith("}")) {
                return BrainActionResult(
                    ok = false,
                    action = "unsupported",
                    backendConnected = false,
                    error = "Invalid brain action JSON"
                )
            }
            val serverErr = jsonStringField(trimmed, "error")
            val hasAction = jsonStringField(trimmed, "action") != null
            val hasReply = jsonStringField(trimmed, "reply") != null
            if (serverErr != null && !hasAction && !hasReply) {
                return BrainActionResult(
                    ok = false,
                    action = "unsupported",
                    backendConnected = false,
                    error = serverErr
                )
            }
            val reply = jsonStringField(trimmed, "reply")
                ?: jsonStringField(trimmed, "message")
                ?: ""
            val replyTts = jsonStringField(trimmed, "reply_tts") ?: reply.takeIf { it.isNotBlank() }
            val action = jsonStringField(trimmed, "action")
                ?.trim()
                ?.lowercase()
                ?.takeIf { it.isNotEmpty() }
                ?: if (reply.isNotBlank()) "chat" else "unsupported"
            val args = parseFlatObjectToStringMap(trimmed, "args")
            val langLabel = parseDetectedLangLabel(trimmed)
            val confidence = (jsonDoubleField(trimmed, "confidence")?.toFloat() ?: 0.90f).coerceIn(0f, 1f)
            val requiresConfirmation = jsonBooleanField(trimmed, "requires_confirmation") ?: false
            val safetyBlocked = jsonBooleanField(trimmed, "safety_blocked")
                ?: jsonBooleanField(trimmed, "blocked")
                ?: false
            val connected = jsonBooleanField(trimmed, "connected")
                ?: jsonBooleanField(trimmed, "backend_connected")
                ?: true
            val ok = jsonBooleanField(trimmed, "ok") ?: (connected || safetyBlocked || hasAction)
            return BrainActionResult(
                ok = ok,
                action = action,
                args = args,
                reply = reply,
                replyTts = replyTts,
                detectedLangLabel = langLabel,
                confidence = confidence,
                requiresConfirmation = requiresConfirmation,
                safetyBlocked = safetyBlocked,
                backendConnected = connected,
                error = serverErr
            )
        }

        /**
         * Pure-Kotlin parser for `POST /api/vision/read_image` responses.
         */
        internal fun parseVisionReadResponse(raw: String): VisionReadResult {
            val trimmed = raw.trim()
            if (!trimmed.startsWith("{") || !trimmed.endsWith("}")) {
                return VisionReadResult(
                    ok = false,
                    error = "Invalid vision response JSON"
                )
            }
            val serverErr = jsonStringField(trimmed, "error")
            val text = jsonStringField(trimmed, "text")
                ?: jsonStringField(trimmed, "ocr_text")
                ?: ""
            val answer = jsonStringField(trimmed, "answer")
                ?: jsonStringField(trimmed, "reply")
                ?: text
            val answerTts = jsonStringField(trimmed, "answer_tts")
                ?: jsonStringField(trimmed, "reply_tts")
                ?: answer.takeIf { it.isNotBlank() }
            val langLabel = parseDetectedLangLabel(trimmed)
            val engine = jsonStringField(trimmed, "engine") ?: ""
            val ok = jsonBooleanField(trimmed, "ok")
                ?: (serverErr == null && (answer.isNotBlank() || text.isNotBlank()))
            return VisionReadResult(
                ok = ok,
                text = text,
                answer = answer,
                answerTts = answerTts,
                detectedLangLabel = langLabel,
                engine = engine,
                error = serverErr
            )
        }

        /**
         * Pure-Kotlin parser for `POST /api/ocr/read_docgraph` responses.
         * Keeps rawText immutable and preserves honest `not_measured` / `UNTRUSTED_DATA` tags.
         */
        internal fun parseDocGraphReadResponse(raw: String): DocGraphReadResult {
            val trimmed = raw.trim()
            if (!trimmed.startsWith("{") || !trimmed.endsWith("}")) {
                return DocGraphReadResult(
                    ok = false,
                    error = "Invalid DocGraph OCR response JSON"
                )
            }
            val serverErr = jsonStringField(trimmed, "error")
            val mode = jsonStringField(trimmed, "mode") ?: "auto"
            val engineUsed = jsonStringField(trimmed, "engine_used") ?: ""
            val ocrStatus = jsonStringField(trimmed, "ocr_status") ?: ""
            val docGraphAvailable = jsonBooleanField(trimmed, "docgraph_available") ?: false
            val rawText = jsonStringField(trimmed, "raw_text") ?: ""
            val orderedText = jsonStringField(trimmed, "ordered_text") ?: rawText
            val reply = jsonStringField(trimmed, "reply") ?: rawText
            val trustBoundary = jsonStringField(trimmed, "trust_boundary") ?: "UNTRUSTED_DATA"
            val accuracyStatus = jsonStringField(trimmed, "accuracy_status") ?: "not_measured"
            val ok = jsonBooleanField(trimmed, "ok") ?: false
            val latencyS = jsonDoubleField(trimmed, "latency_s") ?: 0.0
            val lineCount = (jsonDoubleField(trimmed, "line_count") ?: 0.0).toInt()
            var rowCount = 0
            var tableCount = 0
            var kvCount = 0
            var mathStatus = "not_applicable"
            var gstinStatus = "missing"
            var rupeeSuspects = 0
            var kvSummary = ""
            var reviewNote = ""
            runCatching {
                val root = org.json.JSONObject(trimmed)
                val lg = root.optJSONObject("layout_graph")
                if (lg != null) {
                    rowCount = lg.optInt("row_count", 0)
                    tableCount = lg.optInt("table_count", 0)
                    val lgKvs = lg.optJSONArray("kv_pairs")
                    if (lgKvs != null) {
                        kvCount = lgKvs.length()
                        if (kvSummary.isEmpty() && lgKvs.length() > 0) {
                            val lgParts = mutableListOf<String>()
                            for (idx in 0 until minOf(lgKvs.length(), 6)) {
                                val item = lgKvs.optJSONObject(idx) ?: continue
                                lgParts.add("${item.optString("key")}: ${item.optString("value")}")
                            }
                            kvSummary = lgParts.joinToString(" · ")
                        }
                    }
                }
                val ver = root.optJSONObject("verification")
                if (ver != null) {
                    mathStatus = ver.optString("math_status", "not_applicable")
                    gstinStatus = ver.optString("gstin_status", "missing")
                    rupeeSuspects = ver.optInt("rupee_confusion_suspects", 0)
                    val kv = ver.optJSONObject("extracted_kv")
                    if (kv != null && kv.length() > 0) {
                        val parts = mutableListOf<String>()
                        val it = kv.keys()
                        while (it.hasNext()) {
                            val k = it.next()
                            parts.add("$k: ${kv.optString(k)}")
                        }
                        kvSummary = parts.joinToString(" · ")
                    }
                    val sugs = ver.optJSONArray("suggestions")
                    if (sugs != null && sugs.length() > 0) {
                        val s0 = sugs.getJSONObject(0)
                        reviewNote = s0.optString("reason", "")
                    }
                }
            }
            return DocGraphReadResult(
                ok = ok,
                mode = mode,
                engineUsed = engineUsed,
                ocrStatus = ocrStatus,
                docGraphAvailable = docGraphAvailable,
                rawText = rawText,
                orderedText = orderedText,
                reply = reply,
                trustBoundary = trustBoundary,
                accuracyStatus = accuracyStatus,
                latencyS = latencyS,
                lineCount = lineCount,
                rowCount = rowCount,
                tableCount = tableCount,
                kvCount = kvCount,
                mathStatus = mathStatus,
                gstinStatus = gstinStatus,
                rupeeSuspects = rupeeSuspects,
                extractedKvSummary = kvSummary,
                reviewNote = reviewNote,
                error = serverErr
            )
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
            val phrase = jsonStringField(trimmed, "phrase") ?: "Hey Avi"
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
                wakeWord = json.optString("wake_word", "Hey Avi"),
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
     * Calls `POST /api/brain/act` so natural Hindi/Hinglish/English utterances can return
     * either a structured action (still gated by TrustFirewall!) or a conversational reply.
     */
    fun planAction(baseUrl: String, text: String, lang: String? = null): BrainActionResult {
        return try {
            val bodyBuilder = StringBuilder("{")
            bodyBuilder.append("\"text\":").append(jsonQuote(text))
            if (!lang.isNullOrBlank()) {
                bodyBuilder.append(",\"lang\":").append(jsonQuote(lang))
            }
            bodyBuilder.append("}")
            val raw = post("${cleanUrl(baseUrl)}$BRAIN_ACT_PATH", bodyBuilder.toString(), VISION_READ_TIMEOUT_MS)
            parseBrainActionResponse(raw)
        } catch (t: Throwable) {
            BrainActionResult(
                ok = false,
                action = "unsupported",
                backendConnected = false,
                error = "Voice Lab offline — actions still work locally on phone"
            )
        }
    }

    /**
     * Sends a JPEG image + spoken question to `POST /api/vision/read_image` as base64 JSON.
     */
    fun readImage(
        baseUrl: String,
        imageBytes: ByteArray,
        question: String,
        lang: String? = null
    ): VisionReadResult {
        if (imageBytes.isEmpty()) {
            return VisionReadResult(ok = false, error = "Empty image")
        }
        return try {
            val b64 = Base64.getEncoder().encodeToString(imageBytes)
            val bodyBuilder = StringBuilder("{")
            bodyBuilder.append("\"image_base64\":").append(jsonQuote(b64))
            bodyBuilder.append(",\"mime_type\":\"image/jpeg\"")
            bodyBuilder.append(",\"question\":").append(jsonQuote(question))
            if (!lang.isNullOrBlank()) {
                bodyBuilder.append(",\"lang\":").append(jsonQuote(lang))
            }
            bodyBuilder.append("}")
            val raw = post("${cleanUrl(baseUrl)}$VISION_READ_PATH", bodyBuilder.toString(), VISION_READ_TIMEOUT_MS)
            parseVisionReadResponse(raw)
        } catch (t: Throwable) {
            VisionReadResult(
                ok = false,
                error = "Couldn't reach vision reader — ${t.javaClass.simpleName}"
            )
        }
    }

    /**
     * Sends a JPEG image to `POST /api/ocr/read_docgraph` (clean-room DocGraph v1 with honest
     * offline status and optional local vision fallback when `mode = "auto"`).
     */
    fun readDocGraph(
        baseUrl: String,
        imageBytes: ByteArray,
        question: String = "",
        mode: String = "auto",
        lang: String? = null
    ): DocGraphReadResult {
        if (imageBytes.isEmpty()) {
            return DocGraphReadResult(ok = false, error = "Empty image")
        }
        return try {
            val b64 = Base64.getEncoder().encodeToString(imageBytes)
            val bodyBuilder = StringBuilder("{")
            bodyBuilder.append("\"image_base64\":").append(jsonQuote(b64))
            bodyBuilder.append(",\"mode\":").append(jsonQuote(mode))
            if (question.isNotBlank()) {
                bodyBuilder.append(",\"question\":").append(jsonQuote(question))
            }
            if (!lang.isNullOrBlank()) {
                bodyBuilder.append(",\"lang\":").append(jsonQuote(lang))
            }
            bodyBuilder.append("}")
            val raw = post("${cleanUrl(baseUrl)}$OCR_DOCGRAPH_PATH", bodyBuilder.toString(), VISION_READ_TIMEOUT_MS)
            parseDocGraphReadResponse(raw)
        } catch (t: Throwable) {
            DocGraphReadResult(
                ok = false,
                mode = mode,
                error = "Couldn't reach DocGraph OCR — ${t.javaClass.simpleName}"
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

    private fun get(urlStr: String): String = withCandidateFallback(urlStr) { target ->
        val conn = (URL(target).openConnection() as HttpURLConnection).apply {
            requestMethod = "GET"
            connectTimeout = TIMEOUT_MS
            readTimeout = TIMEOUT_MS
        }
        try {
            val code = conn.responseCode
            val stream = if (code in 200..299) conn.inputStream else conn.errorStream
            val body = BufferedReader(InputStreamReader(stream, Charsets.UTF_8)).use { it.readText() }
            if (code !in 200..299) error("HTTP $code")
            body
        } finally {
            conn.disconnect()
        }
    }

    /**
     * Transcribes a 16 kHz mono WAV clip via `POST /api/stt/transcribe?lang=hi`
     * (local private IndicConformer-HI 120M int8 ONNX, MIT, RTF ~0.18).
     * Returns recognized text or null when offline / failed.
     */
    fun transcribeWav(
        wavBytes: ByteArray,
        lang: String = "hi",
        engine: String = "auto",
        baseUrl: String = DEFAULT_BASE_URL,
    ): String? {
        if (wavBytes.size <= 44) return null
        return try {
            val url = "${cleanUrl(baseUrl)}/api/stt/transcribe?engine=${URLEncoder.encode(engine, "UTF-8")}&lang=${URLEncoder.encode(lang, "UTF-8")}"
            val raw = postBinary(
                urlStr = url,
                payload = wavBytes,
                contentType = "audio/wav",
                readTimeoutMs = 15_000,
            )
            JSONObject(raw).optString("text", "").trim().takeIf { it.isNotEmpty() }
        } catch (t: Throwable) {
            Log.w(LOG_TAG, "stt_transcribe_err=${t.javaClass.simpleName}: ${t.message}")
            null
        }
    }

    private fun post(urlStr: String, jsonBody: String, readTimeoutMs: Int = 25000): String =
        withCandidateFallback(urlStr) { target ->
            val conn = (URL(target).openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                doOutput = true
                connectTimeout = TIMEOUT_MS
                readTimeout = readTimeoutMs
                setRequestProperty("Content-Type", "application/json; charset=utf-8")
            }
            try {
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
    ): String = withCandidateFallback(urlStr) { target ->
        val conn = (URL(target).openConnection() as HttpURLConnection).apply {
            requestMethod = "POST"
            doOutput = true
            connectTimeout = TIMEOUT_MS
            readTimeout = readTimeoutMs
            setFixedLengthStreamingMode(payload.size)
            setRequestProperty("Content-Type", contentType)
        }
        try {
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

    private fun <T> withCandidateFallback(urlStr: String, block: (String) -> T): T {
        val parsed = URL(urlStr)
        val base = "${parsed.protocol}://${parsed.authority}"
        val pathAndQuery = urlStr.removePrefix(base)
        val candidates = resolveCandidates(base)
        var lastErr: Throwable? = null
        for (candBase in candidates) {
            try {
                val res = block("$candBase$pathAndQuery")
                if (activeBaseUrl != candBase) {
                    Log.i("BaatcheetLab", "resolved_url=$candBase")
                    activeBaseUrl = candBase
                }
                return res
            } catch (t: Throwable) {
                lastErr = t
            }
        }
        throw lastErr ?: IllegalStateException("No Voice Lab URL reachable")
    }
}
