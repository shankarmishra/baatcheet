package com.baatcheet.assistant.lab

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

/**
 * Lightweight stdlib client connecting the Android Voice Lab & Chat tabs
 * directly to the user's private local Baatcheet Voice Lab server on LAN.
 */
class VoiceLabClient {
    companion object {
        const val DEFAULT_BASE_URL = "http://192.168.1.22:8787"
        private const val TIMEOUT_MS = 2800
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
}
