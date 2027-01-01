package com.baatcheet.assistant.speech

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.util.Log
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.sqrt

/**
 * Clean 16 kHz mono PCM16 WAV recorder with energy-based VAD silence stop.
 *
 * Designed to replace Infinix X693's broken Google SpeechRecognizer (`Failed to get language pack`,
 * `onError code=7` every 6s) by feeding clean WAV directly into `IndicConformer-HI 120M int8`
 * (`POST /api/stt/transcribe?lang=hi`, MIT, RTF 0.1827 — and later on-device ONNX Runtime!).
 */
class LocalWavRecorder {
    private val recording = AtomicBoolean(false)
    @Volatile private var worker: Thread? = null

    fun isRecording(): Boolean = recording.get()

    fun stop() {
        recording.set(false)
    }

    @SuppressLint("MissingPermission")
    fun startOnce(
        maxDurationMs: Long = 7_500L,
        silenceStopMs: Long = 950L,
        rmsSpeechThreshold: Double = 420.0,
        onRmsLevel: (Float) -> Unit = {},
        onWavReady: (ByteArray) -> Unit,
        onSilence: () -> Unit,
        onError: (String) -> Unit,
    ) {
        if (!recording.compareAndSet(false, true)) return
        val sampleRate = 16_000
        val minBuf = AudioRecord.getMinBufferSize(
            sampleRate,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
        )
        if (minBuf <= 0) {
            recording.set(false)
            onError("AudioRecord unavailable on this device.")
            return
        }
        val bufBytes = maxOf(minBuf * 2, 6400) // ~200 ms frame buffer
        val t = Thread {
            var recorder: AudioRecord? = null
            val pcmOut = ByteArrayOutputStream()
            try {
                recorder = AudioRecord(
                    MediaRecorder.AudioSource.VOICE_RECOGNITION,
                    sampleRate,
                    AudioFormat.CHANNEL_IN_MONO,
                    AudioFormat.ENCODING_PCM_16BIT,
                    bufBytes,
                )
                if (recorder.state != AudioRecord.STATE_INITIALIZED) {
                    recording.set(false)
                    onError("Microphone initialization failed.")
                    return@Thread
                }
                recorder.startRecording()
                val buf = ByteArray(3200) // 100 ms chunks @ 16 kHz mono PCM16
                val startedAt = System.currentTimeMillis()
                var heardSpeech = false
                var lastSpeechAt = startedAt

                while (recording.get()) {
                    val n = recorder.read(buf, 0, buf.size)
                    if (n <= 0) continue
                    val rms = computePcm16Rms(buf, n)
                    onRmsLevel(((rms - 150.0) / 2200.0).toFloat().coerceIn(0f, 1f))
                    val now = System.currentTimeMillis()
                    if (rms >= rmsSpeechThreshold) {
                        heardSpeech = true
                        lastSpeechAt = now
                    }
                    // Keep short lead-in buffer or active speech frames
                    if (heardSpeech || pcmOut.size() < 16_000) {
                        pcmOut.write(buf, 0, n)
                    } else if (pcmOut.size() >= 16_000) {
                        // Trim pre-roll window to last ~0.5s
                        val prev = pcmOut.toByteArray()
                        pcmOut.reset()
                        val keep = minOf(prev.size, 12_800)
                        pcmOut.write(prev, prev.size - keep, keep)
                        pcmOut.write(buf, 0, n)
                    }
                    if (heardSpeech && (now - lastSpeechAt) >= silenceStopMs) {
                        break
                    }
                    if ((now - startedAt) >= maxDurationMs) {
                        break
                    }
                }
                onRmsLevel(0f)
                val pcmBytes = pcmOut.toByteArray()
                if (!heardSpeech || pcmBytes.size < 6_400) {
                    onSilence()
                } else {
                    Log.i("BaatcheetWav", "captured pcm_bytes=${pcmBytes.size} dur_s=${"%.2f".format(pcmBytes.size / 32000.0)}")
                    onWavReady(wrapPcm16AsWav(pcmBytes, sampleRate = sampleRate))
                }
            } catch (e: Throwable) {
                Log.w("BaatcheetWav", "record_error=${e.javaClass.simpleName}: ${e.message}")
                onError(e.message ?: "Microphone read error")
            } finally {
                recording.set(false)
                onRmsLevel(0f)
                runCatching { recorder?.stop() }
                runCatching { recorder?.release() }
            }
        }.apply {
            name = "baatcheet-wav-recorder"
            isDaemon = true
        }
        worker = t
        t.start()
    }

    companion object {
        fun computePcm16Rms(data: ByteArray, length: Int): Double {
            val samples = length / 2
            if (samples <= 0) return 0.0
            var sumSq = 0.0
            var i = 0
            while (i + 1 < length) {
                val lo = data[i].toInt() and 0xFF
                val hi = data[i + 1].toInt()
                val s = ((hi shl 8) or lo).toShort().toDouble()
                sumSq += s * s
                i += 2
            }
            return sqrt(sumSq / samples)
        }

        fun wrapPcm16AsWav(pcm: ByteArray, sampleRate: Int = 16_000, channels: Int = 1): ByteArray {
            val byteRate = sampleRate * channels * 2
            val blockAlign = (channels * 2).toShort()
            val header = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN).apply {
                put("RIFF".toByteArray(Charsets.US_ASCII))
                putInt(36 + pcm.size)
                put("WAVE".toByteArray(Charsets.US_ASCII))
                put("fmt ".toByteArray(Charsets.US_ASCII))
                putInt(16) // PCM chunk size
                putShort(1) // PCM format
                putShort(channels.toShort())
                putInt(sampleRate)
                putInt(byteRate)
                putShort(blockAlign)
                putShort(16) // bits per sample
                put("data".toByteArray(Charsets.US_ASCII))
                putInt(pcm.size)
            }.array()
            return header + pcm
        }
    }
}
