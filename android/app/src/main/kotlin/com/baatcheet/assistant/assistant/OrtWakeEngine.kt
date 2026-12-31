package com.baatcheet.assistant.assistant

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.util.Log
import java.nio.FloatBuffer
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.ln
import kotlin.math.log10
import kotlin.math.max
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * 100% offline on-device wake detector running `assets/wake/hey_avi_v1.onnx` (0.21 MB)
 * via ONNX Runtime Mobile (`MIT`).
 *
 * Exact feature parity with `scripts/overnight/build_wake_negatives_and_train.py`:
 *   - 16 kHz mono PCM16 -> 1.5s window (24,000 samples)
 *   - Soft peak normalize to 0.9
 *   - Hann window (400 samples, hop 160) -> 150 frames
 *   - 512-pt FFT power spectrum -> 40-bin Slaney-free mel filterbank (60..8000 Hz)
 *   - Natural log(max(mel, 1e-6)) standardized to mean=0, std=1
 *   - Tensor shape [1, 1, 40, 150] named `"logmel"` -> output `"prob"`
 */
class OrtWakeEngine(
    context: Context,
    private val assetPath: String = DEFAULT_ASSET_PATH,
    override val modelId: String = "baatcheet_wake_hey_avi_v1"
) : WakeEngine {

    companion object {
        private const val TAG = "BaatcheetWakeORT"
        const val DEFAULT_ASSET_PATH = "wake/hey_avi_v1.onnx"
        const val SR = 16_000
        const val TARGET_LEN = 24_000
        const val N_MELS = 40
        const val N_FFT = 512
        const val HALF_FFT = N_FFT / 2 + 1 // 257
        const val WIN_LEN = 400
        const val HOP_LEN = 160
        const val TARGET_FRAMES = 150

        private fun hzToMel(hz: Double): Double = 2595.0 * log10(1.0 + hz / 700.0)
        private fun melToHz(mel: Double): Double = 700.0 * (10.0.pow(mel / 2595.0) - 1.0)

        private val HANN: FloatArray = FloatArray(WIN_LEN) { i ->
            (0.5 * (1.0 - cos(2.0 * PI * i / (WIN_LEN - 1)))).toFloat()
        }

        private val MEL_FB: Array<FloatArray> = buildMelFilterbank()

        private fun buildMelFilterbank(): Array<FloatArray> {
            val fMin = 60.0
            val fMax = SR / 2.0
            val mMin = hzToMel(fMin)
            val mMax = hzToMel(fMax)
            val bins = IntArray(N_MELS + 2) { m ->
                val mel = mMin + (mMax - mMin) * m / (N_MELS + 1)
                val hz = melToHz(mel)
                ((N_FFT + 1) * hz / SR).toInt()
            }
            return Array(N_MELS) { m ->
                val row = FloatArray(HALF_FFT)
                val fl = bins[m]
                val fc = bins[m + 1]
                val fr = bins[m + 2]
                if (fc > fl) {
                    for (k in max(0, fl) until minOf(fc, HALF_FFT)) {
                        row[k] = (k - fl).toFloat() / (fc - fl).toFloat()
                    }
                }
                if (fr > fc) {
                    for (k in max(0, fc) until minOf(fr, HALF_FFT)) {
                        row[k] = (fr - k).toFloat() / (fr - fc).toFloat()
                    }
                }
                row
            }
        }

        /**
         * Pure-Kotlin iterative Cooley-Tukey radix-2 FFT (size = 512).
         * Returns magnitude-squared power for the first 257 rfft bins.
         */
        internal fun rfftPower512(realInput: FloatArray, outPower: FloatArray) {
            val re = FloatArray(N_FFT)
            val im = FloatArray(N_FFT)
            realInput.copyInto(re, endIndex = minOf(realInput.size, N_FFT))

            // Bit-reversal permutation
            var j = 0
            for (i in 1 until N_FFT) {
                var bit = N_FFT shr 1
                while (j and bit != 0) {
                    j = j xor bit
                    bit = bit shr 1
                }
                j = j xor bit
                if (i < j) {
                    val tr = re[i]; re[i] = re[j]; re[j] = tr
                    val ti = im[i]; im[i] = im[j]; im[j] = ti
                }
            }

            var len = 2
            while (len <= N_FFT) {
                val half = len shr 1
                val ang = -2.0 * PI / len
                val wStepRe = cos(ang).toFloat()
                val wStepIm = sin(ang).toFloat()
                var i = 0
                while (i < N_FFT) {
                    var wRe = 1f
                    var wIm = 0f
                    for (k in 0 until half) {
                        val uRe = re[i + k]
                        val uIm = im[i + k]
                        val vRe = re[i + k + half] * wRe - im[i + k + half] * wIm
                        val vIm = re[i + k + half] * wIm + im[i + k + half] * wRe
                        re[i + k] = uRe + vRe
                        im[i + k] = uIm + vIm
                        re[i + k + half] = uRe - vRe
                        im[i + k + half] = uIm - vIm
                        val nextRe = wRe * wStepRe - wIm * wStepIm
                        val nextIm = wRe * wStepIm + wIm * wStepRe
                        wRe = nextRe
                        wIm = nextIm
                    }
                    i += len
                }
                len = len shl 1
            }

            for (k in 0 until HALF_FFT) {
                outPower[k] = re[k] * re[k] + im[k] * im[k]
            }
        }

        internal fun pcm16ToLogMel(pcm16: ShortArray): FloatArray {
            val n = pcm16.size
            val x = FloatArray(TARGET_LEN)
            if (n >= TARGET_LEN) {
                val offset = n - TARGET_LEN
                for (i in 0 until TARGET_LEN) x[i] = pcm16[offset + i] / 32768f
            } else {
                val leftPad = (TARGET_LEN - n) / 2
                for (i in 0 until n) x[leftPad + i] = pcm16[i] / 32768f
            }

            var peak = 0f
            for (v in x) {
                val a = kotlin.math.abs(v)
                if (a > peak) peak = a
            }
            if (peak > 1e-4f) {
                val gain = 0.9f / peak
                for (i in x.indices) x[i] *= gain
            }

            val out = FloatArray(N_MELS * TARGET_FRAMES)
            val seg = FloatArray(N_FFT)
            val pwr = FloatArray(HALF_FFT)

            for (t in 0 until TARGET_FRAMES) {
                val st = t * HOP_LEN
                seg.fill(0f)
                val avail = minOf(WIN_LEN, TARGET_LEN - st)
                for (i in 0 until avail) {
                    seg[i] = x[st + i] * HANN[i]
                }
                rfftPower512(seg, pwr)
                for (m in 0 until N_MELS) {
                    var sum = 0f
                    val fb = MEL_FB[m]
                    for (k in 0 until HALF_FFT) {
                        val w = fb[k]
                        if (w > 0f) sum += pwr[k] * w
                    }
                    out[m * TARGET_FRAMES + t] = ln(max(sum, 1e-6f))
                }
            }

            var sum = 0.0
            for (v in out) sum += v
            val mean = (sum / out.size).toFloat()
            var sq = 0.0
            for (v in out) {
                val d = v - mean
                sq += d * d
            }
            val std = sqrt(sq / out.size).toFloat() + 1e-5f
            for (i in out.indices) out[i] = (out[i] - mean) / std
            return out
        }
    }

    private var env: OrtEnvironment? = null
    private var session: OrtSession? = null

    override val isAvailable: Boolean
        get() = session != null

    init {
        try {
            val modelBytes = context.assets.open(assetPath).use { it.readBytes() }
            val ortEnv = OrtEnvironment.getEnvironment()
            val opts = OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(1)
            }
            env = ortEnv
            session = ortEnv.createSession(modelBytes, opts)
            Log.i(TAG, "loaded asset=$assetPath bytes=${modelBytes.size}")
        } catch (t: Throwable) {
            Log.w(TAG, "unavailable asset=$assetPath err=${t.javaClass.simpleName}:${t.message}")
            session = null
            env = null
        }
    }

    override fun scoreWindow(pcm16Mono16k: ShortArray, ttsSpeaking: Boolean): WakeEngineResult {
        val thr = WakeWordForegroundService.effectiveThreshold(ttsSpeaking)
        val ortSession = session ?: return WakeEngineResult(
            status = WakeEngineStatus.ENGINE_NOT_BUNDLED,
            detected = false,
            probability = 0.0,
            threshold = thr,
            detail = WakeWordForegroundService.STATUS_ENGINE_NOT_BUNDLED
        )
        val ortEnv = env ?: return WakeEngineResult(
            status = WakeEngineStatus.ERROR,
            detected = false,
            threshold = thr,
            detail = "ORT env null"
        )
        return try {
            val features = pcm16ToLogMel(pcm16Mono16k)
            val shape = longArrayOf(1, 1, N_MELS.toLong(), TARGET_FRAMES.toLong())
            val tensor = OnnxTensor.createTensor(ortEnv, FloatBuffer.wrap(features), shape)
            tensor.use { t ->
                val res = ortSession.run(mapOf("logmel" to t))
                res.use { r ->
                    val probArr = r[0].value as FloatArray
                    val prob = probArr[0].toDouble().coerceIn(0.0, 1.0)
                    WakeEngineResult(
                        status = WakeEngineStatus.READY,
                        detected = prob >= thr,
                        probability = prob,
                        threshold = thr,
                        detail = if (prob >= thr) "Hey Avi detected" else "listening"
                    )
                }
            }
        } catch (t: Throwable) {
            Log.w(TAG, "infer_err=${t.javaClass.simpleName}:${t.message}")
            WakeEngineResult(
                status = WakeEngineStatus.ERROR,
                detected = false,
                threshold = thr,
                detail = t.message ?: "ORT inference error"
            )
        }
    }

    override fun close() {
        runCatching { session?.close() }
        session = null
        env = null
    }
}
