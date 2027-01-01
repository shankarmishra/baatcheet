package com.baatcheet.assistant.speech

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder

class LocalWavRecorderTest {

    @Test
    fun wrapPcm16AsWavProducesValidRiffHeader() {
        val pcm = ByteArray(3200) { 0 }
        val wav = LocalWavRecorder.wrapPcm16AsWav(pcm, sampleRate = 16_000, channels = 1)
        assertEquals(44 + pcm.size, wav.size)
        assertEquals("RIFF", String(wav, 0, 4, Charsets.US_ASCII))
        assertEquals("WAVE", String(wav, 8, 4, Charsets.US_ASCII))
        assertEquals("fmt ", String(wav, 12, 4, Charsets.US_ASCII))
        assertEquals("data", String(wav, 36, 4, Charsets.US_ASCII))
        val bb = ByteBuffer.wrap(wav).order(ByteOrder.LITTLE_ENDIAN)
        assertEquals(36 + pcm.size, bb.getInt(4))
        assertEquals(16_000, bb.getInt(24))
        assertEquals(pcm.size, bb.getInt(40))
    }

    @Test
    fun computePcm16RmsDistinguishesSilenceAndSpeech() {
        val silence = ByteArray(320)
        assertEquals(0.0, LocalWavRecorder.computePcm16Rms(silence, silence.size), 0.01)

        val tone = ByteArray(320)
        val bb = ByteBuffer.wrap(tone).order(ByteOrder.LITTLE_ENDIAN)
        for (i in 0 until 160) {
            bb.putShort(i * 2, if (i % 2 == 0) 2000.toShort() else (-2000).toShort())
        }
        assertTrue(LocalWavRecorder.computePcm16Rms(tone, tone.size) > 1900.0)
    }
}
