package com.baatcheet.assistant

import com.baatcheet.assistant.assistant.PcmRingBuffer
import com.baatcheet.assistant.assistant.UnbundledWakeEngine
import com.baatcheet.assistant.assistant.WakeEngineStatus
import com.baatcheet.assistant.assistant.WakeServiceAction
import com.baatcheet.assistant.assistant.WakeServiceState
import com.baatcheet.assistant.assistant.WakeServiceStateMachine
import com.baatcheet.assistant.assistant.WakeWordForegroundService
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class SystemOverlayAndWakeServiceTest {

    @Test
    fun `ring buffer keeps exact chronological 2s window on wraparound and clears RAM`() {
        // Verify default matches 16 kHz * 2.0s = 32,000 samples (RAM-only, zero disk I/O).
        val defaultBuf = PcmRingBuffer()
        assertEquals(32_000, defaultBuf.capacitySamples)
        assertEquals(0, defaultBuf.size)
        assertFalse(defaultBuf.isFull)

        // Test wraparound determinism with small ring buffer.
        val ring = PcmRingBuffer(capacitySamples = 5)
        ring.write(shortArrayOf(1, 2, 3))
        assertEquals(3, ring.size)
        assertFalse(ring.isFull)
        assertArrayEquals(shortArrayOf(1, 2, 3), ring.snapshot())

        // Write crossing boundary: keeps last 5 -> [2, 3, 4, 5, 6]
        ring.write(shortArrayOf(4, 5, 6))
        assertEquals(5, ring.size)
        assertTrue(ring.isFull)
        assertEquals(6L, ring.totalSamplesWritten)
        assertArrayEquals(shortArrayOf(2, 3, 4, 5, 6), ring.snapshot())

        // Single write larger than capacity keeps only trailing 5 samples -> [11, 12, 13, 14, 15]
        ring.write(shortArrayOf(7, 8, 9, 10, 11, 12, 13, 14, 15))
        assertEquals(5, ring.size)
        assertArrayEquals(shortArrayOf(11, 12, 13, 14, 15), ring.snapshot())

        // Verify little-endian byte snapshot matches sample values in RAM.
        val le = ring.snapshotPcm16LeBytes()
        assertEquals(10, le.size)
        assertEquals(11.toByte(), le[0])
        assertEquals(0.toByte(), le[1])
        assertEquals(15.toByte(), le[8])
        assertEquals(0.toByte(), le[9])

        // Slice write works without touching unrelated elements.
        ring.write(shortArrayOf(99, 21, 22, 88), offset = 1, length = 2)
        assertArrayEquals(shortArrayOf(13, 14, 15, 21, 22), ring.snapshot())

        // Clear wipes buffer state completely.
        ring.clear()
        assertEquals(0, ring.size)
        assertFalse(ring.isFull)
        assertEquals(0, ring.snapshot().size)
    }

    @Test
    fun `TTS guard threshold switches cleanly between 0_50 and 0_78`() {
        assertEquals(0.50, WakeWordForegroundService.effectiveThreshold(ttsSpeaking = false), 0.0001)
        assertEquals(0.78, WakeWordForegroundService.effectiveThreshold(ttsSpeaking = true), 0.0001)

        // With engine available: 0.65 passes normally (0.50) but is blocked during TTS (0.78).
        assertTrue(
            WakeWordForegroundService.shouldTriggerWake(
                probability = 0.65,
                ttsSpeaking = false,
                engineAvailable = true
            )
        )
        assertFalse(
            WakeWordForegroundService.shouldTriggerWake(
                probability = 0.65,
                ttsSpeaking = true,
                engineAvailable = true
            )
        )
        assertTrue(
            WakeWordForegroundService.shouldTriggerWake(
                probability = 0.78,
                ttsSpeaking = true,
                engineAvailable = true
            )
        )

        // With engine unavailable: NEVER fakes wake detection regardless of probability.
        assertFalse(
            WakeWordForegroundService.shouldTriggerWake(
                probability = 0.99,
                ttsSpeaking = false,
                engineAvailable = false
            )
        )
    }

    @Test
    fun `unbundled wake engine reports explicit ENGINE_NOT_BUNDLED and never fakes detection`() {
        val engine = UnbundledWakeEngine()
        assertFalse(engine.isAvailable)

        val idleRes = engine.scoreWindow(ShortArray(160), ttsSpeaking = false)
        assertEquals(WakeEngineStatus.ENGINE_NOT_BUNDLED, idleRes.status)
        assertFalse(idleRes.detected)
        assertEquals(0.0, idleRes.probability, 0.0001)
        assertEquals(0.50, idleRes.threshold, 0.0001)
        assertTrue(idleRes.detail.contains("ENGINE_NOT_BUNDLED"))

        val ttsRes = engine.scoreWindow(ShortArray(160), ttsSpeaking = true)
        assertEquals(WakeEngineStatus.ENGINE_NOT_BUNDLED, ttsRes.status)
        assertFalse(ttsRes.detected)
        assertEquals(0.78, ttsRes.threshold, 0.0001)
    }

    @Test
    fun `wake service state machine and notification actions transition honestly`() {
        val sm = WakeServiceStateMachine()
        assertEquals(WakeServiceState.STOPPED, sm.state)

        // Honest path when ORT Mobile model is not bundled
        assertEquals(WakeServiceState.STARTING, sm.onStartRequested())
        assertEquals(WakeServiceState.STANDBY_ENGINE_UNAVAILABLE, sm.onEngineUnavailable())

        val standbyNotif = WakeWordForegroundService.buildNotificationSpec(sm.state, ttsSpeaking = false)
        assertTrue(standbyNotif.isOngoing)
        assertTrue(standbyNotif.text.contains("ENGINE_NOT_BUNDLED"))
        assertEquals("Pause", standbyNotif.primaryActionLabel)
        assertEquals(WakeWordForegroundService.ACTION_PAUSE, standbyNotif.primaryActionIntent)
        assertEquals(WakeWordForegroundService.ACTION_STOP, standbyNotif.stopActionIntent)

        // Pause and resume back to unavailable when engine still missing
        assertEquals(WakeServiceState.PAUSED, sm.onPauseRequested())
        val pausedNotif = WakeWordForegroundService.buildNotificationSpec(sm.state, ttsSpeaking = false)
        assertEquals("Hey Mitter paused", pausedNotif.title)
        assertEquals("Resume", pausedNotif.primaryActionLabel)
        assertEquals(WakeWordForegroundService.ACTION_RESUME, pausedNotif.primaryActionIntent)

        assertEquals(WakeServiceState.STANDBY_ENGINE_UNAVAILABLE, sm.onResumeRequested(engineAvailable = false))

        // Full listening path when engine becomes available
        assertEquals(WakeServiceState.PAUSED, sm.onPauseRequested())
        assertEquals(WakeServiceState.LISTENING, sm.onResumeRequested(engineAvailable = true))
        val listeningNotif = WakeWordForegroundService.buildNotificationSpec(sm.state, ttsSpeaking = true)
        assertEquals("Hey Mitter ready", listeningNotif.title)
        assertTrue(listeningNotif.text.contains("0.78"))
        assertEquals("Pause", listeningNotif.primaryActionLabel)

        // Stop & error transitions
        assertEquals(WakeServiceState.ERROR, sm.onError())
        assertEquals(WakeServiceState.STOPPED, sm.onStopRequested())
        assertFalse(WakeWordForegroundService.buildNotificationSpec(sm.state, ttsSpeaking = false).isOngoing)

        // Action intent resolver
        assertEquals(WakeServiceAction.START, WakeWordForegroundService.resolveAction(WakeWordForegroundService.ACTION_START))
        assertEquals(WakeServiceAction.PAUSE, WakeWordForegroundService.resolveAction(WakeWordForegroundService.ACTION_PAUSE))
        assertEquals(WakeServiceAction.RESUME, WakeWordForegroundService.resolveAction(WakeWordForegroundService.ACTION_RESUME))
        assertEquals(WakeServiceAction.STOP, WakeWordForegroundService.resolveAction(WakeWordForegroundService.ACTION_STOP))
        assertEquals(WakeServiceAction.SET_TTS_SPEAKING, WakeWordForegroundService.resolveAction(WakeWordForegroundService.ACTION_SET_TTS_SPEAKING))
        assertEquals(WakeServiceAction.UNKNOWN, WakeWordForegroundService.resolveAction(null))
    }
}
