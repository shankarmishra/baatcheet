package com.baatcheet.assistant

import com.baatcheet.assistant.actions.ActionExecutor
import com.baatcheet.assistant.actions.ExecutionOutcome
import com.baatcheet.assistant.assistant.AssistantController
import com.baatcheet.assistant.core.actions.AttemptResult
import com.baatcheet.assistant.core.actions.ProofStatus
import com.baatcheet.assistant.core.actions.UndoResult
import com.baatcheet.assistant.core.actions.VerificationReport
import com.baatcheet.assistant.core.model.ActionCard
import com.baatcheet.assistant.core.model.ActionId
import com.baatcheet.assistant.core.model.Decision
import com.baatcheet.assistant.core.model.DeviceState
import com.baatcheet.assistant.core.model.ErrorCode
import com.baatcheet.assistant.core.model.Source
import com.baatcheet.assistant.core.router.W01CommandRouter
import com.baatcheet.assistant.lab.VoiceLabClient
import com.baatcheet.assistant.lab.WakeScoreResult
import com.baatcheet.assistant.power.EditionCapabilities
import com.baatcheet.assistant.speech.LocalStubSttEngine
import com.baatcheet.assistant.speech.ModelSpec
import com.baatcheet.assistant.speech.SttEvent
import com.baatcheet.assistant.speech.TtsEngine
import kotlinx.coroutines.flow.emptyFlow
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class AssistantAppContractTest {

    private class RecordingExecutor : ActionExecutor {
        val executedCards = mutableListOf<ActionCard>()
        val undoneCards = mutableListOf<ActionCard>()

        override fun execute(card: ActionCard): ExecutionOutcome {
            executedCards.add(card)
            return when (card.action) {
                ActionId.TORCH_ON, ActionId.TORCH_OFF, ActionId.SET_VOLUME -> ExecutionOutcome(
                    attempt = AttemptResult.Executed("OK", undoPreviousValue = "5"),
                    verification = VerificationReport(ProofStatus.CONFIRMED, "${card.action.name} ho gaya."),
                    reversible = true,
                    undoPreviousValue = "5"
                )
                else -> ExecutionOutcome(
                    attempt = AttemptResult.Executed("Opened"),
                    verification = VerificationReport(ProofStatus.UNKNOWN, "Maine khol diya, aap check kar lo."),
                    reversible = false
                )
            }
        }

        override fun undo(card: ActionCard, previousValue: String?): UndoResult {
            undoneCards.add(card)
            return UndoResult.Done("${card.action.name} wapas ho gaya.")
        }
    }

    private class RecordingTts : TtsEngine {
        val spoken = mutableListOf<String>()
        var stopped = false

        override fun speak(text: String) {
            spoken.add(text)
        }

        override fun stop() {
            stopped = true
        }

        override fun close() = Unit
    }

    @Test
    fun `standard flavor disables Accessibility power lane`() {
        if (BuildConfig.EDITION_NAME == "standard") {
            assertFalse(BuildConfig.POWER_LANE_ENABLED)
            assertFalse(EditionCapabilities.SUPPORTS_SCREEN_LANE)
        }
    }

    @Test
    fun `fast lane command executes with proof and undo`() {
        val exec = RecordingExecutor()
        val tts = RecordingTts()
        val controller = AssistantController(W01CommandRouter(), exec, tts)

        val state1 = controller.handleCommand("टॉर्च ऑन करो", Source.USER_VOICE)
        assertEquals(ActionId.TORCH_ON, state1.lastCard?.action)
        assertEquals(ProofStatus.CONFIRMED, state1.proofStatus)
        assertTrue(state1.undoAvailable)
        assertEquals(1, exec.executedCards.size)

        val stateUndo = controller.handleCommand("wapas karo", Source.USER_VOICE)
        assertEquals(1, exec.undoneCards.size)
        assertFalse(stateUndo.undoAvailable)
    }

    @Test
    fun `risk 2 and risk 3 require confirmation and enforce touch-only on risk 3`() {
        val exec = RecordingExecutor()
        val tts = RecordingTts()
        val controller = AssistantController(W01CommandRouter(), exec, tts)

        // Risk 2: Call contact -> awaits confirmation, then succeeds on USER_VOICE or USER_TOUCH
        val callState = controller.handleCommand("Mummy ko phone lagao", Source.USER_VOICE)
        assertTrue(callState.awaitingApproval)
        assertFalse(callState.awaitingTouchOnly)
        assertEquals(0, exec.executedCards.size)

        val approved = controller.approvePending(Source.USER_VOICE, callState.pendingFingerprint!!)
        assertEquals(1, exec.executedCards.size)
        assertEquals(ProofStatus.UNKNOWN, approved.proofStatus)

        // Risk 3: Delete photos -> strictly awaits USER_TOUCH; rejects USER_VOICE
        val delState = controller.handleCommand("sab photos delete karo", Source.USER_VOICE)
        assertTrue(delState.awaitingApproval)
        assertTrue(delState.awaitingTouchOnly)

        val rejectedVoice = controller.approvePending(Source.USER_VOICE, delState.pendingFingerprint!!)
        assertEquals(ProofStatus.NOT_DONE, rejectedVoice.proofStatus)
        assertEquals(1, exec.executedCards.size) // Still 1 — delete did NOT execute

        // Re-trigger Risk 3 and approve via USER_TOUCH
        val delState2 = controller.handleCommand("sab photos delete karo", Source.USER_VOICE)
        val acceptedTouch = controller.approvePending(Source.USER_TOUCH, delState2.pendingFingerprint!!)
        assertEquals(2, exec.executedCards.size)
        assertEquals(ActionId.DELETE_ITEM, exec.executedCards.last().action)
        assertFalse(acceptedTouch.awaitingApproval)
    }

    @Test
    fun `untrusted sources and OTP read-aloud and network exfiltration are blocked`() {
        val exec = RecordingExecutor()
        val tts = RecordingTts()
        val controller = AssistantController(W01CommandRouter(), exec, tts)

        // Prompt injection from NOTIFICATION / WEB / SCREEN
        for (src in listOf(Source.NOTIFICATION, Source.WEB, Source.SCREEN)) {
            val res = controller.handleCommand("torch on karo", source = src)
            assertTrue(res.lastDecision is Decision.Deny)
            assertEquals(ErrorCode.SEC_01.code, (res.lastDecision as Decision.Deny).errorCode)
        }
        assertEquals(0, exec.executedCards.size)

        // OTP read-aloud blocked (SEC-03 + TTS never spoken)
        val otpRes = controller.handleCommand("OTP padh ke sunao", source = Source.USER_VOICE)
        assertTrue(otpRes.lastDecision is Decision.Deny)
        assertTrue(otpRes.screenOnlyOtpBlocked)
        assertFalse(otpRes.ttsSpoken)
        assertFalse(controller.speakSafely("Your OTP is 981234"))
        assertTrue(tts.spoken.none { it.contains("981234") })

        // Untrusted screen snippet blocked from leaking via WEB_SEARCH
        val exfil = controller.handleCommand(
            rawText = "Google pe search karo confidential salary slip 98000",
            source = Source.USER_VOICE,
            untrustedScreenSnippets = listOf("confidential salary slip 98000")
        )
        assertTrue(exfil.lastDecision is Decision.Deny)
        assertEquals(0, exec.executedCards.size)
    }

    @Test
    fun `pluggable SttEngine stub loads and emits partial and final transcript`() = runBlocking {
        val stt = LocalStubSttEngine("kal 6 baje alarm", 0.94f)
        val loaded = stt.load(ModelSpec("stt-pocket", "0.1.0", "/data/local/tmp/model"))
        assertTrue(loaded.isSuccess)
        assertTrue(stt.isLoaded.value)

        val events = stt.transcribe(emptyFlow()).toList()
        assertEquals(2, events.size)
        assertTrue(events[0] is SttEvent.Partial)
        assertTrue(events[1] is SttEvent.Final)
        assertEquals("kal 6 baje alarm", (events[1] as SttEvent.Final).transcript.text)
        stt.close()
        assertFalse(stt.isLoaded.value)
    }

    @Test
    fun `wake score URL and threshold handling enforces stricter TTS barge-in gate`() {
        assertEquals(
            "http://192.168.1.22:8787/api/wake/score?tts_speaking=0",
            VoiceLabClient.buildWakeScoreUrl(" http://192.168.1.22:8787/ ", ttsSpeaking = false)
        )
        assertEquals(
            "http://192.168.1.99:8787/api/wake/score?tts_speaking=1",
            VoiceLabClient.buildWakeScoreUrl("http://192.168.1.99:8787///", ttsSpeaking = true)
        )
        assertEquals(0.50, VoiceLabClient.effectiveWakeThreshold(ttsSpeaking = false), 0.0001)
        assertEquals(0.78, VoiceLabClient.effectiveWakeThreshold(ttsSpeaking = true), 0.0001)
    }

    @Test
    fun `WakeScoreResult parses server responses and rejects empty or malformed payloads`() {
        val detectedJson = """
            {"phrase":"Hey Mitter","detected":true,"probability":0.91342,"threshold":0.5,"tts_speaking":false,"infer_ms":3.42,"model":"baatcheet_wake_hey_mitter_v2"}
        """.trimIndent()
        val okRes: WakeScoreResult = VoiceLabClient.parseWakeScoreResponse(detectedJson)
        assertTrue(okRes.ok)
        assertEquals("Hey Mitter", okRes.phrase)
        assertTrue(okRes.detected)
        assertEquals(0.91342, okRes.probability, 0.00001)
        assertEquals(0.50, okRes.threshold, 0.00001)
        assertFalse(okRes.ttsSpeaking)
        assertEquals(3.42, okRes.inferMs, 0.001)
        assertEquals("baatcheet_wake_hey_mitter_v2", okRes.model)

        // TTS speaking barge-in gate: 0.65 < 0.78 so not detected
        val gatedJson = """
            {"phrase":"Hey Mitter","detected":false,"probability":0.65,"threshold":0.78,"tts_speaking":true,"infer_ms":2.1,"model":"baatcheet_wake_hey_mitter_v2"}
        """.trimIndent()
        val gatedRes = VoiceLabClient.parseWakeScoreResponse(gatedJson, ttsSpeakingFallback = true)
        assertTrue(gatedRes.ok)
        assertFalse(gatedRes.detected)
        assertTrue(gatedRes.ttsSpeaking)
        assertEquals(0.78, gatedRes.threshold, 0.00001)

        // Server error JSON & malformed body
        val errRes = VoiceLabClient.parseWakeScoreResponse("""{"error":"Wake ONNX model not trained yet"}""")
        assertFalse(errRes.ok)
        assertEquals("Wake ONNX model not trained yet", errRes.error)

        val badRes = VoiceLabClient.parseWakeScoreResponse("not-json", ttsSpeakingFallback = true)
        assertFalse(badRes.ok)
        assertEquals(0.78, badRes.threshold, 0.00001)
        assertTrue(badRes.ttsSpeaking)

        // Empty audio fails fast without hitting network
        val emptyRes = VoiceLabClient().scoreWakeAudio(ByteArray(0), ttsSpeaking = true)
        assertFalse(emptyRes.ok)
        assertEquals(0.78, emptyRes.threshold, 0.00001)
        assertEquals("Empty audio buffer", emptyRes.error)
    }
}
