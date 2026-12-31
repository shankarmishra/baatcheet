package com.baatcheet.assistant.core.state

import com.baatcheet.assistant.core.actions.UndoEntry
import com.baatcheet.assistant.core.actions.UndoLedger
import com.baatcheet.assistant.core.actions.UndoResult
import com.baatcheet.assistant.core.model.ActionCard
import com.baatcheet.assistant.core.model.ActionId
import com.baatcheet.assistant.core.model.Decision
import com.baatcheet.assistant.core.model.Source
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ConversationStateMachineTest {

    @Test
    fun `happy path transitions cleanly and ignores stale request IDs`() {
        val sm = ConversationStateMachine()
        assertEquals(AssistantState.IDLE, sm.current().state)

        sm.beginRequest("req-1")
        assertEquals(AssistantState.ARMING, sm.current().state)
        assertTrue(sm.onMicrophoneReady("req-1"))
        assertEquals(AssistantState.LISTENING, sm.current().state)

        // Stale request callback must be rejected
        assertFalse(sm.onEndOfSpeech("req-0"))
        assertEquals(AssistantState.LISTENING, sm.current().state)

        assertTrue(sm.onEndOfSpeech("req-1"))
        assertTrue(sm.onFinalTranscript("req-1"))
        assertEquals(AssistantState.DECIDING, sm.current().state)

        val card = ActionCard("c1", ActionId.TORCH_ON, mapOf("state" to "on"), Source.USER_VOICE, 0.96f)
        sm.onDecision("req-1", card, Decision.Allow)
        assertEquals(AssistantState.ACTING, sm.current().state)

        assertTrue(sm.onActionAttemptFinished("req-1"))
        assertEquals(AssistantState.VERIFYING, sm.current().state)

        assertTrue(sm.onVerificationReady("req-1", "Torch on kar diya."))
        assertEquals(AssistantState.SPEAKING, sm.current().state)

        assertTrue(sm.onSpeakingFinished("req-1"))
        assertEquals(AssistantState.IDLE, sm.current().state)
        assertNull(sm.current().activeRequestId)
    }

    @Test
    fun `cancel preempts active work within 300ms budget and clears pending card`() {
        var now = 1000L
        val sm = ConversationStateMachine(clockMs = { now })

        sm.beginRequest("req-2")
        sm.onMicrophoneReady("req-2")
        var stopped = false
        val after = sm.cancel {
            now += 12L
            stopped = true
        }

        assertTrue(stopped)
        assertEquals(AssistantState.IDLE, after.state)
        assertNull(after.activeRequestId)
        assertNull(after.pendingCard)
        assertTrue(after.lastCancelElapsedMs <= ConversationStateMachine.CANCEL_BUDGET_MS)
        // Old request cannot resume after cancel
        assertFalse(sm.onEndOfSpeech("req-2"))
    }

    @Test
    fun `UndoLedger reverts reversible actions and refuses irreversible ones`() {
        val ledger = UndoLedger()
        val torchCard = ActionCard("1", ActionId.TORCH_ON, mapOf("state" to "on"), Source.USER_VOICE, 0.98f)
        ledger.record(UndoEntry(torchCard, previousValue = "false", reversible = true, description = "TORCH_ON", timestampMs = 1L))

        val undoOk = ledger.undoLatest { UndoResult.Done("Torch band kar diya.") }
        assertTrue(undoOk is UndoResult.Done)
        assertEquals(0, ledger.size())

        val msgCard = ActionCard("2", ActionId.DRAFT_WHATSAPP, mapOf("to" to "Mummy"), Source.USER_VOICE, 0.95f)
        ledger.record(UndoEntry(msgCard, previousValue = null, reversible = false, description = "SENT_MESSAGE", timestampMs = 2L))
        val undoNo = ledger.undoLatest { UndoResult.Done("Should not run") }
        assertTrue(undoNo is UndoResult.NotPossible)
    }
}
