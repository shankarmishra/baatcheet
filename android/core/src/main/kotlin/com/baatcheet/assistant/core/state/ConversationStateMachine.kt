package com.baatcheet.assistant.core.state

import com.baatcheet.assistant.core.model.ActionCard
import com.baatcheet.assistant.core.model.Decision
import com.baatcheet.assistant.core.model.ErrorCode
import com.baatcheet.assistant.core.model.Source
import com.baatcheet.assistant.core.policy.TrustFirewall

enum class AssistantState {
    IDLE,
    ARMING,
    LISTENING,
    RECOGNISING,
    DECIDING,
    CONFIRMING,
    ASKING,
    ACTING,
    VERIFYING,
    SPEAKING,
    CANCELLING
}

data class StateSnapshot(
    val state: AssistantState,
    val activeRequestId: String?,
    val pendingCard: ActionCard? = null,
    val pendingDecision: Decision? = null,
    val promptText: String? = null,
    val lastError: ErrorCode? = null,
    val lastCancelElapsedMs: Long = 0L
)

/**
 * Vol 2 §3 Single-Owner Conversation State Machine.
 * - Tracks activeRequestId to drop stale async events from older requests.
 * - Supports 300 ms cancel preemption from ANY non-IDLE state.
 * - Enforces TrustFirewall decision transitions and fingerprint-locked approvals.
 */
class ConversationStateMachine(
    private val clockMs: () -> Long = { System.currentTimeMillis() }
) {
    companion object {
        const val CANCEL_BUDGET_MS = 300L
    }

    private var snapshot = StateSnapshot(state = AssistantState.IDLE, activeRequestId = null)

    @Synchronized
    fun current(): StateSnapshot = snapshot

    @Synchronized
    fun beginRequest(requestId: String): StateSnapshot {
        snapshot = StateSnapshot(
            state = AssistantState.ARMING,
            activeRequestId = requestId
        )
        return snapshot
    }

    @Synchronized
    fun onMicrophoneReady(requestId: String): Boolean {
        if (!isValidActive(requestId, AssistantState.ARMING)) return false
        snapshot = snapshot.copy(state = AssistantState.LISTENING)
        return true
    }

    @Synchronized
    fun onAudioFailed(requestId: String, error: ErrorCode): Boolean {
        if (snapshot.activeRequestId != requestId) return false
        snapshot = StateSnapshot(
            state = AssistantState.IDLE,
            activeRequestId = null,
            lastError = error,
            promptText = error.userPromptHi
        )
        return true
    }

    @Synchronized
    fun onEndOfSpeech(requestId: String): Boolean {
        if (!isValidActive(requestId, AssistantState.LISTENING)) return false
        snapshot = snapshot.copy(state = AssistantState.RECOGNISING)
        return true
    }

    @Synchronized
    fun onFinalTranscript(requestId: String): Boolean {
        if (!isValidActive(requestId, AssistantState.RECOGNISING)) return false
        snapshot = snapshot.copy(state = AssistantState.DECIDING)
        return true
    }

    /**
     * Convenience entry point for text-bar / push-to-talk direct evaluation in V0.1.
     */
    @Synchronized
    fun enterDecidingDirect(requestId: String): StateSnapshot {
        snapshot = StateSnapshot(
            state = AssistantState.DECIDING,
            activeRequestId = requestId
        )
        return snapshot
    }

    @Synchronized
    fun onDecision(
        requestId: String,
        card: ActionCard,
        decision: Decision,
        clarifyQuestion: String? = null
    ): StateSnapshot {
        if (snapshot.activeRequestId != requestId) return snapshot
        if (snapshot.state == AssistantState.CANCELLING || snapshot.state == AssistantState.IDLE) {
            return snapshot
        }

        if (clarifyQuestion != null) {
            snapshot = snapshot.copy(
                state = AssistantState.ASKING,
                pendingCard = card,
                pendingDecision = decision,
                promptText = clarifyQuestion
            )
            return snapshot
        }

        snapshot = when (decision) {
            is Decision.Allow -> snapshot.copy(
                state = AssistantState.ACTING,
                pendingCard = card,
                pendingDecision = decision
            )
            is Decision.NeedConfirm, is Decision.NeedTouch -> snapshot.copy(
                state = AssistantState.CONFIRMING,
                pendingCard = card,
                pendingDecision = decision
            )
            is Decision.NeedUnlock -> snapshot.copy(
                state = AssistantState.SPEAKING,
                pendingCard = card,
                pendingDecision = decision,
                promptText = "Pehle phone unlock kijiye."
            )
            is Decision.Deny -> snapshot.copy(
                state = AssistantState.SPEAKING,
                pendingCard = card,
                pendingDecision = decision,
                promptText = decision.reason
            )
        }
        return snapshot
    }

    @Synchronized
    fun onApproval(
        requestId: String,
        approvalSource: Source,
        approvedFingerprint: String
    ): Boolean {
        if (!isValidActive(requestId, AssistantState.CONFIRMING)) return false
        val card = snapshot.pendingCard ?: return false
        val decision = snapshot.pendingDecision ?: return false
        val valid = TrustFirewall.validateApproval(decision, approvalSource, approvedFingerprint, card)
        if (!valid) {
            snapshot = snapshot.copy(
                state = AssistantState.SPEAKING,
                lastError = ErrorCode.SEC_01,
                promptText = "Approval reject hua — card badal gaya ya source valid nahi tha."
            )
            return false
        }
        snapshot = snapshot.copy(state = AssistantState.ACTING)
        return true
    }

    @Synchronized
    fun onActionAttemptFinished(requestId: String): Boolean {
        if (!isValidActive(requestId, AssistantState.ACTING)) return false
        snapshot = snapshot.copy(state = AssistantState.VERIFYING)
        return true
    }

    @Synchronized
    fun onVerificationReady(requestId: String, message: String): Boolean {
        if (!isValidActive(requestId, AssistantState.VERIFYING)) return false
        snapshot = snapshot.copy(
            state = AssistantState.SPEAKING,
            promptText = message
        )
        return true
    }

    @Synchronized
    fun onSpeakingFinished(requestId: String): Boolean {
        if (snapshot.activeRequestId != requestId) return false
        snapshot = StateSnapshot(state = AssistantState.IDLE, activeRequestId = null)
        return true
    }

    /**
     * Preempts ANY active state into CANCELLING -> IDLE within <= 300 ms budget.
     * Drops activeRequestId so any in-flight STT/NLU/action callbacks are ignored.
     */
    @Synchronized
    fun cancel(onStopWork: () -> Unit = {}): StateSnapshot {
        val t0 = clockMs()
        snapshot = snapshot.copy(
            state = AssistantState.CANCELLING,
            activeRequestId = null,
            pendingCard = null,
            pendingDecision = null
        )
        onStopWork()
        val elapsed = (clockMs() - t0).coerceAtLeast(0L)
        snapshot = StateSnapshot(
            state = AssistantState.IDLE,
            activeRequestId = null,
            promptText = "Ruk gaya.",
            lastCancelElapsedMs = elapsed
        )
        return snapshot
    }

    private fun isValidActive(requestId: String, expectedState: AssistantState): Boolean {
        return snapshot.activeRequestId == requestId && snapshot.state == expectedState
    }
}
