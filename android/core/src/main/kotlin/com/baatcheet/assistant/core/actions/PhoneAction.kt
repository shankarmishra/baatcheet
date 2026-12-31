package com.baatcheet.assistant.core.actions

import com.baatcheet.assistant.core.model.ActionCard
import com.baatcheet.assistant.core.model.ActionId
import java.util.ArrayDeque

sealed interface CheckResult {
    data object Ready : CheckResult
    data class Blocked(val errorCode: String, val reason: String) : CheckResult
}

sealed interface AttemptResult {
    data class Executed(val detail: String, val undoPreviousValue: String? = null) : AttemptResult
    data class Failed(val errorCode: String, val detail: String) : AttemptResult
}

enum class ProofStatus {
    CONFIRMED,
    NOT_DONE,
    UNKNOWN
}

data class VerificationReport(
    val status: ProofStatus,
    val userMessage: String
)

sealed interface UndoResult {
    data class Done(val detail: String) : UndoResult
    data class NotPossible(val reason: String) : UndoResult
}

/**
 * Vol 2 §2 contract for every phone action adapter: check -> act -> verify -> undo.
 */
interface PhoneAction {
    val actionId: ActionId
    suspend fun check(card: ActionCard): CheckResult
    suspend fun act(card: ActionCard): AttemptResult
    suspend fun verify(card: ActionCard): VerificationReport
    suspend fun undo(card: ActionCard, previousValue: String?): UndoResult
}

data class UndoEntry(
    val card: ActionCard,
    val previousValue: String?,
    val reversible: Boolean,
    val description: String,
    val timestampMs: Long
)

/**
 * Thread-safe bounded Undo Ledger (Vol 2 §2 & Vol 3 ACT-08 / ACT-09).
 */
class UndoLedger(private val maxEntries: Int = 25) {
    private val stack = ArrayDeque<UndoEntry>()

    @Synchronized
    fun record(entry: UndoEntry) {
        if (stack.size >= maxEntries) {
            stack.removeLast()
        }
        stack.addFirst(entry)
    }

    @Synchronized
    fun peek(): UndoEntry? = stack.peekFirst()

    @Synchronized
    fun pop(): UndoEntry? = if (stack.isEmpty()) null else stack.removeFirst()

    @Synchronized
    fun size(): Int = stack.size

    @Synchronized
    fun clear() = stack.clear()

    /**
     * Attempts to undo the most recent recorded action using the provided executor callback.
     */
    @Synchronized
    fun undoLatest(reverter: (UndoEntry) -> UndoResult): UndoResult {
        val latest = peek() ?: return UndoResult.NotPossible("Pichhla koi kaam nahi mila.")
        if (!latest.reversible) {
            return UndoResult.NotPossible("${latest.description} ko wapas nahi kiya ja sakta.")
        }
        val result = reverter(latest)
        if (result is UndoResult.Done) {
            pop()
        }
        return result
    }
}
