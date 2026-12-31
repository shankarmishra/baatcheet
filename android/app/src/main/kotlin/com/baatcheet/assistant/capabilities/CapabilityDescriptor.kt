package com.baatcheet.assistant.capabilities

import com.baatcheet.assistant.core.model.ActionId

/**
 * Capability-level risk classification aligned with Playbook §8 and Blueprint §4–§6.
 */
enum class RiskLevel {
    LOW,
    MEDIUM,
    HIGH,
    BLOCKED
}

/**
 * Confirmation gate required before a capability may execute or hand off to the user.
 */
enum class ConfirmationPolicy {
    NONE,
    ASK_IF_AMBIGUOUS,
    EXPLICIT_USER_CONFIRM,
    USER_ONLY_ON_SCREEN
}

/**
 * How postconditions can honestly be verified after invoking a capability.
 */
enum class VerificationMode {
    /** Local system state or callback can prove completion. */
    OBSERVABLE_STATE,

    /** External app, share sheet, dialer, or settings panel was opened for the user to finish. */
    USER_HANDOFF_ONLY,

    /** No verifier available (e.g. blocked or unimplemented capability). */
    NONE
}

/**
 * Retry guidance for capability execution failures (Playbook §8).
 */
enum class RetryPolicy {
    NONE,
    ONCE_RETRYABLE,
    AFTER_USER_FIX,
    FALLBACK
}

/**
 * Declarative contract describing an Android capability, its risk and confirmation policy,
 * availability, permissions, offline support, and verification strategy.
 */
data class CapabilityDescriptor(
    val id: String,
    val version: String = "1.0.0",
    val actionId: ActionId? = null,
    val category: String,
    val description: String,
    val inputSchema: Map<String, String> = emptyMap(),
    val outputSchema: Map<String, String> = emptyMap(),
    val requiredPermissions: List<String> = emptyList(),
    val minApiLevel: Int = 26,
    val maxApiLevel: Int? = null,
    val offlineCapable: Boolean = true,
    val offlineRequired: Boolean = true,
    val riskLevel: RiskLevel,
    val reversible: Boolean = false,
    val confirmationPolicy: ConfirmationPolicy,
    val verificationMode: VerificationMode,
    val preconditions: List<String> = emptyList(),
    val postconditions: List<String> = emptyList(),
    val timeoutMs: Long = 5_000L,
    val retryPolicy: RetryPolicy = RetryPolicy.NONE,
    val fallbackIds: List<String> = emptyList(),
    val available: Boolean = true,
    val unavailableReason: String? = null,
    val integrationTier: Int = 1
) {
    fun isSupportedOnApi(apiLevel: Int): Boolean =
        apiLevel >= minApiLevel && (maxApiLevel == null || apiLevel <= maxApiLevel)
}

/**
 * Availability report returned by [CapabilityRegistry.checkAvailability].
 */
data class CapabilityAvailability(
    val capabilityId: String,
    val available: Boolean,
    val reasonCode: String? = null,
    val detail: String = ""
)

/**
 * Honest verification outcome for a capability attempt.
 * [status] is only [TaskState.COMPLETED] when an observable postcondition provides [evidence].
 */
data class CapabilityOutcome(
    val status: TaskState,
    val evidence: String? = null,
    val userMessage: String,
    val reasonCode: String? = null,
    val capabilityId: String? = null,
    val riskLevel: RiskLevel? = null,
    val confirmationPolicy: ConfirmationPolicy? = null
) {
    val isVerifiedCompleted: Boolean
        get() = status == TaskState.COMPLETED && !evidence.isNullOrBlank()
}
