package com.baatcheet.assistant.capabilities

/**
 * Explicit task lifecycle states aligned with Playbook §7.
 * Every execution must pass through [VERIFYING] before reaching [COMPLETED].
 */
enum class TaskState {
    NEW,
    UNDERSTANDING,
    CLARIFICATION,
    PLANNING,
    PERMISSION_CHECK,
    EXECUTING,
    VERIFYING,
    COMPLETED,
    PARTIAL,
    NEEDS_USER,
    FAILED,
    UNSUPPORTED,
    CANCELLED;

    val isTerminal: Boolean
        get() = this == COMPLETED || this == FAILED || this == UNSUPPORTED || this == CANCELLED
}

/**
 * Allowed lifecycle transitions. Prevents skipping verification
 * (e.g. EXECUTING -> COMPLETED is rejected) or reviving terminal tasks.
 */
object TaskStateTransitions {
    val VALID_TRANSITIONS: Map<TaskState, Set<TaskState>> = mapOf(
        TaskState.NEW to setOf(
            TaskState.UNDERSTANDING,
            TaskState.FAILED,
            TaskState.CANCELLED
        ),
        TaskState.UNDERSTANDING to setOf(
            TaskState.CLARIFICATION,
            TaskState.PLANNING,
            TaskState.UNSUPPORTED,
            TaskState.FAILED,
            TaskState.CANCELLED
        ),
        TaskState.CLARIFICATION to setOf(
            TaskState.UNDERSTANDING,
            TaskState.PLANNING,
            TaskState.FAILED,
            TaskState.CANCELLED
        ),
        TaskState.PLANNING to setOf(
            TaskState.PERMISSION_CHECK,
            TaskState.CLARIFICATION,
            TaskState.UNSUPPORTED,
            TaskState.FAILED,
            TaskState.CANCELLED
        ),
        TaskState.PERMISSION_CHECK to setOf(
            TaskState.EXECUTING,
            TaskState.NEEDS_USER,
            TaskState.FAILED,
            TaskState.UNSUPPORTED,
            TaskState.CANCELLED
        ),
        TaskState.EXECUTING to setOf(
            TaskState.VERIFYING,
            TaskState.FAILED,
            TaskState.CANCELLED
        ),
        TaskState.VERIFYING to setOf(
            TaskState.COMPLETED,
            TaskState.PARTIAL,
            TaskState.NEEDS_USER,
            TaskState.PLANNING,
            TaskState.FAILED,
            TaskState.CANCELLED
        ),
        TaskState.NEEDS_USER to setOf(
            TaskState.UNDERSTANDING,
            TaskState.PLANNING,
            TaskState.PERMISSION_CHECK,
            TaskState.VERIFYING,
            TaskState.FAILED,
            TaskState.CANCELLED
        ),
        TaskState.PARTIAL to setOf(
            TaskState.PLANNING,
            TaskState.NEEDS_USER,
            TaskState.FAILED,
            TaskState.CANCELLED
        ),
        TaskState.COMPLETED to emptySet(),
        TaskState.FAILED to emptySet(),
        TaskState.UNSUPPORTED to emptySet(),
        TaskState.CANCELLED to emptySet()
    )

    fun canTransition(from: TaskState, to: TaskState): Boolean =
        to in (VALID_TRANSITIONS[from] ?: emptySet())
}

/**
 * Top-level helper for checking whether a task lifecycle transition is permitted.
 */
fun canTransition(from: TaskState, to: TaskState): Boolean =
    TaskStateTransitions.canTransition(from, to)

/**
 * Immutable snapshot of an assistant task across planning, permission checks,
 * execution, observation, and honest verification (Playbook §7).
 */
data class TaskRecord(
    val taskId: String,
    val userGoal: String,
    val language: String = "en",
    val state: TaskState = TaskState.NEW,
    val entities: Map<String, String> = emptyMap(),
    val constraints: List<String> = emptyList(),
    val contextRefs: List<String> = emptyList(),
    val steps: List<String> = emptyList(),
    val currentStepIndex: Int = 0,
    val capabilityId: String? = null,
    val requiredPermissions: List<String> = emptyList(),
    val riskLevel: RiskLevel? = null,
    val expectedPostconditions: List<String> = emptyList(),
    val observedResults: List<String> = emptyList(),
    val retryCount: Int = 0,
    val createdAtMs: Long = 0L,
    val updatedAtMs: Long = createdAtMs,
    val userMessage: String? = null,
    val reasonCode: String? = null
) {
    /**
     * Returns a new [TaskRecord] moved to [nextState], failing fast on invalid jumps.
     */
    fun transitionTo(
        nextState: TaskState,
        updatedAtMs: Long,
        userMessage: String? = this.userMessage,
        reasonCode: String? = this.reasonCode,
        observedEvidence: String? = null
    ): TaskRecord {
        require(canTransition(state, nextState)) {
            "Invalid task state transition: $state -> $nextState for task '$taskId'"
        }
        val nextObserved = if (!observedEvidence.isNullOrBlank()) {
            observedResults + observedEvidence.trim()
        } else {
            observedResults
        }
        return copy(
            state = nextState,
            updatedAtMs = updatedAtMs,
            userMessage = userMessage,
            reasonCode = reasonCode,
            observedResults = nextObserved
        )
    }

    /**
     * Applies a verified [CapabilityOutcome] from [TaskState.VERIFYING] (or [TaskState.PERMISSION_CHECK]
     * / [TaskState.NEEDS_USER] when allowed by [TaskStateTransitions]).
     */
    fun applyOutcome(outcome: CapabilityOutcome, updatedAtMs: Long): TaskRecord =
        transitionTo(
            nextState = outcome.status,
            updatedAtMs = updatedAtMs,
            userMessage = outcome.userMessage,
            reasonCode = outcome.reasonCode,
            observedEvidence = outcome.evidence
        )
}
