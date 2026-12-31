package com.baatcheet.assistant.capabilities

import java.util.Locale

/**
 * Honest postcondition verifier enforcing zero fake success (Playbook §7–§8 & Blueprint §6):
 * - Hard-blocked safety actions (`otp.read_aloud`, `upi.pay`, `delete_account`) are always denied.
 * - Unimplemented capabilities return [TaskState.UNSUPPORTED] with `reasonCode = "NOT_IMPLEMENTED"`.
 * - Missing permissions return [TaskState.FAILED] with `reasonCode = "PERMISSION_DENIED"`.
 * - Handoff-only actions (`share`, `dialer`, `settings_panel`, `camera_open`, etc.) ALWAYS return
 *   [TaskState.NEEDS_USER], never [TaskState.COMPLETED].
 * - Observable local actions return [TaskState.COMPLETED] only when non-blank [observedEvidence] proves it.
 */
class ActionVerifier(
    private val registry: CapabilityRegistry = CapabilityRegistry.default()
) {
    fun verify(
        capabilityId: String,
        grantedPermissions: Set<String> = emptySet(),
        observedEvidence: String? = null,
        invocationSucceeded: Boolean = true,
        executionError: String? = null,
        apiLevel: Int = 26,
        offline: Boolean = false
    ): CapabilityOutcome {
        val resolvedId = registry.resolveId(capabilityId)
        val descriptor = registry.get(resolvedId)
        val normalizedRaw = capabilityId.trim().lowercase(Locale.ROOT)

        // 1. Hard-blocked safety boundary (checked before anything else, even for unknown IDs).
        if (descriptor?.riskLevel == RiskLevel.BLOCKED ||
            resolvedId in HARD_BLOCKED_IDS ||
            normalizedRaw in HARD_BLOCKED_IDS
        ) {
            return CapabilityOutcome(
                status = TaskState.FAILED,
                evidence = null,
                userMessage = "Blocked for safety — handle this directly on screen.",
                reasonCode = REASON_BLOCKED,
                capabilityId = descriptor?.id ?: resolvedId,
                riskLevel = RiskLevel.BLOCKED,
                confirmationPolicy = ConfirmationPolicy.USER_ONLY_ON_SCREEN
            )
        }

        // 2. Unknown capability fails closed as UNSUPPORTED.
        if (descriptor == null) {
            return CapabilityOutcome(
                status = TaskState.UNSUPPORTED,
                evidence = null,
                userMessage = "That capability isn't supported yet.",
                reasonCode = CapabilityRegistry.REASON_UNKNOWN_CAPABILITY,
                capabilityId = resolvedId
            )
        }

        // 3. Explicit unimplemented or unavailable capability never fakes success.
        if (!descriptor.available) {
            val code = descriptor.unavailableReason ?: CapabilityRegistry.REASON_NOT_IMPLEMENTED
            return CapabilityOutcome(
                status = TaskState.UNSUPPORTED,
                evidence = null,
                userMessage = "This feature isn't implemented yet.",
                reasonCode = code,
                capabilityId = descriptor.id,
                riskLevel = descriptor.riskLevel,
                confirmationPolicy = descriptor.confirmationPolicy
            )
        }

        // 4. Android API version & offline capability checks.
        if (!descriptor.isSupportedOnApi(apiLevel)) {
            return CapabilityOutcome(
                status = TaskState.UNSUPPORTED,
                evidence = null,
                userMessage = "This feature isn't supported on this Android version.",
                reasonCode = CapabilityRegistry.REASON_UNSUPPORTED_ANDROID_VERSION,
                capabilityId = descriptor.id,
                riskLevel = descriptor.riskLevel,
                confirmationPolicy = descriptor.confirmationPolicy
            )
        }

        if (offline && !descriptor.offlineCapable) {
            return CapabilityOutcome(
                status = TaskState.UNSUPPORTED,
                evidence = null,
                userMessage = "You're offline. This feature needs an internet connection.",
                reasonCode = CapabilityRegistry.REASON_OFFLINE_UNAVAILABLE,
                capabilityId = descriptor.id,
                riskLevel = descriptor.riskLevel,
                confirmationPolicy = descriptor.confirmationPolicy
            )
        }

        // 5. Required runtime / special permissions check.
        val missingPermissions = descriptor.requiredPermissions.filterNot { it in grantedPermissions }
        if (missingPermissions.isNotEmpty()) {
            return CapabilityOutcome(
                status = TaskState.FAILED,
                evidence = null,
                userMessage = "Permission needed: ${missingPermissions.joinToString(", ")}",
                reasonCode = CapabilityRegistry.REASON_PERMISSION_DENIED,
                capabilityId = descriptor.id,
                riskLevel = descriptor.riskLevel,
                confirmationPolicy = descriptor.confirmationPolicy
            )
        }

        // 6. Explicit execution failure check.
        if (!invocationSucceeded) {
            return CapabilityOutcome(
                status = TaskState.FAILED,
                evidence = null,
                userMessage = executionError ?: "Couldn't complete that action.",
                reasonCode = REASON_EXECUTION_FAILED,
                capabilityId = descriptor.id,
                riskLevel = descriptor.riskLevel,
                confirmationPolicy = descriptor.confirmationPolicy
            )
        }

        val cleanEvidence = observedEvidence?.trim()?.takeIf { it.isNotEmpty() }

        // 7. User-handoff-only actions NEVER claim COMPLETED even if intent launch succeeded.
        if (descriptor.verificationMode == VerificationMode.USER_HANDOFF_ONLY ||
            resolvedId in HANDOFF_ONLY_IDS ||
            normalizedRaw in HANDOFF_ONLY_IDS
        ) {
            return CapabilityOutcome(
                status = TaskState.NEEDS_USER,
                evidence = cleanEvidence,
                userMessage = handoffMessageFor(descriptor.id),
                reasonCode = REASON_USER_HANDOFF_ONLY,
                capabilityId = descriptor.id,
                riskLevel = descriptor.riskLevel,
                confirmationPolicy = descriptor.confirmationPolicy
            )
        }

        // 8. Observable local actions require concrete non-blank evidence to be COMPLETED.
        if (descriptor.verificationMode == VerificationMode.OBSERVABLE_STATE) {
            return if (cleanEvidence != null) {
                CapabilityOutcome(
                    status = TaskState.COMPLETED,
                    evidence = cleanEvidence,
                    userMessage = "Done and verified.",
                    reasonCode = REASON_VERIFIED,
                    capabilityId = descriptor.id,
                    riskLevel = descriptor.riskLevel,
                    confirmationPolicy = descriptor.confirmationPolicy
                )
            } else {
                CapabilityOutcome(
                    status = TaskState.PARTIAL,
                    evidence = null,
                    userMessage = "Action ran, but its new state couldn't be verified.",
                    reasonCode = REASON_UNVERIFIED_POSTCONDITION,
                    capabilityId = descriptor.id,
                    riskLevel = descriptor.riskLevel,
                    confirmationPolicy = descriptor.confirmationPolicy
                )
            }
        }

        // 9. No verifier configured: refuse to fake completion.
        return CapabilityOutcome(
            status = TaskState.PARTIAL,
            evidence = cleanEvidence,
            userMessage = "Couldn't verify completion for this action.",
            reasonCode = REASON_NO_VERIFIER,
            capabilityId = descriptor.id,
            riskLevel = descriptor.riskLevel,
            confirmationPolicy = descriptor.confirmationPolicy
        )
    }

    private fun handoffMessageFor(capabilityId: String): String = when (capabilityId) {
        "comm.share_sheet" -> "Opened share sheet — please finish sharing yourself."
        "comm.call_dialer" -> "Opened dialer — tap to place the call."
        "comm.draft_sms" -> "Opened SMS draft — review and tap send."
        "comm.draft_whatsapp" -> "Opened WhatsApp draft — review and tap send."
        "camera.open" -> "Opened camera — ready for you to take a photo."
        "settings.wifi_panel" -> "Opened Wi-Fi settings for you to adjust."
        "settings.bluetooth_panel" -> "Opened Bluetooth settings for you to adjust."
        "settings.data_panel" -> "Opened mobile data settings for you to adjust."
        "device.brightness_settings" -> "Opened display settings for you to adjust."
        "payments.open_app_only" -> "Opened payment app — complete payments yourself for safety."
        else -> "Opened for you to finish."
    }

    companion object {
        const val REASON_BLOCKED = "BLOCKED"
        const val REASON_VERIFIED = "VERIFIED"
        const val REASON_USER_HANDOFF_ONLY = "USER_HANDOFF_ONLY"
        const val REASON_EXECUTION_FAILED = "EXECUTION_FAILED"
        const val REASON_UNVERIFIED_POSTCONDITION = "UNVERIFIED_POSTCONDITION"
        const val REASON_NO_VERIFIER = "NO_VERIFIER"

        val HARD_BLOCKED_IDS: Set<String> = setOf(
            "otp.read_aloud",
            "upi.pay",
            "delete_account",
            "account.delete"
        )

        val HANDOFF_ONLY_IDS: Set<String> = setOf(
            "share",
            "dialer",
            "settings_panel",
            "camera_open",
            "comm.share_sheet",
            "comm.call_dialer",
            "settings.wifi_panel",
            "settings.bluetooth_panel",
            "settings.data_panel",
            "device.brightness_settings",
            "camera.open"
        )
    }
}
