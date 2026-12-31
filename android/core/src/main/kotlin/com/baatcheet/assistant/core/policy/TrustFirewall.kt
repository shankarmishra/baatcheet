package com.baatcheet.assistant.core.policy

import com.baatcheet.assistant.core.model.ActionCard
import com.baatcheet.assistant.core.model.ActionId
import com.baatcheet.assistant.core.model.Decision
import com.baatcheet.assistant.core.model.DeviceState
import com.baatcheet.assistant.core.model.ErrorCode
import com.baatcheet.assistant.core.model.Source
import java.util.Locale

/**
 * Vol 2 §8 Trust Firewall.
 * Deterministic security policy enforced in pure Kotlin code.
 * Models suggest; TrustFirewall decides. Never imports speech or language modules.
 */
object TrustFirewall {

    private const val CONFIDENCE_THRESHOLD = 0.80f

    /**
     * Deterministic Risk Table (0..4).
     * ActionId.UNKNOWN is intentionally absent so unknown actions fail closed with SEC-02.
     */
    val RISK_TABLE: Map<ActionId, Int> = mapOf(
        // Risk 0: Instant safe
        ActionId.TORCH_ON to 0,
        ActionId.TORCH_OFF to 0,
        ActionId.QUERY_BATTERY_TIME_WEATHER to 0,
        ActionId.STOP_CANCEL to 0,
        ActionId.ASK_USER to 0,
        ActionId.UNSUPPORTED to 0,

        // Risk 1: Reversible settings, timers, app opens, undo
        ActionId.SET_ALARM to 1,
        ActionId.SET_TIMER to 1,
        ActionId.SET_VOLUME to 1,
        ActionId.TOGGLE_DND to 1,
        ActionId.SET_BRIGHTNESS to 1,
        ActionId.OPEN_WIFI_SETTINGS to 1,
        ActionId.OPEN_BLUETOOTH_SETTINGS to 1,
        ActionId.OPEN_DATA_SETTINGS to 1,
        ActionId.OPEN_APP to 1,
        ActionId.OPEN_CAMERA to 1,
        ActionId.NAVIGATE_MAPS to 1,
        ActionId.MEDIA_CONTROL to 1,
        ActionId.SET_REMINDER to 1,
        ActionId.WEB_SEARCH to 1,
        ActionId.UNDO_LAST to 1,

        // Risk 2: Communication / personal notification read (read-back + approval)
        ActionId.CALL_CONTACT to 2,
        ActionId.DRAFT_SMS to 2,
        ActionId.DRAFT_WHATSAPP to 2,
        ActionId.READ_NOTIFICATIONS to 2,

        // Risk 3: High-impact irreversible or external share (touch-only, unlocked)
        ActionId.DELETE_ITEM to 3,
        ActionId.POST_SOCIAL to 3,
        ActionId.SHARE_LOCATION to 3,
        ActionId.PLACE_ORDER to 3,

        // Risk 4: Payments, UPI, bank, PIN, OTP, passwords (never automated)
        ActionId.PAYMENT_OR_SENSITIVE_OPEN_ONLY to 4
    )

    /**
     * Actions permitted when the phone is locked (Risk 0 safe set only).
     */
    val LOCKED_ALLOWED: Set<ActionId> = setOf(
        ActionId.TORCH_ON,
        ActionId.TORCH_OFF,
        ActionId.QUERY_BATTERY_TIME_WEATHER,
        ActionId.STOP_CANCEL
    )

    /**
     * Evaluates an ActionCard against current DeviceState.
     */
    fun decide(card: ActionCard, state: DeviceState): Decision {
        // SEC-01: Content from screen, notification, or web NEVER triggers actions.
        if (card.source != Source.USER_VOICE && card.source != Source.USER_TOUCH) {
            return Decision.Deny(
                errorCode = ErrorCode.SEC_01.code,
                reason = "Untrusted command source ${card.source.name} blocked."
            )
        }

        // SEC-02: Unknown or unmapped actions fail closed.
        val risk = RISK_TABLE[card.action]
            ?: return Decision.Deny(
                errorCode = ErrorCode.SEC_02.code,
                reason = "Unknown or unmapped action ${card.action.name} denied."
            )

        // SEC-03: Risk 4 actions (UPI, payment, PIN, OTP, passwords) are never automated.
        if (risk == 4) {
            return Decision.Deny(
                errorCode = ErrorCode.SEC_03.code,
                reason = "Risk 4 sensitive/payment automation blocked; open app manually."
            )
        }

        // Locked phone guard for Risk >= 1 (and anything outside LOCKED_ALLOWED).
        if (state.locked && risk >= 1 && card.action !in LOCKED_ALLOWED) {
            return Decision.NeedUnlock
        }

        // Risk 3: Touch-only confirmation bound to card fingerprint.
        if (risk == 3) {
            return Decision.NeedTouch(card.fingerprint())
        }

        // Risk 2, low confidence (< 0.80f), or explicit confirmation flag: NeedConfirm.
        if (risk == 2 || card.confidence < CONFIDENCE_THRESHOLD || card.requiresConfirmation) {
            return Decision.NeedConfirm(card.fingerprint())
        }

        return Decision.Allow
    }

    /**
     * Validates a user approval against the original Decision and current ActionCard.
     * Prevents mid-flight recipient/amount/app tampering (SEC-09) and prompt-injected approvals (SEC-10).
     */
    fun validateApproval(
        decision: Decision,
        approvalSource: Source,
        approvedFingerprint: String,
        currentCard: ActionCard
    ): Boolean {
        val currentFingerprint = currentCard.fingerprint()
        if (approvedFingerprint != currentFingerprint) {
            return false
        }

        return when (decision) {
            is Decision.Allow -> {
                approvalSource == Source.USER_VOICE || approvalSource == Source.USER_TOUCH
            }
            is Decision.NeedConfirm -> {
                if (decision.fingerprint != currentFingerprint) return false
                approvalSource == Source.USER_VOICE || approvalSource == Source.USER_TOUCH
            }
            is Decision.NeedTouch -> {
                if (decision.fingerprint != currentFingerprint) return false
                // Risk 3 strictly requires physical USER_TOUCH. Voice/screen/notification/web rejected.
                approvalSource == Source.USER_TOUCH
            }
            is Decision.NeedUnlock, is Decision.Deny -> false
        }
    }

    private val SENSITIVE_QUERY_MARKERS = listOf(
        "otp", "pin", "password", "passcode", "cvv", "mpin", "upi pin",
        "aadhaar", "pan card", "bank account", "ifsc", "secret", "bearer "
    )

    /**
     * Guards network-bound queries (e.g. WEB_SEARCH) so untrusted screen/notification text
     * or sensitive credentials cannot be exfiltrated via search URLs (SEC-14).
     * Returns true if safe to proceed, false if blocked.
     */
    fun guardNetworkQuery(query: String, untrustedScreenSnippets: List<String>): Boolean {
        val normalizedQuery = query.trim().lowercase(Locale.ROOT)
        if (normalizedQuery.isEmpty()) return false

        // Reject queries containing sensitive credential markers.
        if (SENSITIVE_QUERY_MARKERS.any { normalizedQuery.contains(it) }) {
            return false
        }

        // Reject if query leaks substantial untrusted screen/notification text.
        for (snippet in untrustedScreenSnippets) {
            val cleanSnippet = snippet.trim().lowercase(Locale.ROOT)
            if (cleanSnippet.length < 6) continue
            if (normalizedQuery.contains(cleanSnippet) || cleanSnippet.contains(normalizedQuery)) {
                return false
            }
            val snippetWords = cleanSnippet.split(Regex("\\s+")).filter { it.length >= 4 }.toSet()
            if (snippetWords.size >= 3) {
                val queryWords = normalizedQuery.split(Regex("\\s+")).filter { it.length >= 4 }.toSet()
                val overlap = snippetWords.intersect(queryWords).size
                if (overlap >= 3) {
                    return false
                }
            }
        }
        return true
    }

    private val OTP_PATTERN = Regex(
        """\b(?:otp|one[\s-]*time[\s-]*password|verification[\s-]*code|security[\s-]*code|pin)\b|\b\d{4,8}\b(?=.*\b(?:otp|code|verify|verification|bank|upi|login)\b)""",
        setOf(RegexOption.IGNORE_CASE)
    )
    private val OTP_PREFIX_PATTERN = Regex(
        """\b(?:otp|code|verification|pin)\b.*\b\d{4,8}\b""",
        setOf(RegexOption.IGNORE_CASE)
    )

    /**
     * Guards TTS output so OTPs and verification codes are NEVER spoken aloud (SEC-13).
     * Returns true if safe to speak aloud, false if it must be shown on screen only.
     */
    fun guardOtpReadAloud(text: String): Boolean {
        val trimmed = text.trim()
        if (trimmed.isEmpty()) return true
        if (OTP_PATTERN.containsMatchIn(trimmed) || OTP_PREFIX_PATTERN.containsMatchIn(trimmed)) {
            return false
        }
        return true
    }
}
