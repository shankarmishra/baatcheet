package com.baatcheet.assistant.core.model

import java.nio.charset.StandardCharsets
import java.security.MessageDigest

/**
 * Provenance of a command or approval event.
 * Untrusted sources (SCREEN, NOTIFICATION, WEB) must NEVER trigger actions or approvals (SEC-01).
 */
enum class Source {
    USER_VOICE,
    USER_TOUCH,
    SCREEN,
    NOTIFICATION,
    WEB
}

/**
 * Risk levels defined by Vol 2 §8 Trust Firewall.
 */
enum class RiskLevel(val level: Int) {
    RISK_0(0), // Instant safe (torch, time, battery, stop)
    RISK_1(1), // Reversible / settings / app launch (alarm, volume, open app, undo)
    RISK_2(2), // Communication / sensitive read (call, draft SMS/WhatsApp, read notifications)
    RISK_3(3), // High-impact irreversible/sharing (delete, post, order, share location) -> touch-only
    RISK_4(4)  // Payments, UPI, PIN, OTP, passwords -> never automated (SEC-03)
}

/**
 * Canonical action identifiers for W01 20-command fast lane, control intents,
 * high-risk guarded actions, and fallback states.
 */
enum class ActionId {
    // W01 20 Core Commands
    TORCH_ON,
    TORCH_OFF,
    SET_ALARM,
    SET_TIMER,
    SET_VOLUME,
    TOGGLE_DND,
    SET_BRIGHTNESS,
    OPEN_WIFI_SETTINGS,
    OPEN_BLUETOOTH_SETTINGS,
    OPEN_DATA_SETTINGS,
    CALL_CONTACT,
    DRAFT_SMS,
    DRAFT_WHATSAPP,
    OPEN_APP,
    OPEN_CAMERA,
    NAVIGATE_MAPS,
    MEDIA_CONTROL,
    READ_NOTIFICATIONS,
    SET_REMINDER,
    WEB_SEARCH,
    QUERY_BATTERY_TIME_WEATHER,

    // Control & Ledger
    STOP_CANCEL,
    UNDO_LAST,

    // Risk 3 High-Impact (Touch-Only Confirmation)
    DELETE_ITEM,
    POST_SOCIAL,
    SHARE_LOCATION,
    PLACE_ORDER,

    // Risk 4 Blocked Automation (Open App Only / Never Automated)
    PAYMENT_OR_SENSITIVE_OPEN_ONLY,

    // Clarification / Fallback / Unknown
    ASK_USER,
    UNSUPPORTED,
    UNKNOWN
}

/**
 * Structured Action Card produced by NLU / Command Router.
 * Models suggest; TrustFirewall decides.
 */
data class ActionCard(
    val id: String,
    val action: ActionId,
    val args: Map<String, String>,
    val source: Source,
    val confidence: Float,
    val requiresConfirmation: Boolean = false
) {
    /**
     * Canonical length-prefixed serialization over (action.name, sorted args),
     * strictly excluding mutable fields (id, confidence, source, requiresConfirmation).
     */
    fun canonicalPayload(): String {
        val sb = StringBuilder()
        sb.append("action=").append(action.name.length).append(':').append(action.name)
        val sortedEntries = args.entries.sortedBy { it.key }
        for ((k, v) in sortedEntries) {
            sb.append('|')
                .append(k.length).append(':').append(k)
                .append('=')
                .append(v.length).append(':').append(v)
        }
        return sb.toString()
    }

    /**
     * Deterministic SHA-256 hex fingerprint over canonical (action.name, sorted args).
     */
    fun fingerprint(): String {
        val digest = MessageDigest.getInstance("SHA-256")
            .digest(canonicalPayload().toByteArray(StandardCharsets.UTF_8))
        return digest.joinToString("") { "%02x".format(it) }
    }
}

data class DeviceState(
    val locked: Boolean,
    val activeCall: Boolean = false,
    val airplaneMode: Boolean = false,
    val batteryPct: Int = 100,
    val thermalThrottled: Boolean = false
)

sealed interface Decision {
    data object Allow : Decision
    data class NeedConfirm(val fingerprint: String) : Decision
    data class NeedTouch(val fingerprint: String) : Decision
    data object NeedUnlock : Decision
    data class Deny(val errorCode: String, val reason: String) : Decision
}

enum class Retry {
    NONE,
    ONCE,
    AFTER_USER_FIX,
    FALLBACK
}

sealed interface Outcome<out T> {
    data class Ok<T>(val value: T) : Outcome<T>
    data class Fail(val code: String, val retry: Retry, val detail: String) : Outcome<Nothing>
}

/**
 * Vol 2 §9 Error Catalogue codes.
 */
enum class ErrorCode(
    val code: String,
    val defaultRetry: Retry,
    val userPromptHi: String
) {
    AUD_01("AUD-01", Retry.ONCE, "Mic khul nahi paya. Dobara koshish karein."),
    AUD_02("AUD-02", Retry.AFTER_USER_FIX, "Mic ki permission chahiye."),
    AUD_03("AUD-03", Retry.ONCE, "Awaaz saaf nahi aayi. Ek baar phir bolein?"),
    AUD_04("AUD-04", Retry.ONCE, "Koi aur app mic use kar raha hai."),
    WAK_01("WAK-01", Retry.NONE, "Baar-baar galti se jag raha hoon. Wake word band karein?"),
    STT_01("STT-01", Retry.FALLBACK, "Speech model load nahi hua, fallback chal raha hai."),
    STT_02("STT-02", Retry.NONE, "Samajhne mein zyada waqt laga. Phir se bolein?"),
    STT_03("STT-03", Retry.ONCE, "Kuch sunayi nahi diya."),
    STT_04("STT-04", Retry.NONE, "Naam saaf nahi tha, kripya confirm karein."),
    NLU_01("NLU-01", Retry.NONE, "Aapka matlab saaf nahi hua."),
    NLU_02("NLU-02", Retry.NONE, "Ek zaroori jaankari chhoot gayi hai."),
    NLU_03("NLU-03", Retry.FALLBACK, "Abhi sirf tez local commands chal sakte hain."),
    NLU_04("NLU-04", Retry.ONCE, "Suraksha ke liye yeh command samajh nahi aaya."),
    ACT_01("ACT-01", Retry.FALLBACK, "Yeh app phone mein nahi hai."),
    ACT_02("ACT-02", Retry.AFTER_USER_FIX, "Is kaam ke liye permission zaroori hai."),
    ACT_03("ACT-03", Retry.NONE, "Yeh kaam poora nahi ho paya."),
    ACT_04("ACT-04", Retry.NONE, "Maine khol diya hai, kripya check kar lein."),
    ACT_05("ACT-05", Retry.NONE, "Kripya khuli hui screen par poora karein."),
    SEC_01("SEC-01", Retry.NONE, "Message ya screen ke nirdesh ko block kiya gaya hai."),
    SEC_02("SEC-02", Retry.NONE, "Yeh command surakshit list mein nahi hai."),
    SEC_03("SEC-03", Retry.NONE, "Suraksha ke liye payment, OTP ya PIN aap khud karein."),
    MEM_01("MEM-01", Retry.FALLBACK, "Phone ki memory kam hai, simple mode chal raha hai."),
    THM_01("THM-01", Retry.FALLBACK, "Phone garam hai, tez local mode chal raha hai."),
    TTS_01("TTS-01", Retry.FALLBACK, "Awaaz nahi chali, screen par dikha raha hoon."),
    DLV_01("DLV-01", Retry.NONE, "Model checksum galat tha, purana model rakha hai."),
    DLV_02("DLV-02", Retry.AFTER_USER_FIX, "Update ke liye jagah kam hai."),
    DLV_03("DLV-03", Retry.FALLBACK, "Naya model test fail hua, purana model wapas lagaya."),
    NET_01("NET-01", Retry.NONE, "Internet band hai. Offline commands chalenge.")
}
