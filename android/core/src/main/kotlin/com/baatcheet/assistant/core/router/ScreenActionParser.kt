package com.baatcheet.assistant.core.router

/**
 * Safe, zero-hardcode parser for Voice-Access-style on-screen commands:
 *  - "click 7", "press 4", "tap Call", "7 dabao", "4 click karo", "बटन 7 दबाओ"
 *  - "scroll down", "scroll up", "neeche scroll karo", "upar scroll karo"
 *  - "go back", "back", "peeche jao", "home", "recent apps"
 *  - "type hello world", "likho namaste"
 *
 * Hard-blocks sensitive / destructive UI labels (`pay`, `upi`, `otp`, `pin`,
 * `cvv`, `transfer`, `delete`, `uninstall`, `factory reset`).
 */
sealed interface ScreenAction {
    data class Click(val targetLabel: String) : ScreenAction
    data class Scroll(val forward: Boolean) : ScreenAction
    data class GlobalNav(val kind: NavKind) : ScreenAction
    data class TypeText(val text: String) : ScreenAction
    data class Blocked(val reason: String, val targetLabel: String) : ScreenAction
}

enum class NavKind { BACK, HOME, RECENTS }

object ScreenActionParser {

    private val BLOCKED_TARGET_RE = Regex(
        """\b(?:pay|payment|send\s+money|transfer|upi|otp|pin|mpin|cvv|password|passcode|delete|uninstall|factory\s+reset|wipe|format|confirm\s+payment|approve\s+payment)\b|पेमेंट|भुगतान|ओटीपी|पिन|डिलीट|अनइंस्टॉल|रीसेट|ट्रांसफर""",
        RegexOption.IGNORE_CASE
    )

    private val CLICK_EN_RE = Regex(
        """^\s*(?:click|press|tap|hit|push|select)\s+(?:(?:on|the|button|number|digit|key)\s+)*(.+?)\s*[.!?।]*\s*$""",
        RegexOption.IGNORE_CASE
    )
    private val CLICK_HI_RE = Regex(
        """^\s*(?:बटन\s+|नंबर\s+)?(.+?)\s+(?:dabao|daba|daba\s*do|click\s*karo|click\s*kardo|tap\s*karo|press\s*karo|दबाओ|दबा|दबा\s*दो|क्लिक\s*करो|टैप\s*करो|प्रेस\s*करो)\s*[.!?।]*\s*$""",
        RegexOption.IGNORE_CASE
    )

    private val SCROLL_DOWN_RE = Regex(
        """^\s*(?:scroll\s+down|page\s+down|neeche\s+scroll(?:\s+karo)?|niche\s+scroll(?:\s+karo)?|नीचे\s*स्क्रॉल(?:\s*करो)?)\s*[.!?।]*\s*$""",
        RegexOption.IGNORE_CASE
    )
    private val SCROLL_UP_RE = Regex(
        """^\s*(?:scroll\s+up|page\s+up|upar\s+scroll(?:\s+karo)?|oopar\s+scroll(?:\s+karo)?|ऊपर\s*स्क्रॉल(?:\s*करो)?)\s*[.!?।]*\s*$""",
        RegexOption.IGNORE_CASE
    )

    private val BACK_RE = Regex(
        """^\s*(?:go\s+back|back|peeche\s+jao|piche\s+jao|पीछे\s*जाओ|बैक)\s*[.!?।]*\s*$""",
        RegexOption.IGNORE_CASE
    )
    private val HOME_RE = Regex(
        """^\s*(?:go\s+home|home\s+screen|होम\s*स्क्रीन|होम\s*जाओ)\s*[.!?।]*\s*$""",
        RegexOption.IGNORE_CASE
    )
    private val RECENTS_RE = Regex(
        """^\s*(?:recent\s+apps|recents|show\s+recents|रीसेंट\s*ऐप)\s*[.!?।]*\s*$""",
        RegexOption.IGNORE_CASE
    )

    private val TYPE_RE = Regex(
        """^\s*(?:type|enter|likho|लिखो|टाइप\s*करो)\s+(.+?)\s*$""",
        RegexOption.IGNORE_CASE
    )

    private val SPOKEN_SINGLE_DIGIT = mapOf(
        "zero" to "0", "oh" to "0", "one" to "1", "two" to "2", "three" to "3",
        "four" to "4", "five" to "5", "six" to "6", "seven" to "7", "eight" to "8", "nine" to "9",
        "ek" to "1", "do" to "2", "teen" to "3", "char" to "4", "chaar" to "4",
        "paanch" to "5", "panch" to "5", "chhe" to "6", "saat" to "7", "aath" to "8", "nau" to "9",
        "शून्य" to "0", "जीरो" to "0", "एक" to "1", "दो" to "2", "तीन" to "3",
        "चार" to "4", "पांच" to "5", "पाँच" to "5", "छह" to "6", "सात" to "7", "आठ" to "8", "नौ" to "9",
        "star" to "*", "hash" to "#"
    )

    private fun normalizeTarget(raw: String): String {
        val trimmed = raw.trim().trim('"', '\'', '“', '”')
        if (trimmed.isEmpty()) return ""
        val low = trimmed.lowercase()
        return SPOKEN_SINGLE_DIGIT[low] ?: SPOKEN_SINGLE_DIGIT[trimmed] ?: trimmed
    }

    fun isBlockedLabel(label: String): Boolean = BLOCKED_TARGET_RE.containsMatchIn(label)

    fun parse(rawInput: String): ScreenAction? {
        val clean = rawInput.trim()
        if (clean.isEmpty()) return null

        if (SCROLL_DOWN_RE.matches(clean)) return ScreenAction.Scroll(forward = true)
        if (SCROLL_UP_RE.matches(clean)) return ScreenAction.Scroll(forward = false)
        if (BACK_RE.matches(clean)) return ScreenAction.GlobalNav(NavKind.BACK)
        if (HOME_RE.matches(clean)) return ScreenAction.GlobalNav(NavKind.HOME)
        if (RECENTS_RE.matches(clean)) return ScreenAction.GlobalNav(NavKind.RECENTS)

        TYPE_RE.matchEntire(clean)?.let { m ->
            val payload = m.groupValues[1].trim()
            if (payload.isEmpty()) return null
            if (isBlockedLabel(payload)) return ScreenAction.Blocked("sensitive_text_blocked", payload)
            return ScreenAction.TypeText(payload)
        }

        val clickMatch = CLICK_EN_RE.matchEntire(clean) ?: CLICK_HI_RE.matchEntire(clean)
        if (clickMatch != null) {
            val rawTarget = clickMatch.groupValues[1].trim()
            val normalized = normalizeTarget(rawTarget)
            if (normalized.isEmpty()) return null
            if (isBlockedLabel(rawTarget) || isBlockedLabel(normalized)) {
                return ScreenAction.Blocked("sensitive_button_blocked", rawTarget)
            }
            // Guard against colliding with "press volume" / "click photo"
            val low = rawTarget.lowercase()
            if (low == "photo" || low == "a photo" || low == "selfie" || low == "picture") {
                return null
            }
            return ScreenAction.Click(normalized)
        }
        return null
    }
}
