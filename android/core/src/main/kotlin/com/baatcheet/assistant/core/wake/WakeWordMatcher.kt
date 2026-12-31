package com.baatcheet.assistant.core.wake

import kotlin.math.min

/**
 * Result of evaluating a leading utterance against the Baatcheet wake phrase.
 */
sealed interface WakeMatch {
    data object None : WakeMatch
    data class WakeOnly(val matchedPhrase: String) : WakeMatch
    data class WakeWithCommand(val matchedPhrase: String, val commandText: String) : WakeMatch
}

/**
 * Pure Kotlin Siri-style wake-word matcher for "Hey Avi" (3 syllables: Hey-A-vi).
 * - Matches Latin & Devanagari STT variants ONLY at the start of an utterance to avoid
 *   accidental mid-sentence TV or casual conversation triggers.
 * - Strips the matched wake prefix so single-breath commands ("Hey Avi, torch on karo")
 *   execute immediately.
 */
class WakeWordMatcher(
    val primaryWakePhrase: String = DEFAULT_WAKE_PHRASE
) {
    companion object {
        const val DEFAULT_WAKE_PHRASE = "Hey Avi"

        private val GREETING_TOKENS = setOf(
            "hey", "he", "hay", "hi", "a", "eh", "ey",
            "हे", "है", "हाय", "ओए", "सुनो", "oye", "suno"
        )

        // Accepted natural phonetic spellings & Android STT variants for "Avi".
        private val NAME_EXACT_VARIANTS = setOf(
            "avi", "avy", "avee", "ave", "abi", "avvi", "aavi", "avie",
            "एवी", "अवि", "ऐवी", "एवि", "अवी", "ऐवि"
        )

        // Common single-token merges produced by speech recognizers.
        private val MERGED_PHRASES = setOf(
            "heyavi", "heyavy", "heyavee", "heyabi", "heavi", "hiavi",
            "हेएवी", "हेअवि", "हेऐवी", "हैएवी", "एवी"
        )

        // Everyday words that look close under edit distance but must NOT trigger.
        private val HARD_NEGATIVES = setOf(
            "abhi", "heavy", "army", "baby", "ali", "ravi", "kavi", "siri",
            "amit", "aviator", "avoid", "any", "are", "all", "and", "app",
            "mister", "master", "mother", "matter", "better", "buddy", "bhai", "yaar", "dost"
        )

        private val STRIP_LEADING_PUNCT = Regex("^[\\s,.:;!?\"'“”‘’\\-–—]+")
        private val SPLIT_WS = Regex("\\s+")
        private val CLEAN_TOKEN_PUNCT = Regex("^[,.:;!?\"'“”‘’\\-–—]+|[,.:;!?\"'“”‘’\\-–—]+$")
    }

    fun match(rawText: String): WakeMatch {
        val trimmed = rawText.trim()
        if (trimmed.isEmpty()) return WakeMatch.None

        val parts = trimmed.split(SPLIT_WS).filter { it.isNotEmpty() }
        if (parts.isEmpty()) return WakeMatch.None

        // 1) Check merged single-token forms ("heyavi", "एवी")
        val firstNorm = normalizeToken(parts[0])
        if (firstNorm in MERGED_PHRASES) {
            val rest = parts.drop(1).joinToString(" ").replace(STRIP_LEADING_PUNCT, "").trim()
            return if (rest.isEmpty()) {
                WakeMatch.WakeOnly(parts[0])
            } else {
                WakeMatch.WakeWithCommand(parts[0], rest)
            }
        }

        // 2) Check 2-token wake phrase ("Hey Avi", "हे एवी", "हे अवि")
        if (parts.size >= 2) {
            val w0 = normalizeToken(parts[0])
            val w1 = normalizeToken(parts[1])
            if (isGreetingToken(w0) && isAviName(w1)) {
                val matched = "${parts[0]} ${parts[1]}".trimEnd(',', '.', '!', '?')
                val rest = parts.drop(2).joinToString(" ").replace(STRIP_LEADING_PUNCT, "").trim()
                return if (rest.isEmpty()) {
                    WakeMatch.WakeOnly(matched)
                } else {
                    WakeMatch.WakeWithCommand(matched, rest)
                }
            }
        }

        return WakeMatch.None
    }

    private fun isGreetingToken(token: String): Boolean {
        if (token.isEmpty()) return false
        return token in GREETING_TOKENS
    }

    private fun isAviName(token: String): Boolean {
        if (token.isEmpty()) return false
        if (token in HARD_NEGATIVES) return false
        if (token in NAME_EXACT_VARIANTS) return true
        if (token.length in 3..4 && token.all { it in 'a'..'z' }) {
            return token.startsWith("av") && levenshtein(token, "avi") <= 1
        }
        return false
    }

    private fun normalizeToken(raw: String): String {
        return raw.lowercase().replace(CLEAN_TOKEN_PUNCT, "").trim()
    }

    private fun levenshtein(a: String, b: String): Int {
        if (a == b) return 0
        if (a.isEmpty()) return b.length
        if (b.isEmpty()) return a.length
        val prev = IntArray(b.length + 1) { it }
        val curr = IntArray(b.length + 1)
        for (i in 1..a.length) {
            curr[0] = i
            for (j in 1..b.length) {
                val cost = if (a[i - 1] == b[j - 1]) 0 else 1
                curr[j] = min(
                    min(curr[j - 1] + 1, prev[j] + 1),
                    prev[j - 1] + cost
                )
            }
            for (j in 0..b.length) prev[j] = curr[j]
        }
        return prev[b.length]
    }
}
