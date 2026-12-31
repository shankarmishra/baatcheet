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
 * Pure Kotlin Siri-style wake-word matcher for "Hey Mitter" (Phase 1 software gate).
 * - Matches Latin & Devanagari STT variants ONLY at the start of an utterance to avoid
 *   accidental mid-sentence TV or casual conversation triggers.
 * - Strips the matched wake prefix so single-breath commands ("Hey Mitter, torch on karo")
 *   execute immediately.
 */
class WakeWordMatcher(
    val primaryWakePhrase: String = DEFAULT_WAKE_PHRASE
) {
    companion object {
        const val DEFAULT_WAKE_PHRASE = "Hey Mitter"

        private val GREETING_TOKENS = setOf(
            "hey", "he", "hay", "hi", "a", "eh", "ey",
            "हे", "है", "हाय", "ओए", "सुनो", "oye", "suno"
        )

        // Accepted natural phonetic spellings & Android STT mis-hearings for "Mitter".
        private val NAME_EXACT_VARIANTS = setOf(
            "mitter", "miter", "mitar", "mitra", "mitrr", "mithar", "meeter", "meter",
            "मिटर", "मितर", "मित्र", "मीटर", "मीतर", "मित्तर"
        )

        // Common single-token merges produced by speech recognizers (incl. real user voice captures like "emitra"!).
        private val MERGED_PHRASES = setOf(
            "heymitter", "heymiter", "heymitar", "heymitra", "hemiter", "heymeter",
            "emitra", "emitter", "emiter", "emitar", "imitter", "imitra", "amitra", "amitter",
            "हेमिटर", "हेमित्र", "हेमितर", "एमित्र", "इमित्र"
        )

        // Everyday words that look close under edit distance but must NOT trigger.
        private val HARD_NEGATIVES = setOf(
            "mister", "master", "mother", "matter", "better", "letter", "water",
            "bitter", "butter", "winter", "sister", "twitter", "brother", "filter",
            "mirror", "dinner", "winner", "inner", "mini", "mummy", "mera", "meri",
            "buddy", "bhai", "yaar", "dost"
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

        // 1) Check merged single-token forms ("heymitter")
        val firstNorm = normalizeToken(parts[0])
        if (firstNorm in MERGED_PHRASES) {
            val rest = parts.drop(1).joinToString(" ").replace(STRIP_LEADING_PUNCT, "").trim()
            return if (rest.isEmpty()) {
                WakeMatch.WakeOnly(parts[0])
            } else {
                WakeMatch.WakeWithCommand(parts[0], rest)
            }
        }

        // 2) Check 2-token wake phrase ("Hey Mitter", "हे मित्र", etc.)
        if (parts.size >= 2) {
            val w0 = normalizeToken(parts[0])
            val w1 = normalizeToken(parts[1])
            if (isGreetingToken(w0) && isMitterName(w1)) {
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

    private fun isMitterName(token: String): Boolean {
        if (token.isEmpty()) return false
        if (token in HARD_NEGATIVES) return false
        if (token in NAME_EXACT_VARIANTS) return true
        // Allow at most 1 edit distance for Latin STT quirks like "mittr" / "mittar".
        if (token.length in 5..7 && token.all { it in 'a'..'z' }) {
            return levenshtein(token, "mitter") <= 1 ||
                levenshtein(token, "mitar") <= 1 && token.startsWith("mit")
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
