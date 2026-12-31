package com.baatcheet.assistant.core.router

/**
 * Pure-Kotlin, zero-hardcode spoken phone number parser for Hindi Devanagari,
 * Hinglish, English, multipliers (double/triple), `+91`, and formatted digits.
 *
 * Returns `null` for non-phone units (timers, alarms, money) or < 3 digits.
 */
object SpokenDigitParser {

    private val NON_PHONE_UNITS = Regex(
        """\b(?:minute|minutes|min|sec|second|seconds|hour|hours|hr|baje|alarm|timer|rupaye|rupees|rs|inr|percent)\b|मिनट|सेकंड|बजे|अलार्म|टाइमर|रुपये|प्रतिशत""",
        RegexOption.IGNORE_CASE
    )

    private val RAW_DIGIT_SEQ = Regex("""(\+?\d[\d\s\-]{2,18}\d)""")

    private val SPOKEN_MAP: Map<String, String> = mapOf(
        // English
        "zero" to "0", "oh" to "0", "one" to "1", "two" to "2", "three" to "3",
        "four" to "4", "five" to "5", "six" to "6", "seven" to "7", "eight" to "8", "nine" to "9",
        // Hinglish
        "shunya" to "0", "sunya" to "0", "ek" to "1", "do" to "2", "teen" to "3", "tin" to "3",
        "char" to "4", "chaar" to "4", "panch" to "5", "paanch" to "5",
        "chhe" to "6", "che" to "6", "chhah" to "6", "saat" to "7", "sat" to "7",
        "aath" to "8", "ath" to "8", "nau" to "9", "no" to "9",
        // Hindi Devanagari
        "शून्य" to "0", "जीरो" to "0", "ज़ीरो" to "0", "एक" to "1", "दो" to "2", "तीन" to "3",
        "चार" to "4", "पांच" to "5", "पाँच" to "5", "छह" to "6", "छः" to "6", "छे" to "6",
        "सात" to "7", "आठ" to "8", "नौ" to "9"
    )

    private val MULTIPLIER_MAP: Map<String, Int> = mapOf(
        "double" to 2, "डबल" to 2,
        "triple" to 3, "ट्रिपल" to 3
    )

    private val TOKEN_RE = Regex("""[+\u0900-\u097FA-Za-z0-9]+""")

    fun parse(raw: String): String? {
        val clean = raw.trim()
        if (clean.isEmpty() || NON_PHONE_UNITS.containsMatchIn(clean)) return null

        // 1. Fast path for raw numeric sequences like "+91 98765-43210"
        val rawMatch = RAW_DIGIT_SEQ.find(clean)
        if (rawMatch != null) {
            val snippet = rawMatch.groupValues[1]
            val hasPlus = snippet.trimStart().startsWith("+")
            val digits = snippet.filter { it.isDigit() }
            if (digits.length in 3..15) {
                return if (hasPlus) "+$digits" else digits
            }
        }

        // 2. Spoken word sequence parser (HI / EN / Hinglish + double/triple)
        val out = StringBuilder()
        var hasPlus = false
        var pendingMult = 1

        for (match in TOKEN_RE.findAll(clean)) {
            val tok = match.value
            val low = tok.lowercase()

            if ((low == "plus" || tok == "प्लस") && out.isEmpty()) {
                hasPlus = true
                continue
            }
            val mult = MULTIPLIER_MAP[low] ?: MULTIPLIER_MAP[tok]
            if (mult != null) {
                pendingMult = mult
                continue
            }
            if (tok.all { it.isDigit() } && tok.length <= 15) {
                if (tok.length == 1 && pendingMult > 1) {
                    repeat(pendingMult) { out.append(tok) }
                } else {
                    out.append(tok)
                }
                pendingMult = 1
                continue
            }
            val mapped = SPOKEN_MAP[low] ?: SPOKEN_MAP[tok]
            if (mapped != null) {
                repeat(pendingMult) { out.append(mapped) }
                pendingMult = 1
            } else if (pendingMult > 1) {
                pendingMult = 1
            }
        }

        val digits = out.toString()
        if (digits.length !in 3..15) return null
        return if (hasPlus) "+$digits" else digits
    }
}
