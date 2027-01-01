package com.baatcheet.assistant.ocr

import java.util.Locale
import kotlin.math.abs

/**
 * On-device deterministic Indian receipt/bill verifier (port of `src/baatcheet_ocr/verifiers.py`).
 *
 * Non-destructive guarantees:
 *  - NEVER mutates `rawText` silently!
 *  - Validates 15-char Indian GSTIN format, Bill No, Date (DD/MM/YYYY), and
 *    `Subtotal + CGST + SGST == Total` (±₹1.00 rounding).
 *  - Detects PP-OCRv5 `₹ -> 7 / 2` leading-digit corruption using Indian GST slab scoring
 *    (2.5% / 6% / 9% / 14%) and marks `requiresUserReview = true`.
 */
object ReceiptVerifier {

    data class FieldCheck(
        val name: String,
        val status: String, // "pass" | "review" | "missing"
        val rawValue: String,
        val suggestedValue: String? = null,
        val reason: String = "",
    )

    data class VerificationReport(
        val checks: List<FieldCheck>,
        val mathStatus: String, // "pass" | "review" | "not_applicable"
        val rupeeConfusionSuspects: Int,
        val gstinStatus: String, // "pass" | "review" | "missing"
        val extractedKv: Map<String, String>,
        val requiresUserReview: Boolean,
    )

    private val GSTIN_VALID_RE = Regex("""\b(\d{2}[A-Z]{5}\d{4}[A-Z][A-Z0-9]Z[A-Z0-9])\b""")
    private val GSTIN_LINE_RE = Regex("""(?:GST(?:IN|M1|1N)?)\s*[:\-]?\s*([A-Z0-9]{10,18})""", RegexOption.IGNORE_CASE)
    private val MONEY_RE = Regex("""(₹\s*|Rs\.?\s*)?(\d{1,7}\.\d{2})\b""")
    private val DATE_RE = Regex("""\b(\d{2}[/\-]\d{2}[/\-]\d{4})\b""")
    private val BILL_NO_RE = Regex("""(?:Bill\s*No|Invoice|INV)\s*[:\-]?\s*([A-Z]{2,5}[\-\s]?\d{3,8})""", RegexOption.IGNORE_CASE)

    private val SUBTOTAL_KEYS = listOf("subtotal", "sub total", "sub-total", "उपयोग", "उप-योग", "कुल योग")
    private val CGST_KEYS = listOf("cgst")
    private val SGST_KEYS = listOf("sgst")
    private val TOTAL_KEYS = listOf("grand total", "total", "कुल राशि", "देय राशि", "net payable", "net total")
    private val GST_SLABS = listOf(0.025, 0.06, 0.09, 0.14, 0.015, 0.005)

    private fun extractAmounts(line: String): List<Pair<String, Double>> {
        return MONEY_RE.findAll(line).map { m ->
            val prefix = m.groupValues[1].trim()
            val numStr = m.groupValues[2]
            "${prefix}${numStr}" to (numStr.toDoubleOrNull() ?: 0.0)
        }.toList()
    }

    private fun stripCurrencyPrefix(raw: String): String {
        return raw.replace("₹", "").replace("Rs.", "").replace("Rs", "").trim()
    }

    private fun tryStripFakeRupeeDigit(rawNum: String): Double? {
        if (rawNum.length >= 5 && (rawNum[0] == '7' || rawNum[0] == '2') && rawNum[1].isDigit()) {
            val v = rawNum.substring(1).toDoubleOrNull()
            if (v != null && v > 0.0) return v
        }
        return null
    }

    private fun pickLineAmount(
        lines: List<String>,
        keys: List<String>,
        excludeKeys: List<String> = emptyList(),
    ): Pair<String, Double>? {
        for (i in lines.indices) {
            val low = lines[i].lowercase(Locale.ROOT)
            if (excludeKeys.any { it in low }) continue
            if (keys.any { it in low }) {
                var cands = extractAmounts(lines[i])
                if (cands.isEmpty() && i + 1 < lines.size) {
                    cands = extractAmounts(lines[i + 1])
                }
                if (cands.isNotEmpty()) return cands.last()
            }
        }
        return null
    }

    private fun fmtRupee(v: Double): String = String.format(Locale.US, "₹%.2f", v)

    fun verify(rawText: String): VerificationReport {
        val lines = rawText.lines().map { it.trim() }.filter { it.isNotEmpty() }
        val checks = mutableListOf<FieldCheck>()
        val kv = linkedMapOf<String, String>()
        var rupeeSuspects = 0
        var needsReview = false

        // 1. GSTIN validation
        val validMatch = GSTIN_VALID_RE.find(rawText.uppercase(Locale.ROOT))
        val gstinStatus: String
        if (validMatch != null) {
            val gst = validMatch.groupValues[1]
            kv["GSTIN"] = gst
            gstinStatus = "pass"
            checks += FieldCheck("GSTIN", "pass", gst, null, "Matches 15-char Indian GSTIN format.")
        } else {
            val near = GSTIN_LINE_RE.find(rawText)
            if (near != null) {
                val rawG = near.groupValues[1].uppercase(Locale.ROOT)
                kv["GSTIN"] = rawG
                gstinStatus = "review"
                needsReview = true
                checks += FieldCheck("GSTIN", "review", rawG, null, "Possible OCR confusion in GSTIN — verify visually.")
            } else {
                gstinStatus = "missing"
            }
        }

        // 2. Bill No & Date
        BILL_NO_RE.find(rawText)?.let {
            val bn = it.groupValues[1].trim()
            kv["Bill No"] = bn
            checks += FieldCheck("Bill No", "pass", bn, null, "Matched invoice/bill pattern.")
        }
        DATE_RE.find(rawText)?.let {
            val dt = it.groupValues[1]
            kv["Date"] = dt
            checks += FieldCheck("Date", "pass", dt, null, "Matched DD/MM/YYYY pattern.")
        }

        // 3. Bill math + Indian GST-slab ₹->7/2 confusion detector
        val sub = pickLineAmount(lines, SUBTOTAL_KEYS)
        val cgst = pickLineAmount(lines, CGST_KEYS)
        val sgst = pickLineAmount(lines, SGST_KEYS)
        val tot = pickLineAmount(lines, TOTAL_KEYS, excludeKeys = SUBTOTAL_KEYS)

        sub?.let { kv["Subtotal"] = it.first }
        cgst?.let { kv["CGST"] = it.first }
        sgst?.let { kv["SGST"] = it.first }
        tot?.let { kv["Total"] = it.first }

        var mathStatus = "not_applicable"
        if (sub != null && tot != null) {
            val subV = sub.second
            val totV = tot.second
            val cgstV = cgst?.second ?: 0.0
            val sgstV = sgst?.second ?: 0.0
            val arithOk = abs((subV + cgstV + sgstV) - totV) <= 1.0
            val subStrip = tryStripFakeRupeeDigit(stripCurrencyPrefix(sub.first))
            val totStrip = tryStripFakeRupeeDigit(stripCurrencyPrefix(tot.first))
            val cancelingRupeeSlabBug = arithOk &&
                subStrip != null && totStrip != null && cgstV > 0.0 &&
                GST_SLABS.none { abs((cgstV / subV) - it) <= 0.002 } &&
                GST_SLABS.any { abs((cgstV / subStrip) - it) <= 0.002 } &&
                abs((subStrip + cgstV + sgstV) - totStrip) <= 1.0
            if (arithOk && !cancelingRupeeSlabBug) {
                mathStatus = "pass"
                checks += FieldCheck(
                    "Bill Math",
                    "pass",
                    String.format(Locale.US, "%.2f+%.2f+%.2f=%.2f", subV, cgstV, sgstV, totV),
                    null,
                    "Arithmetic verified (±₹1).",
                )
            } else if (cancelingRupeeSlabBug) {
                rupeeSuspects += 1
                mathStatus = "review"
                needsReview = true
                checks += FieldCheck(
                    "Bill Math",
                    "review",
                    "${sub.first} / ${tot.first}",
                    "${fmtRupee(subStrip!!)} + ${fmtRupee(cgstV)} + ${fmtRupee(sgstV)} = ${fmtRupee(totStrip!!)}",
                    "GST slab mismatch indicates ₹→7/2 OCR confusion on Subtotal & Total!",
                )
            } else {
                val subCands = listOfNotNull(subV, tryStripFakeRupeeDigit(stripCurrencyPrefix(sub.first)))
                val totCands = listOfNotNull(totV, tryStripFakeRupeeDigit(stripCurrencyPrefix(tot.first)))
                val cgstCands = listOfNotNull(cgstV, cgst?.let { tryStripFakeRupeeDigit(stripCurrencyPrefix(it.first)) })
                val sgstCands = listOfNotNull(sgstV, sgst?.let { tryStripFakeRupeeDigit(stripCurrencyPrefix(it.first)) })

                var bestScore = Int.MIN_VALUE
                var bestFix: List<Double>? = null
                for (sc in subCands) {
                    for (cc in cgstCands) {
                        for (gc in sgstCands) {
                            for (tc in totCands) {
                                if (abs((sc + cc + gc) - tc) <= 1.0) {
                                    var score = 0
                                    if (sc != subV) score += 1
                                    if (tc != totV) score += 1
                                    if (cc != cgstV) score += 1
                                    if (gc != sgstV) score += 1
                                    if (sc > 0.0 && cc > 0.0) {
                                        val rate = cc / sc
                                        if (GST_SLABS.any { abs(rate - it) <= 0.002 }) score += 10
                                    }
                                    if (cc > 0.0 && gc > 0.0 && abs(cc - gc) <= 0.05) score += 4
                                    if (score > bestScore) {
                                        bestScore = score
                                        bestFix = listOf(sc, cc, gc, tc)
                                    }
                                }
                            }
                        }
                    }
                }
                mathStatus = "review"
                needsReview = true
                if (bestFix != null) {
                    rupeeSuspects += 1
                    val (sc, cc, gc, tc) = bestFix
                    checks += FieldCheck(
                        "Bill Math",
                        "review",
                        "${sub.first} / ${tot.first}",
                        "${fmtRupee(sc)} + ${fmtRupee(cc)} + ${fmtRupee(gc)} = ${fmtRupee(tc)}",
                        "Suspected ₹→7/2 OCR confusion — confirm highlighted amounts!",
                    )
                } else {
                    checks += FieldCheck(
                        "Bill Math",
                        "review",
                        "${sub.first} + ${cgst?.first ?: "0"} + ${sgst?.first ?: "0"} != ${tot.first}",
                        null,
                        "Subtotal + taxes do not match Total — verify visually.",
                    )
                }
            }
        }

        return VerificationReport(
            checks = checks,
            mathStatus = mathStatus,
            rupeeConfusionSuspects = rupeeSuspects,
            gstinStatus = gstinStatus,
            extractedKv = kv,
            requiresUserReview = needsReview,
        )
    }
}
