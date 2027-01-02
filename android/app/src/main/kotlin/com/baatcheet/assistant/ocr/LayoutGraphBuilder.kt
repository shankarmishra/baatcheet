package com.baatcheet.assistant.ocr

import java.util.Locale
import kotlin.math.abs
import kotlin.math.max

/**
 * Pure on-device Kotlin port of `src/baatcheet_ocr/layout_graph.py` (0.00 MB extra model, <5 ms CPU!).
 * Implements AWS Textract-style Stage 4 (row clustering & reading order) and Stage 5
 * (`KEY_VALUE_SET` + `TABLE/CELL` relationship graph) natively inside Android OS.
 */
object LayoutGraphBuilder {

    data class Box(val x1: Float, val y1: Float, val x2: Float, val y2: Float) {
        val centerY: Float get() = (y1 + y2) * 0.5f
        val height: Float get() = max(1f, y2 - y1)
    }

    data class OcrLineBox(val text: String, val box: Box, val confidence: Float = 1f)

    data class LayoutRow(val rowIndex: Int, val yCenter: Float, val lines: List<OcrLineBox>)

    data class KvPair(val key: String, val value: String, val confidence: Float)

    data class TableCell(val tableIndex: Int, val rowIndex: Int, val colIndex: Int, val text: String)

    data class DocumentGraph(
        val rows: List<LayoutRow>,
        val orderedLines: List<OcrLineBox>,
        val kvPairs: List<KvPair>,
        val tableCount: Int,
        val tableCells: List<TableCell>,
    ) {
        val orderedText: String get() = orderedLines.joinToString("\n") { it.text }
    }

    private val COLON_KV_RE = Regex("""^([^:：]{2,42}?)\s*[:：]\s*(.+)$""")
    private val KNOWN_KEY_HINTS = listOf(
        "name", "applicant", "application", "date", "mobile", "phone", "email", "address",
        "gstin", "bill no", "invoice", "subtotal", "sub total", "cgst", "sgst", "total", "pan",
        "ifsc", "account", "dob", "gender", "pin", "city", "state", "amount", "qty", "rate",
        "नाम", "आवेदक", "संख्या", "दिनांक", "मोबाइल", "मोवाइल", "पता", "कुल", "राशि", "उपयोग", "शुल्क",
    )

    private fun looksLikeKey(text: String): Boolean {
        val clean = text.trim()
        val low = clean.trimEnd(':', '：').lowercase(Locale.ROOT)
        if (low.isEmpty() || low.length > 40) return false
        if (clean.endsWith(':') || clean.endsWith('：')) return true
        return KNOWN_KEY_HINTS.any { it in low }
    }

    fun clusterRows(lines: List<OcrLineBox>, yOverlapRatio: Float = 0.5f): List<LayoutRow> {
        val valid = lines.filter { it.text.isNotBlank() }
            .sortedWith(compareBy({ it.box.centerY }, { it.box.x1 }))
        if (valid.isEmpty()) return emptyList()

        val groups = mutableListOf<MutableList<OcrLineBox>>()
        for (line in valid) {
            val yc = line.box.centerY
            val h = line.box.height
            var placed = false
            for (gIdx in (groups.size - 1) downTo maxOf(0, groups.size - 3)) {
                val grp = groups[gIdx]
                val grpYc = grp.map { it.box.centerY }.average().toFloat()
                val grpH = grp.map { it.box.height }.average().toFloat()
                if (abs(yc - grpYc) <= max(grpH, h) * yOverlapRatio) {
                    grp.add(line)
                    placed = true
                    break
                }
            }
            if (!placed) groups.add(mutableListOf(line))
        }
        return groups.mapIndexed { rIdx, grp ->
            grp.sortBy { it.box.x1 }
            LayoutRow(
                rowIndex = rIdx,
                yCenter = grp.map { it.box.centerY }.average().toFloat(),
                lines = grp,
            )
        }
    }

    fun build(lines: List<OcrLineBox>): DocumentGraph {
        val rows = clusterRows(lines)
        val ordered = rows.flatMap { it.lines }
        val kvPairs = mutableListOf<KvPair>()
        val seen = mutableSetOf<Pair<String, String>>()

        fun addKv(k: String, v: String, conf: Float) {
            val kk = k.trim().trimEnd(':', '：')
            val vv = v.trim()
            if (kk.isEmpty() || vv.isEmpty()) return
            val sig = kk.lowercase(Locale.ROOT) to vv.lowercase(Locale.ROOT)
            if (seen.add(sig)) kvPairs += KvPair(kk, vv, conf)
        }

        for (rIdx in rows.indices) {
            val row = rows[rIdx]
            for (l in row.lines) {
                val m = COLON_KV_RE.matchEntire(l.text.trim())
                if (m != null && looksLikeKey(m.groupValues[1])) {
                    addKv(m.groupValues[1], m.groupValues[2], l.confidence)
                }
            }
            if (row.lines.size == 2 && looksLikeKey(row.lines[0].text) && !looksLikeKey(row.lines[1].text)) {
                addKv(row.lines[0].text, row.lines[1].text, minOf(row.lines[0].confidence, row.lines[1].confidence))
            }
            if (rIdx + 1 < rows.size) {
                val nxt = rows[rIdx + 1]
                if (row.lines.size in 2..4 &&
                    nxt.lines.size == row.lines.size &&
                    row.lines.all { looksLikeKey(it.text) } &&
                    !nxt.lines.all { looksLikeKey(it.text) }
                ) {
                    for (i in row.lines.indices) {
                        addKv(
                            row.lines[i].text,
                            nxt.lines[i].text,
                            minOf(row.lines[i].confidence, nxt.lines[i].confidence),
                        )
                    }
                }
            }
        }

        val tableRuns = mutableListOf<List<LayoutRow>>()
        var cur = mutableListOf<LayoutRow>()
        for (row in rows) {
            if (row.lines.size >= 3) {
                cur.add(row)
            } else {
                if (cur.size >= 2) tableRuns.add(cur)
                cur = mutableListOf()
            }
        }
        if (cur.size >= 2) tableRuns.add(cur)

        val cells = mutableListOf<TableCell>()
        tableRuns.forEachIndexed { tIdx, run ->
            run.forEachIndexed { rrIdx, row ->
                row.lines.forEachIndexed { ccIdx, line ->
                    cells += TableCell(tIdx, rrIdx, ccIdx, line.text)
                }
            }
        }

        return DocumentGraph(
            rows = rows,
            orderedLines = ordered,
            kvPairs = kvPairs,
            tableCount = tableRuns.size,
            tableCells = cells,
        )
    }
}
