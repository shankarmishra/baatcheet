package com.baatcheet.assistant.ocr

import org.junit.Assert.assertEquals
import org.junit.Test

class LayoutGraphBuilderTest {

    private fun line(t: String, x1: Float, y1: Float, x2: Float, y2: Float) =
        LayoutGraphBuilder.OcrLineBox(t, LayoutGraphBuilder.Box(x1, y1, x2, y2), 0.95f)

    @Test
    fun ordersTwoColumnKycRowsAndLinksStackedKeyValues() {
        val graph = LayoutGraphBuilder.build(
            listOf(
                line("GSTIN: 09ABCDE6352F1Z6", 40f, 40f, 350f, 68f),
                line("आवेदन संख्या", 420f, 102f, 620f, 128f),
                line("आवेदक नाम", 40f, 100f, 220f, 126f),
                line("APP-2026-488875", 420f, 142f, 650f, 168f),
                line("क्षमा त्रिपाठी", 40f, 140f, 230f, 166f),
                line("Item", 40f, 220f, 140f, 245f),
                line("Qty", 250f, 220f, 320f, 245f),
                line("Amount", 420f, 220f, 520f, 245f),
                line("Milk", 40f, 260f, 140f, 285f),
                line("2", 250f, 260f, 320f, 285f),
                line("120.00", 420f, 260f, 520f, 285f),
            )
        )
        val kv = graph.kvPairs.associate { it.key to it.value }
        assertEquals("09ABCDE6352F1Z6", kv["GSTIN"])
        assertEquals("क्षमा त्रिपाठी", kv["आवेदक नाम"])
        assertEquals("APP-2026-488875", kv["आवेदन संख्या"])
        assertEquals(1, graph.tableCount)
        assertEquals(6, graph.tableCells.size)
    }
}
