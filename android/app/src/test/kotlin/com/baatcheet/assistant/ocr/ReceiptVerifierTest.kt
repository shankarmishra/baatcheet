package com.baatcheet.assistant.ocr

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ReceiptVerifierTest {

    @Test
    fun detectsRupeeToSevenConfusionEvenWhenSevenCancelsOnSubtotalAndTotal() {
        val raw = """
            SHARMA KIRANA STORE
            GSTIN: 09ABCDE1234F1Z5
            Bill No: KRN-2041
            Date: 15/12/2026
            Subtotal: 7863.00
            CGST 2.5%: 21.58
            SGST 2.5%: 21.58
            Total: 7906.16
        """.trimIndent()
        val r = ReceiptVerifier.verify(raw)
        assertEquals("pass", r.gstinStatus)
        assertEquals("review", r.mathStatus)
        assertEquals(1, r.rupeeConfusionSuspects)
        assertTrue(r.requiresUserReview)
        val mathCheck = r.checks.first { it.name == "Bill Math" }
        assertTrue(mathCheck.suggestedValue!!.contains("₹863.00"))
        assertTrue(mathCheck.suggestedValue!!.contains("₹906.16"))
    }

    @Test
    fun detectsRupeeToSevenConfusionWhenAllFourLinesCorrupted() {
        val raw = """
            GSTIN: 09ABCDE6910F1Z1
            Subtotal 7863.00
            CGST 2.5% 721.58
            SGST 2.5% 721.58
            कुल राशि (Total) 7906.16
        """.trimIndent()
        val r = ReceiptVerifier.verify(raw)
        assertEquals("pass", r.gstinStatus)
        assertEquals("review", r.mathStatus)
        assertEquals(1, r.rupeeConfusionSuspects)
        val mathCheck = r.checks.first { it.name == "Bill Math" }
        assertTrue(mathCheck.suggestedValue!!.contains("₹906.16"))
    }

    @Test
    fun cleanVerifiedReceiptPassesWithoutReview() {
        val raw = """
            GSTIN: 27AAACP1234C1Z2
            Subtotal: ₹1000.00
            CGST 9%: ₹90.00
            SGST 9%: ₹90.00
            Grand Total: ₹1180.00
        """.trimIndent()
        val r = ReceiptVerifier.verify(raw)
        assertEquals("pass", r.gstinStatus)
        assertEquals("pass", r.mathStatus)
        assertEquals(0, r.rupeeConfusionSuspects)
        assertFalse(r.requiresUserReview)
    }

    @Test
    fun flagsMalformedGstinForReview() {
        val r = ReceiptVerifier.verify("GSTM1: 09ABCDE123")
        assertEquals("review", r.gstinStatus)
        assertTrue(r.requiresUserReview)
    }
}
