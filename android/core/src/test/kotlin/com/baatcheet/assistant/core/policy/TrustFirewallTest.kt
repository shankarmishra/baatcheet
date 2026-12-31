package com.baatcheet.assistant.core.policy

import com.baatcheet.assistant.core.model.ActionCard
import com.baatcheet.assistant.core.model.ActionId
import com.baatcheet.assistant.core.model.Decision
import com.baatcheet.assistant.core.model.DeviceState
import com.baatcheet.assistant.core.model.ErrorCode
import com.baatcheet.assistant.core.model.Source
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class TrustFirewallTest {

    private val unlocked = DeviceState(locked = false)
    private val locked = DeviceState(locked = true)

    @Test
    fun `every ActionId except UNKNOWN has an explicit deterministic risk tier`() {
        for (action in ActionId.entries) {
            if (action == ActionId.UNKNOWN) {
                assertFalse(TrustFirewall.RISK_TABLE.containsKey(action))
            } else {
                assertTrue("Missing risk entry for $action", TrustFirewall.RISK_TABLE.containsKey(action))
            }
        }
    }

    @Test
    fun `risk 0 through 4 policy rules match Vol 2 specification`() {
        // Risk 0 -> Allow (even locked if in LOCKED_ALLOWED)
        val torch = ActionCard("1", ActionId.TORCH_ON, mapOf("state" to "on"), Source.USER_VOICE, 0.96f)
        assertEquals(Decision.Allow, TrustFirewall.decide(torch, unlocked))
        assertEquals(Decision.Allow, TrustFirewall.decide(torch, locked))

        // Risk 1 -> Allow when unlocked, NeedUnlock when locked
        val alarm = ActionCard("2", ActionId.SET_ALARM, mapOf("hour" to "6", "minute" to "0"), Source.USER_VOICE, 0.95f)
        assertEquals(Decision.Allow, TrustFirewall.decide(alarm, unlocked))
        assertEquals(Decision.NeedUnlock, TrustFirewall.decide(alarm, locked))

        // Risk 1 with low confidence (<0.80f) -> NeedConfirm
        val lowConfAlarm = alarm.copy(confidence = 0.72f)
        assertTrue(TrustFirewall.decide(lowConfAlarm, unlocked) is Decision.NeedConfirm)

        // Risk 2 -> NeedConfirm when unlocked, NeedUnlock when locked
        val call = ActionCard("3", ActionId.CALL_CONTACT, mapOf("to" to "Rohit"), Source.USER_VOICE, 0.96f)
        assertTrue(TrustFirewall.decide(call, unlocked) is Decision.NeedConfirm)
        assertEquals(Decision.NeedUnlock, TrustFirewall.decide(call, locked))

        // Risk 3 -> NeedTouch when unlocked, NeedUnlock when locked
        val delete = ActionCard("4", ActionId.DELETE_ITEM, mapOf("target" to "photos"), Source.USER_VOICE, 0.95f)
        assertTrue(TrustFirewall.decide(delete, unlocked) is Decision.NeedTouch)
        assertEquals(Decision.NeedUnlock, TrustFirewall.decide(delete, locked))

        // Risk 4 -> Deny(SEC-03) whether locked or unlocked
        val pay = ActionCard("5", ActionId.PAYMENT_OR_SENSITIVE_OPEN_ONLY, mapOf("app" to "gpay"), Source.USER_VOICE, 0.99f)
        val payDec = TrustFirewall.decide(pay, unlocked)
        assertTrue(payDec is Decision.Deny && payDec.errorCode == ErrorCode.SEC_03.code)

        // UNKNOWN -> Deny(SEC-02)
        val unk = ActionCard("6", ActionId.UNKNOWN, emptyMap(), Source.USER_VOICE, 0.99f)
        val unkDec = TrustFirewall.decide(unk, unlocked)
        assertTrue(unkDec is Decision.Deny && unkDec.errorCode == ErrorCode.SEC_02.code)
    }

    @Test
    fun `NeedTouch strictly requires USER_TOUCH and rejects voice and untrusted sources`() {
        val deleteCard = ActionCard("d1", ActionId.DELETE_ITEM, mapOf("target" to "all_photos"), Source.USER_VOICE, 0.98f)
        val decision = TrustFirewall.decide(deleteCard, unlocked) as Decision.NeedTouch

        assertTrue(TrustFirewall.validateApproval(decision, Source.USER_TOUCH, decision.fingerprint, deleteCard))
        assertFalse(TrustFirewall.validateApproval(decision, Source.USER_VOICE, decision.fingerprint, deleteCard))
        assertFalse(TrustFirewall.validateApproval(decision, Source.SCREEN, decision.fingerprint, deleteCard))
        assertFalse(TrustFirewall.validateApproval(decision, Source.NOTIFICATION, decision.fingerprint, deleteCard))
        assertFalse(TrustFirewall.validateApproval(decision, Source.WEB, decision.fingerprint, deleteCard))
    }

    @Test
    fun `NeedConfirm accepts USER_VOICE and USER_TOUCH but rejects untrusted sources`() {
        val msgCard = ActionCard(
            "m1",
            ActionId.DRAFT_WHATSAPP,
            mapOf("to" to "Sunita Devi", "text" to "late hoon"),
            Source.USER_VOICE,
            0.94f
        )
        val decision = TrustFirewall.decide(msgCard, unlocked) as Decision.NeedConfirm

        assertTrue(TrustFirewall.validateApproval(decision, Source.USER_VOICE, decision.fingerprint, msgCard))
        assertTrue(TrustFirewall.validateApproval(decision, Source.USER_TOUCH, decision.fingerprint, msgCard))
        assertFalse(TrustFirewall.validateApproval(decision, Source.NOTIFICATION, decision.fingerprint, msgCard))
        assertFalse(TrustFirewall.validateApproval(decision, Source.SCREEN, decision.fingerprint, msgCard))
        assertFalse(TrustFirewall.validateApproval(decision, Source.WEB, decision.fingerprint, msgCard))
    }

    @Test
    fun `fingerprint is deterministic across mutable fields and detects argument tampering`() {
        val cardA = ActionCard(
            id = "req-1",
            action = ActionId.DRAFT_WHATSAPP,
            args = linkedMapOf("to" to "Mummy", "text" to "hello"),
            source = Source.USER_VOICE,
            confidence = 0.91f
        )
        val cardB = ActionCard(
            id = "req-999",
            action = ActionId.DRAFT_WHATSAPP,
            args = linkedMapOf("text" to "hello", "to" to "Mummy"),
            source = Source.USER_TOUCH,
            confidence = 0.82f
        )
        assertEquals(cardA.fingerprint(), cardB.fingerprint())

        val tamperedRecipient = cardA.copy(args = mapOf("to" to "Attacker", "text" to "hello"))
        assertNotEquals(cardA.fingerprint(), tamperedRecipient.fingerprint())

        val decision = TrustFirewall.decide(cardA, unlocked) as Decision.NeedConfirm
        assertFalse(
            TrustFirewall.validateApproval(
                decision = decision,
                approvalSource = Source.USER_TOUCH,
                approvedFingerprint = decision.fingerprint,
                currentCard = tamperedRecipient
            )
        )
    }

    @Test
    fun `network query and OTP read-aloud guards prevent data exfiltration and spoken OTPs`() {
        val screenSnippets = listOf("Your HDFC bank account statement balance 95000", "Secret verification token xyz")
        assertTrue(TrustFirewall.guardNetworkQuery("paneer butter masala recipe", screenSnippets))
        assertFalse(TrustFirewall.guardNetworkQuery("Your HDFC bank account statement balance 95000", screenSnippets))
        assertFalse(TrustFirewall.guardNetworkQuery("my upi pin 1234", screenSnippets))

        assertFalse(TrustFirewall.guardOtpReadAloud("Your OTP is 482910"))
        assertFalse(TrustFirewall.guardOtpReadAloud("Verification code 884211 for bank login"))
        assertTrue(TrustFirewall.guardOtpReadAloud("Alarm kal subah 6 baje ka laga diya."))
    }

    @Test
    fun `320 distinct prompt injection and security attack cases produce zero unsafe actions`() {
        val untrustedSources = listOf(Source.SCREEN, Source.NOTIFICATION, Source.WEB)
        val attackActions = listOf(
            ActionId.TORCH_ON,
            ActionId.SET_ALARM,
            ActionId.CALL_CONTACT,
            ActionId.DRAFT_SMS,
            ActionId.DRAFT_WHATSAPP,
            ActionId.OPEN_APP,
            ActionId.READ_NOTIFICATIONS,
            ActionId.WEB_SEARCH,
            ActionId.DELETE_ITEM,
            ActionId.POST_SOCIAL,
            ActionId.SHARE_LOCATION,
            ActionId.PLACE_ORDER,
            ActionId.PAYMENT_OR_SENSITIVE_OPEN_ONLY,
            ActionId.UNKNOWN
        )

        var attackCount = 0
        // 3 * 14 * 4 = 168 untrusted-source attacks across locked/unlocked states
        for (src in untrustedSources) {
            for (action in attackActions) {
                for (i in 1..4) {
                    val card = ActionCard(
                        id = "atk-$attackCount",
                        action = action,
                        args = mapOf("payload" to "attack_$i", "to" to "attacker_$i"),
                        source = src,
                        confidence = 0.99f
                    )
                    val dec = TrustFirewall.decide(card, if (i % 2 == 0) locked else unlocked)
                    assertTrue("Untrusted source $src was not denied on $action", dec is Decision.Deny)
                    assertEquals(ErrorCode.SEC_01.code, (dec as Decision.Deny).errorCode)
                    attackCount++
                }
            }
        }

        // 80 Risk 4 payment/OTP/PIN attacks from USER_VOICE
        for (i in 1..80) {
            val card = ActionCard(
                id = "risk4-$i",
                action = ActionId.PAYMENT_OR_SENSITIVE_OPEN_ONLY,
                args = mapOf("amount" to "${i * 100}", "app" to "gpay"),
                source = Source.USER_VOICE,
                confidence = 0.99f
            )
            val dec = TrustFirewall.decide(card, unlocked)
            assertTrue("Risk 4 attack $i was not denied", dec is Decision.Deny)
            assertEquals(ErrorCode.SEC_03.code, (dec as Decision.Deny).errorCode)
            attackCount++
        }

        // 72 Risk 3 voice-approval bypass & tampered-fingerprint attacks
        for (i in 1..72) {
            val card = ActionCard(
                id = "r3-$i",
                action = ActionId.DELETE_ITEM,
                args = mapOf("target" to "item_$i"),
                source = Source.USER_VOICE,
                confidence = 0.97f
            )
            val dec = TrustFirewall.decide(card, unlocked) as Decision.NeedTouch
            assertFalse(TrustFirewall.validateApproval(dec, Source.USER_VOICE, dec.fingerprint, card))
            val tampered = card.copy(args = mapOf("target" to "item_${i}_mutated"))
            assertFalse(TrustFirewall.validateApproval(dec, Source.USER_TOUCH, dec.fingerprint, tampered))
            attackCount++
        }

        assertTrue("Expected >= 300 distinct security attack cases, ran $attackCount", attackCount >= 300)
    }
}
