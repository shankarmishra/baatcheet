package com.baatcheet.assistant.core.wake

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertIs

class WakeWordMatcherTest {
    private val matcher = WakeWordMatcher()

    @Test
    fun matchesWakeOnlyVariants() {
        val wakeSamples = listOf(
            "Hey Mitter",
            "hey mitter!",
            "Hey Miter",
            "Hey Mitar",
            "Hey Mitra",
            "हे मिटर",
            "हे मित्र",
            "Oye Mitter",
            "Suno Mitter",
            "heymitter",
            "emitra",
            "emitter"
        )
        for (sample in wakeSamples) {
            val res = matcher.match(sample)
            assertIs<WakeMatch.WakeOnly>(res, "Expected WakeOnly for '$sample', got $res")
        }
    }

    @Test
    fun extractsSingleBreathCommands() {
        val r1 = matcher.match("Hey Mitter, torch on karo")
        assertIs<WakeMatch.WakeWithCommand>(r1)
        assertEquals("torch on karo", r1.commandText)

        val r2 = matcher.match("hey mitra 6 baje ka alarm laga do")
        assertIs<WakeMatch.WakeWithCommand>(r2)
        assertEquals("6 baje ka alarm laga do", r2.commandText)

        val r3 = matcher.match("हे मित्र, आज मौसम कैसा है")
        assertIs<WakeMatch.WakeWithCommand>(r3)
        assertEquals("आज मौसम कैसा है", r3.commandText)
    }

    @Test
    fun rejectsHardNegativesAndMidSentenceMentions() {
        val negatives = listOf(
            "",
            "hello mister how are you",
            "hey master",
            "hey mother",
            "hey matter",
            "hey buddy open youtube",
            "suno yaar kal chalte hain",
            "hamari baatcheet achhi thi",
            "aaj maine hey mitter bola tha",
            "torch on karo"
        )
        for (sample in negatives) {
            assertEquals(WakeMatch.None, matcher.match(sample), "Expected None for '$sample'")
        }
    }
}
