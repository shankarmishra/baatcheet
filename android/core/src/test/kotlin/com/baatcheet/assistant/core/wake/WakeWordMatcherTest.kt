package com.baatcheet.assistant.core.wake

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertIs

class WakeWordMatcherTest {
    private val matcher = WakeWordMatcher()

    @Test
    fun matchesWakeOnlyVariants() {
        val wakeSamples = listOf(
            "Hey Avi",
            "hey avi!",
            "Hey Avy",
            "Hey Avee",
            "Hey Abi",
            "हे एवी",
            "हे अवि",
            "हे ऐवी",
            "Oye Avi",
            "Suno Avi",
            "heyavi",
            "एवी"
        )
        for (sample in wakeSamples) {
            val res = matcher.match(sample)
            assertIs<WakeMatch.WakeOnly>(res, "Expected WakeOnly for '$sample', got $res")
        }
    }

    @Test
    fun extractsSingleBreathCommands() {
        val r1 = matcher.match("Hey Avi, torch on karo")
        assertIs<WakeMatch.WakeWithCommand>(r1)
        assertEquals("torch on karo", r1.commandText)

        val r2 = matcher.match("hey avee 6 baje ka alarm laga do")
        assertIs<WakeMatch.WakeWithCommand>(r2)
        assertEquals("6 baje ka alarm laga do", r2.commandText)

        val r3 = matcher.match("हे एवी, आज मौसम कैसा है")
        assertIs<WakeMatch.WakeWithCommand>(r3)
        assertEquals("आज मौसम कैसा है", r3.commandText)
    }

    @Test
    fun rejectsHardNegativesAndMidSentenceMentions() {
        val negatives = listOf(
            "",
            "hey abhi",
            "hey heavy",
            "hey ravi",
            "hey kavi",
            "hey baby",
            "hey army",
            "hey ali",
            "hey siri",
            "hey amit",
            "hey aviator",
            "hey avoid",
            "suno yaar kal chalte hain",
            "aaj maine hey avi bola tha",
            "torch on karo"
        )
        for (sample in negatives) {
            assertEquals(WakeMatch.None, matcher.match(sample), "Expected None for '$sample'")
        }
    }
}
