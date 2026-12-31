package com.baatcheet.assistant.speech

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class SpeechChunkerTest {

    @Test
    fun shortTextStaysSingleChunk() {
        val chunks = AndroidTextToSpeechEngine.splitSpeechChunks("आज आपका दिन शुभ हो।")
        assertEquals(listOf("आज आपका दिन शुभ हो।"), chunks)
    }

    @Test
    fun preservesAbbreviationsAndDecimalsWhileSplittingSentences() {
        val text =
            "कल सुबह 10.30 बजे Dr. Sharma से मिलना है और आपकी मीटिंग बहुत ज़रूरी है। " +
                "कृपया समय पर पहुँचना न भूलें और अपने ज़रूरी कागज़ात साथ रख लेना ताकि कोई परेशानी न हो!"
        val chunks = AndroidTextToSpeechEngine.splitSpeechChunks(text)
        assertEquals(2, chunks.size)
        assertTrue(chunks[0].contains("10.30"))
        assertTrue(chunks[0].contains("Dr. Sharma"))
        assertTrue(chunks[1].startsWith("कृपया"))
    }
}
