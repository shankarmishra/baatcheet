package com.baatcheet.assistant.core.router

import com.baatcheet.assistant.core.model.ActionId
import com.baatcheet.assistant.core.model.Source
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull

class SpokenDigitParserAndCallFlowTest {

    @Test
    fun parsesRawAndSpokenNumbersAcrossLanguages() {
        assertEquals("9876543210", SpokenDigitParser.parse("98765 43210 pe call karo"))
        assertEquals("+919876543210", SpokenDigitParser.parse("+91 98765-43210 dial karo"))
        assertEquals("9987654321", SpokenDigitParser.parse("call double nine eight seven six five four three two one"))
        assertEquals("9876543210", SpokenDigitParser.parse("नौ आठ सात छह पाँच चार तीन दो एक शून्य पर कॉल करो"))
        assertEquals("9000123456", SpokenDigitParser.parse("nine triple zero one two three four five six"))
        assertEquals("100", SpokenDigitParser.parse("call 100"))
    }

    @Test
    fun rejectsNonPhoneUnitsAndGarbage() {
        assertNull(SpokenDigitParser.parse("5 minute timer lagao"))
        assertNull(SpokenDigitParser.parse("subah 6 baje alarm"))
        assertNull(SpokenDigitParser.parse("500 rupees bhejo"))
        assertNull(SpokenDigitParser.parse("call karo"))
        assertNull(SpokenDigitParser.parse("12"))
    }

    @Test
    fun routerHandlesBareDialerAndInlineNumber() {
        val router = W01CommandRouter()

        val bare = router.route("mujhe call karna hai", Source.USER_VOICE)
        assertEquals(ActionId.CALL_CONTACT, bare.card.action)
        assertEquals("open_dialer", bare.card.args["mode"])

        val dialer = router.route("calling section open karo", Source.USER_VOICE)
        assertEquals(ActionId.CALL_CONTACT, dialer.card.action)
        assertEquals("open_dialer", dialer.card.args["mode"])

        val inline = router.route("98765 43210 pe call karo", Source.USER_VOICE)
        assertEquals(ActionId.CALL_CONTACT, inline.card.action)
        assertEquals("9876543210", inline.card.args["phone"])
        assertEquals("dial_number", inline.card.args["mode"])
    }
}
