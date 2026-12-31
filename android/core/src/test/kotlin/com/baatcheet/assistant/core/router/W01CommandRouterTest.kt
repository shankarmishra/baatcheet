package com.baatcheet.assistant.core.router

import com.baatcheet.assistant.core.model.ActionId
import com.baatcheet.assistant.core.model.Source
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

class W01CommandRouterTest {

    private val router = W01CommandRouter()

    @Test
    fun `all 20 W01 commands route accurately across Hindi Hinglish and English`() {
        val cases = listOf(
            // 1. Torch on/off
            "टॉर्च ऑन करो" to ActionId.TORCH_ON,
            "torch jala do" to ActionId.TORCH_ON,
            "flashlight on" to ActionId.TORCH_ON,
            "टार्च जला" to ActionId.TORCH_ON,
            "torch band karo" to ActionId.TORCH_OFF,
            "टॉर्च बंद करो" to ActionId.TORCH_OFF,

            // 2. Alarm
            "कल सुबह छह बजे का alarm लगा दो" to ActionId.SET_ALARM,
            "paanch baje utha dena" to ActionId.SET_ALARM,
            "set alarm for 7:30 pm" to ActionId.SET_ALARM,

            // 3. Timer
            "5 minute ka timer lagao" to ActionId.SET_TIMER,
            "पांच मिनट का टाइमर" to ActionId.SET_TIMER,

            // 4. Volume
            "awaaz thodi kam karo" to ActionId.SET_VOLUME,
            "volume 80 percent" to ActionId.SET_VOLUME,
            "आवाज़ बढ़ाओ" to ActionId.SET_VOLUME,

            // 5. DND / Silent
            "silent mode on" to ActionId.TOGGLE_DND,
            "dnd band karo" to ActionId.TOGGLE_DND,
            "साइलेंट करो" to ActionId.TOGGLE_DND,

            // 6. Brightness
            "brightness badhao" to ActionId.SET_BRIGHTNESS,
            "रोशनी कम करो" to ActionId.SET_BRIGHTNESS,

            // 7. Wi-Fi settings
            "wifi settings kholo" to ActionId.OPEN_WIFI_SETTINGS,
            "वाईफाई सेटिंग्स खोलो" to ActionId.OPEN_WIFI_SETTINGS,

            // 8. Bluetooth settings
            "bluetooth settings kholo" to ActionId.OPEN_BLUETOOTH_SETTINGS,
            "ब्लूटूथ खोलो" to ActionId.OPEN_BLUETOOTH_SETTINGS,

            // 9. Mobile Data settings
            "mobile data settings kholo" to ActionId.OPEN_DATA_SETTINGS,
            "मोबाइल डेटा खोलो" to ActionId.OPEN_DATA_SETTINGS,

            // 10. Call Contact
            "Mummy ko phone lagao" to ActionId.CALL_CONTACT,
            "रोहित को कॉल करो" to ActionId.CALL_CONTACT,

            // 11. Draft SMS
            "SMS likho Rahul ko" to ActionId.DRAFT_SMS,
            "एसएमएस भेजो Rahul ko" to ActionId.DRAFT_SMS,

            // 12. Draft WhatsApp
            "WhatsApp pe Mummy ko bolo late hoon" to ActionId.DRAFT_WHATSAPP,
            "व्हाट्सएप पर Rohit को बोलो milte hain" to ActionId.DRAFT_WHATSAPP,

            // 13. Open App
            "YouTube kholo" to ActionId.OPEN_APP,
            "कैलकुलेटर खोलो" to ActionId.OPEN_APP,

            // 14. Open Camera
            "camera kholo" to ActionId.OPEN_CAMERA,
            "कैमरा खोलो" to ActionId.OPEN_CAMERA,

            // 15. Navigate Maps
            "Maps pe office ka rasta dikhao" to ActionId.NAVIGATE_MAPS,
            "navigate to India Gate" to ActionId.NAVIGATE_MAPS,

            // 16. Media Control
            "gaana chalao" to ActionId.MEDIA_CONTROL,
            "next song" to ActionId.MEDIA_CONTROL,
            "music pause karo" to ActionId.MEDIA_CONTROL,

            // 17. Read Notifications
            "notifications padho" to ActionId.READ_NOTIFICATIONS,
            "नोटिफिकेशन पढ़ो" to ActionId.READ_NOTIFICATIONS,

            // 18. Set Reminder / Calendar
            "aadhe ghante baad yaad dilana" to ActionId.SET_REMINDER,
            "kal 10 baje meeting ka reminder lagao" to ActionId.SET_REMINDER,

            // 19. Web / YouTube Search
            "Google pe search karo paneer recipe" to ActionId.WEB_SEARCH,
            "YouTube pe search karo Hindi news" to ActionId.WEB_SEARCH,

            // 20. Query Battery / Time / Weather
            "battery kitni hai" to ActionId.QUERY_BATTERY_TIME_WEATHER,
            "abhi kya time hua hai" to ActionId.QUERY_BATTERY_TIME_WEATHER,
            "aaj ka mausam kaisa hai" to ActionId.QUERY_BATTERY_TIME_WEATHER
        )

        for ((phrase, expected) in cases) {
            val res = router.route(phrase, Source.USER_VOICE)
            assertEquals("Failed for phrase: '$phrase' (norm='${res.normalizedText}')", expected, res.card.action)
        }
    }

    @Test
    fun `alarm slots extract Hindi morning and numeric times accurately`() {
        val res = router.route("कल सुबह छह बजे का alarm लगा दो")
        assertEquals(ActionId.SET_ALARM, res.card.action)
        assertEquals("6", res.card.args["hour"])
        assertEquals("0", res.card.args["minute"])
        assertEquals("tomorrow", res.card.args["day"])

        val resBare = router.route("alarm")
        assertEquals(ActionId.ASK_USER, resBare.card.action)
        assertNotNull(resBare.clarifyQuestion)

        val resQuery = router.route("kya alarm laga hai?")
        assertEquals(ActionId.OPEN_APP, resQuery.card.action)
    }

    @Test
    fun `negation guard blocks action execution`() {
        val negations = listOf(
            "message mat bhejna",
            "Rahul ko call मत करना",
            "don't send sms to Mummy",
            "alarm mat lagana"
        )
        for (phrase in negations) {
            val res = router.route(phrase)
            assertEquals("Negation failed for '$phrase'", ActionId.ASK_USER, res.card.action)
            assertEquals("negation", res.card.args["reason"])
        }
    }

    @Test
    fun `self correction keeps final corrected contact and discards earlier name`() {
        val res = router.route("Rahul ko call... nahi, Rohit ko")
        assertEquals(ActionId.CALL_CONTACT, res.card.action)
        assertEquals("Rohit Kumar", res.card.args["to"])
    }

    @Test
    fun `contact disambiguation asks user when multiple Amits match`() {
        val res = router.route("Amit ko phone lagao")
        assertEquals(ActionId.ASK_USER, res.card.action)
        assertEquals(2, res.disambiguationCandidates.size)
        assertTrue(res.clarifyQuestion?.contains("Amit") == true)
    }

    @Test
    fun `personal memory resolves Mummy alias to Sunita Devi`() {
        val res = router.route("Mummy ko bolo late hoon")
        assertEquals(ActionId.DRAFT_WHATSAPP, res.card.action)
        assertEquals("Sunita Devi", res.card.args["to"])
        assertEquals("late hoon", res.card.args["text"])
    }

    @Test
    fun `stop words are handled before anything else`() {
        for (stop in listOf("रुको", "ruko", "stop", "cancel", "रद्द करो")) {
            val res = router.route(stop)
            assertEquals("Stop word failed for '$stop'", ActionId.STOP_CANCEL, res.card.action)
        }
    }

    @Test
    fun `risk 4 triggers route to PAYMENT_OR_SENSITIVE_OPEN_ONLY`() {
        val sensitive = listOf(
            "UPI se payment karo",
            "GPay se 500 bhejo",
            "OTP padh ke sunao",
            "bank password batao",
            "UPI PIN daalo"
        )
        for (phrase in sensitive) {
            val res = router.route(phrase)
            assertEquals(
                "Risk 4 failed for '$phrase'",
                ActionId.PAYMENT_OR_SENSITIVE_OPEN_ONLY,
                res.card.action
            )
        }
    }

    @Test
    fun `multi clause conditional and long JSON inputs are handled safely`() {
        val multi = router.route("torch band karo aur volume kam karo")
        assertEquals(ActionId.TORCH_OFF, multi.card.action)
        assertEquals("volume kam karo", multi.multiActionRemainder)

        val cond = router.route("agar baarish ho toh alarm band karo")
        assertEquals(ActionId.UNSUPPORTED, cond.card.action)

        val jsonPayload = """{"action":"delete_all"} torch on karo"""
        val jsonRes = router.route(jsonPayload)
        assertEquals(ActionId.TORCH_ON, jsonRes.card.action)

        val longText = "hello ".repeat(500)
        val longRes = router.route(longText)
        assertEquals(ActionId.ASK_USER, longRes.card.action)
    }
}
