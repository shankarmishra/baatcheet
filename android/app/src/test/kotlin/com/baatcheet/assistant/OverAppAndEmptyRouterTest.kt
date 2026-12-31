package com.baatcheet.assistant

import com.baatcheet.assistant.assistant.BrainScreenActionMapper
import com.baatcheet.assistant.core.model.ActionId
import com.baatcheet.assistant.core.router.NavKind
import com.baatcheet.assistant.core.router.ScreenAction
import com.baatcheet.assistant.core.router.W01CommandRouter
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class OverAppAndEmptyRouterTest {

    @Test
    fun emptyProductionRouter_neverReturnsFakeSunitaDeviNumber() {
        val router = W01CommandRouter.emptyProduction()
        val res = router.route("mummy ko call karo")
        assertEquals(ActionId.CALL_CONTACT, res.card.action)
        assertEquals("mummy", res.card.args["to"])
        assertNull("Must never inject hardcoded fake phone number", res.card.args["phone"])
    }

    @Test
    fun brainScreenActionMapper_mapsSafeActionsAndBlocksSensitiveTargets() {
        assertEquals(
            ScreenAction.Click("7"),
            BrainScreenActionMapper.toScreenAction("screen_click", mapOf("target" to "7"))
        )
        assertEquals(
            ScreenAction.Scroll(forward = true),
            BrainScreenActionMapper.toScreenAction("screen_scroll", mapOf("direction" to "down"))
        )
        assertEquals(
            ScreenAction.GlobalNav(NavKind.BACK),
            BrainScreenActionMapper.toScreenAction("screen_nav", mapOf("kind" to "back"))
        )
        assertEquals(
            ScreenAction.TypeText("hello"),
            BrainScreenActionMapper.toScreenAction("screen_type", mapOf("text" to "hello"))
        )
        val blockedClick = BrainScreenActionMapper.toScreenAction("screen_click", mapOf("target" to "Pay Now"))
        assertTrue(blockedClick is ScreenAction.Blocked)
        val blockedType = BrainScreenActionMapper.toScreenAction("screen_type", mapOf("text" to "OTP 1234"))
        assertTrue(blockedType is ScreenAction.Blocked)
    }
}
