package com.baatcheet.assistant.core.router

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertIs
import kotlin.test.assertNull

class ScreenActionParserTest {

    @Test
    fun parsesNumericAndLabelClicksAcrossLanguages() {
        assertEquals(ScreenAction.Click("7"), ScreenActionParser.parse("click 7"))
        assertEquals(ScreenAction.Click("4"), ScreenActionParser.parse("press 4"))
        assertEquals(ScreenAction.Click("7"), ScreenActionParser.parse("click seven"))
        assertEquals(ScreenAction.Click("4"), ScreenActionParser.parse("4 dabao"))
        assertEquals(ScreenAction.Click("9"), ScreenActionParser.parse("नौ दबाओ"))
        assertEquals(ScreenAction.Click("Call"), ScreenActionParser.parse("tap Call"))
        assertEquals(ScreenAction.Click("Save"), ScreenActionParser.parse("click on button Save"))
    }

    @Test
    fun parsesScrollNavAndType() {
        assertEquals(ScreenAction.Scroll(forward = true), ScreenActionParser.parse("scroll down"))
        assertEquals(ScreenAction.Scroll(forward = false), ScreenActionParser.parse("upar scroll karo"))
        assertEquals(ScreenAction.GlobalNav(NavKind.BACK), ScreenActionParser.parse("go back"))
        assertEquals(ScreenAction.GlobalNav(NavKind.HOME), ScreenActionParser.parse("home screen"))
        assertEquals(ScreenAction.TypeText("hello bhai"), ScreenActionParser.parse("type hello bhai"))
    }

    @Test
    fun blocksSensitiveAndDestructiveTargetsAndIgnoresPhotoClick() {
        assertIs<ScreenAction.Blocked>(ScreenActionParser.parse("click Pay"))
        assertIs<ScreenAction.Blocked>(ScreenActionParser.parse("tap Delete"))
        assertIs<ScreenAction.Blocked>(ScreenActionParser.parse("press Confirm Payment"))
        assertIs<ScreenAction.Blocked>(ScreenActionParser.parse("ओटीपी दबाओ"))
        assertNull(ScreenActionParser.parse("click photo"))
        assertNull(ScreenActionParser.parse("torch on karo"))
    }
}
