package com.baatcheet.assistant.power

/**
 * Play-safe Standard Edition capabilities.
 * Contains zero screen-reading or autonomous UI-tapping code.
 */
object EditionCapabilities {
    const val SUPPORTS_SCREEN_LANE: Boolean = false
    fun editionLabel(): String = "standard"
}
