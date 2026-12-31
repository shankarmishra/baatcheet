package com.baatcheet.assistant.assistant

import android.service.voice.VoiceInteractionService

/**
 * Vol 2 §5 Assistant Shell.
 * Keeps Baatcheet eligible as the system default digital assistant via BIND_VOICE_INTERACTION.
 */
class BaatcheetInteractionService : VoiceInteractionService() {
    override fun onReady() {
        super.onReady()
    }
}
