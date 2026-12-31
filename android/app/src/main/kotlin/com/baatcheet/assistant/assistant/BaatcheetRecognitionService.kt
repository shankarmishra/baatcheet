package com.baatcheet.assistant.assistant

import android.content.Intent
import android.speech.RecognitionService

/**
 * Lightweight RecognitionService binding for VoiceInteractionService compatibility.
 */
class BaatcheetRecognitionService : RecognitionService() {
    override fun onStartListening(recognizerIntent: Intent?, listener: Callback?) {
        // V0.1 routes live speech through MainActivity push-to-talk / pluggable SttEngine.
        listener?.error(android.speech.SpeechRecognizer.ERROR_CLIENT)
    }

    override fun onCancel(listener: Callback?) = Unit

    override fun onStopListening(listener: Callback?) = Unit
}
