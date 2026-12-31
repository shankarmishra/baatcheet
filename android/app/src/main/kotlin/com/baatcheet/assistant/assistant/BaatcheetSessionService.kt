package com.baatcheet.assistant.assistant

import android.content.Context
import android.content.Intent
import android.os.Bundle
import android.service.voice.VoiceInteractionSession
import android.service.voice.VoiceInteractionSessionService
import com.baatcheet.assistant.ui.MainActivity

/**
 * VoiceInteractionSessionService for launching the Baatcheet assistant session UI.
 */
class BaatcheetSessionService : VoiceInteractionSessionService() {
    override fun onNewSession(args: Bundle?): VoiceInteractionSession {
        return BaatcheetSession(this)
    }
}

class BaatcheetSession(context: Context) : VoiceInteractionSession(context) {
    override fun onShow(args: Bundle?, showFlags: Int) {
        super.onShow(args, showFlags)
        val launch = Intent(context, MainActivity::class.java).apply {
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_SINGLE_TOP)
            putExtra(MainActivity.EXTRA_FROM_ASSIST_GESTURE, true)
        }
        startAssistantActivity(launch)
    }
}
