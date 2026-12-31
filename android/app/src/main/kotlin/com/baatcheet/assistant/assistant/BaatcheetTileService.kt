package com.baatcheet.assistant.assistant

import android.app.PendingIntent
import android.content.Intent
import android.graphics.drawable.Icon
import android.os.Build
import android.service.quicksettings.Tile
import android.service.quicksettings.TileService
import android.util.Log
import com.baatcheet.assistant.R
import com.baatcheet.assistant.ui.MainActivity

/**
 * Android Quick Settings Tile ("Hey Mitter") for 1-tap assist launch from any screen.
 */
class BaatcheetTileService : TileService() {

    companion object {
        private const val LOG_TAG = "BaatcheetTile"
    }

    override fun onTileAdded() {
        super.onTileAdded()
        syncTile()
    }

    override fun onStartListening() {
        super.onStartListening()
        syncTile()
    }

    override fun onClick() {
        super.onClick()
        val launch = {
            val intent = Intent(this, MainActivity::class.java).apply {
                addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_SINGLE_TOP)
                putExtra(MainActivity.EXTRA_FROM_ASSIST_GESTURE, true)
            }
            launchAssist(intent)
        }
        if (isLocked) {
            unlockAndRun(launch)
        } else {
            launch()
        }
    }

    private fun launchAssist(intent: Intent) {
        try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
                val pi = PendingIntent.getActivity(
                    this,
                    20,
                    intent,
                    PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
                )
                startActivityAndCollapse(pi)
            } else {
                @Suppress("DEPRECATION")
                startActivityAndCollapse(intent)
            }
        } catch (t: Throwable) {
            Log.w(LOG_TAG, "Tile launch failed", t)
        }
    }

    private fun syncTile() {
        val tile = qsTile ?: return
        tile.label = getString(R.string.tile_hey_mitter_label)
        tile.icon = Icon.createWithResource(this, R.drawable.ic_mic)
        tile.state = when (WakeWordForegroundService.currentState) {
            WakeServiceState.LISTENING,
            WakeServiceState.STANDBY_ENGINE_UNAVAILABLE -> Tile.STATE_ACTIVE
            else -> Tile.STATE_INACTIVE
        }
        tile.updateTile()
    }
}
