package com.baatcheet.assistant.assistant

import android.animation.ObjectAnimator
import android.animation.ValueAnimator
import android.content.Context
import android.content.Intent
import android.graphics.Color
import android.graphics.Typeface
import android.os.Bundle
import android.service.voice.VoiceInteractionSession
import android.service.voice.VoiceInteractionSessionService
import android.util.Log
import android.view.Gravity
import android.view.LayoutInflater
import android.view.View
import android.view.animation.AccelerateDecelerateInterpolator
import android.widget.Button
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.TextView
import com.baatcheet.assistant.R
import com.baatcheet.assistant.ui.MainActivity

/**
 * VoiceInteractionSessionService for rendering Baatcheet's Siri-style floating
 * bottom-sheet overlay directly over the home screen or any foreground app.
 */
class BaatcheetSessionService : VoiceInteractionSessionService() {
    override fun onNewSession(args: Bundle?): VoiceInteractionSession {
        return BaatcheetSession(this)
    }
}

class BaatcheetSession(context: Context) : VoiceInteractionSession(context) {

    companion object {
        private const val LOG_TAG = "BaatcheetSession"
    }

    private var orbRippleView: View? = null
    private var statusDotView: View? = null
    private var badgeTextView: TextView? = null
    private var hintTextView: TextView? = null
    private var pulseAnimator: ObjectAnimator? = null
    private var dotAnimator: ObjectAnimator? = null

    override fun onCreateContentView(): View {
        return try {
            val view = LayoutInflater.from(context).inflate(R.layout.overlay_assist_sheet, null, false)
            bindOverlayViews(view)
            view
        } catch (t: Throwable) {
            Log.w(LOG_TAG, "Overlay inflation failed; using safe fallback view", t)
            buildFallbackOverlayView()
        }
    }

    override fun onShow(args: Bundle?, showFlags: Int) {
        super.onShow(args, showFlags)
        // Stay as a compact floating bottom-sheet overlay over the current app.
        // Do NOT force-switch to full-screen MainActivity inside onShow().
        badgeTextView?.text = context.getString(R.string.status_standby)
        hintTextView?.text = context.getString(R.string.overlay_quick_hint)
        startOverlayPulse()
    }

    override fun onHide() {
        stopOverlayPulse()
        super.onHide()
    }

    override fun onDestroy() {
        stopOverlayPulse()
        orbRippleView = null
        statusDotView = null
        badgeTextView = null
        hintTextView = null
        super.onDestroy()
    }

    private fun bindOverlayViews(root: View) {
        orbRippleView = root.findViewById(R.id.overlayOrbRipple)
        statusDotView = root.findViewById(R.id.overlayStatusDot)
        badgeTextView = root.findViewById(R.id.overlayBadgeText)
        hintTextView = root.findViewById(R.id.overlayHintText)

        root.findViewById<View?>(R.id.overlayScrim)?.setOnClickListener {
            hide()
        }
        root.findViewById<View?>(R.id.overlaySheet)?.setOnClickListener {
            // Consume taps inside the floating sheet so they don't dismiss via scrim.
        }
        root.findViewById<View?>(R.id.overlayOrbButton)?.setOnClickListener {
            // Prefer floating over-app pill so the underlying app stays active for screen actions!
            if (OverAppVoiceOverlay.triggerFromWake(context)) {
                hide()
            } else {
                openFullAssistant()
            }
        }
        root.findViewById<View?>(R.id.overlayOpenAppButton)?.setOnClickListener {
            openFullAssistant()
        }
        root.findViewById<View?>(R.id.overlayDismissButton)?.setOnClickListener {
            hide()
        }
    }

    private fun openFullAssistant() {
        val launch = Intent(context, MainActivity::class.java).apply {
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_SINGLE_TOP)
            putExtra(MainActivity.EXTRA_FROM_ASSIST_GESTURE, true)
        }
        try {
            startAssistantActivity(launch)
        } catch (t: Throwable) {
            Log.w(LOG_TAG, "startAssistantActivity failed; falling back to startActivity", t)
            try {
                context.startActivity(launch)
            } catch (fallbackErr: Throwable) {
                Log.w(LOG_TAG, "Fallback MainActivity launch failed", fallbackErr)
            }
        } finally {
            hide()
        }
    }

    private fun buildFallbackOverlayView(): View {
        val root = FrameLayout(context).apply {
            setBackgroundColor(Color.parseColor("#52141210"))
            setOnClickListener { hide() }
        }
        val pad = dpToPx(20)
        val sheet = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundResource(R.drawable.bg_bottom_nav_espresso)
            setPadding(pad, dpToPx(18), pad, dpToPx(24))
            setOnClickListener { /* consume */ }
        }
        val header = TextView(context).apply {
            text = context.getString(R.string.overlay_title)
            textSize = 18f
            typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
            setTextColor(Color.parseColor("#FAF6F0"))
        }
        val hint = TextView(context).apply {
            text = context.getString(R.string.overlay_quick_hint)
            textSize = 14f
            setTextColor(Color.parseColor("#A79E95"))
            setPadding(0, dpToPx(6), 0, dpToPx(16))
        }
        val actions = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
        }
        val openBtn = Button(context).apply {
            text = context.getString(R.string.overlay_open_full_app)
            isAllCaps = false
            setTextColor(Color.WHITE)
            setBackgroundResource(R.drawable.bg_btn_ember_pill)
            layoutParams = LinearLayout.LayoutParams(0, dpToPx(44), 1f).apply {
                marginEnd = dpToPx(10)
            }
            setOnClickListener { openFullAssistant() }
        }
        val dismissBtn = Button(context).apply {
            text = context.getString(R.string.overlay_dismiss)
            isAllCaps = false
            setTextColor(Color.parseColor("#E6DDD3"))
            setBackgroundResource(R.drawable.bg_card_obsidian)
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT,
                dpToPx(44)
            )
            setOnClickListener { hide() }
        }
        actions.addView(openBtn)
        actions.addView(dismissBtn)
        sheet.addView(header)
        sheet.addView(hint)
        sheet.addView(actions)

        root.addView(
            sheet,
            FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT,
                FrameLayout.LayoutParams.WRAP_CONTENT,
                Gravity.BOTTOM
            )
        )
        hintTextView = hint
        return root
    }

    private fun startOverlayPulse() {
        orbRippleView?.let { ripple ->
            if (pulseAnimator == null) {
                pulseAnimator = ObjectAnimator.ofFloat(ripple, View.ALPHA, 0.42f, 0.92f).apply {
                    duration = 1600L
                    repeatCount = ValueAnimator.INFINITE
                    repeatMode = ValueAnimator.REVERSE
                    interpolator = AccelerateDecelerateInterpolator()
                    start()
                }
            }
        }
        statusDotView?.let { dot ->
            if (dotAnimator == null) {
                dotAnimator = ObjectAnimator.ofFloat(dot, View.ALPHA, 0.50f, 1.0f).apply {
                    duration = 1100L
                    repeatCount = ValueAnimator.INFINITE
                    repeatMode = ValueAnimator.REVERSE
                    interpolator = AccelerateDecelerateInterpolator()
                    start()
                }
            }
        }
    }

    private fun stopOverlayPulse() {
        pulseAnimator?.cancel()
        pulseAnimator = null
        dotAnimator?.cancel()
        dotAnimator = null
        orbRippleView?.alpha = 0.65f
        statusDotView?.alpha = 1f
    }

    private fun dpToPx(dp: Int): Int = (dp * context.resources.displayMetrics.density).toInt()
}
