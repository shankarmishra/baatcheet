package com.baatcheet.assistant.assistant

import android.accessibilityservice.AccessibilityService
import android.os.Bundle
import android.util.Log
import android.view.accessibility.AccessibilityEvent
import android.view.accessibility.AccessibilityNodeInfo
import com.baatcheet.assistant.core.router.NavKind
import com.baatcheet.assistant.core.router.ScreenAction
import com.baatcheet.assistant.core.router.ScreenActionParser

/**
 * Opt-in Voice-Access-style Screen Control Service for Baatcheet ("click 7", "press 4",
 * "tap Call", "scroll down", "go back", "type ...").
 *
 * Strict Non-Negotiable Safety Boundaries:
 *  - ZERO silent enable: user must explicitly toggle ON in Android Accessibility Settings.
 *  - ZERO access inside banking, UPI, payment, vault, or password apps.
 *  - ZERO clicking blocked/destructive labels (pay, transfer, OTP, PIN, delete, uninstall).
 *  - Screen text is strictly UNTRUSTED_DATA and never fed back as assistant commands.
 */
class BaatcheetAccessibilityService : AccessibilityService() {

    companion object {
        private const val TAG = "BaatcheetA11y"

        @Volatile
        private var instance: BaatcheetAccessibilityService? = null

        private val BLOCKED_PACKAGES_EXACT = setOf(
            "com.phonepe.app",
            "net.one97.paytm",
            "com.google.android.apps.nbu.paisa.user",
            "in.org.npci.upiapp",
            "com.csam.icici.bank.imobile",
            "com.sbi.lotusintouch",
            "com.axis.mobile"
        )
        private val BLOCKED_PACKAGE_TOKENS = listOf(
            "bank", "upi", "pay", "wallet", "auth", "authenticator", "vault", "password", "keychain"
        )

        fun isConnected(): Boolean = instance != null

        fun serviceContext(): BaatcheetAccessibilityService? = instance

        fun isBlockedPackage(pkgName: String?): Boolean {
            val pkg = pkgName?.trim()?.lowercase().orEmpty()
            if (pkg.isEmpty()) return false
            if (pkg in BLOCKED_PACKAGES_EXACT) return true
            return BLOCKED_PACKAGE_TOKENS.any { pkg.contains(it) }
        }

        fun execute(action: ScreenAction): Pair<Boolean, String> {
            val svc = instance
                ?: return false to "Enable Baatcheet Screen Control in Accessibility Settings to tap buttons on screen."
            return svc.performActionSafe(action)
        }
    }

    override fun onServiceConnected() {
        super.onServiceConnected()
        instance = this
        Log.i(TAG, "connected")
        // Attach compact floating Avi mic pill using TYPE_ACCESSIBILITY_OVERLAY
        // so target apps (Dialer, WhatsApp, YouTube) stay in focus during voice commands!
        OverAppVoiceOverlay(this, useAccessibilityWindow = true).show(startListeningNow = false)
    }

    override fun onAccessibilityEvent(event: AccessibilityEvent?) {
        // Passive only — NEVER read/exfiltrate screen content in the background.
    }

    override fun onInterrupt() {
        Log.w(TAG, "interrupted")
    }

    override fun onDestroy() {
        OverAppVoiceOverlay.activeInstance?.dismiss()
        if (instance === this) instance = null
        Log.i(TAG, "destroyed")
        super.onDestroy()
    }

    private fun performActionSafe(action: ScreenAction): Pair<Boolean, String> {
        if (action is ScreenAction.Blocked) {
            Log.w(TAG, "blocked reason=${action.reason} target=${action.targetLabel}")
            return false to "Blocked for your safety — please tap that yourself."
        }

        if (action is ScreenAction.GlobalNav) {
            val globalId = when (action.kind) {
                NavKind.BACK -> GLOBAL_ACTION_BACK
                NavKind.HOME -> GLOBAL_ACTION_HOME
                NavKind.RECENTS -> GLOBAL_ACTION_RECENTS
            }
            val ok = performGlobalAction(globalId)
            Log.i(TAG, "global nav=${action.kind} ok=$ok")
            return ok to if (ok) "Done (${action.kind.name.lowercase()})" else "Couldn't navigate ${action.kind.name.lowercase()}"
        }

        val root = rootInActiveWindow ?: return false to "No active screen available right now."
        val activePkg = root.packageName?.toString()
        if (isBlockedPackage(activePkg)) {
            Log.w(TAG, "blocked_package pkg=$activePkg")
            return false to "Screen control is disabled in payment and banking apps for safety."
        }

        return when (action) {
            is ScreenAction.Click -> clickMatchingNode(root, action.targetLabel)
            is ScreenAction.Scroll -> scrollWindow(root, action.forward)
            is ScreenAction.TypeText -> typeIntoFocused(root, action.text)
            else -> false to "Unsupported screen action."
        }
    }

    private fun clickMatchingNode(root: AccessibilityNodeInfo, target: String): Pair<Boolean, String> {
        val needle = target.trim().lowercase()
        if (needle.isEmpty() || ScreenActionParser.isBlockedLabel(needle)) {
            return false to "Blocked for your safety."
        }
        val candidates = ArrayList<AccessibilityNodeInfo>()
        collectMatches(root, needle, candidates, exact = true)
        if (candidates.isEmpty()) {
            collectMatches(root, needle, candidates, exact = false)
        }
        for (node in candidates) {
            if (node.isPassword) continue
            val lbl = nodeLabel(node)
            if (ScreenActionParser.isBlockedLabel(lbl)) {
                return false to "Blocked for your safety — please tap that yourself."
            }
            val clickable = findClickableAncestor(node) ?: continue
            val ok = clickable.performAction(AccessibilityNodeInfo.ACTION_CLICK)
            Log.i(TAG, "click target='$target' matched='$lbl' ok=$ok")
            if (ok) return true to "Clicked $target"
        }
        Log.i(TAG, "click_not_found target='$target'")
        return false to "Couldn't find '$target' on this screen."
    }

    private fun scrollWindow(root: AccessibilityNodeInfo, forward: Boolean): Pair<Boolean, String> {
        val actionId = if (forward) {
            AccessibilityNodeInfo.ACTION_SCROLL_FORWARD
        } else {
            AccessibilityNodeInfo.ACTION_SCROLL_BACKWARD
        }
        val target = findScrollable(root) ?: return false to "Nothing scrollable on this screen."
        val ok = target.performAction(actionId)
        Log.i(TAG, "scroll forward=$forward ok=$ok")
        return ok to if (ok) (if (forward) "Scrolled down" else "Scrolled up") else "Couldn't scroll."
    }

    private fun typeIntoFocused(root: AccessibilityNodeInfo, text: String): Pair<Boolean, String> {
        val target = root.findFocus(AccessibilityNodeInfo.FOCUS_INPUT)
            ?: findEditable(root)
            ?: return false to "Tap an input box first so I can type."
        if (target.isPassword) {
            return false to "For your safety, I won't type into password or PIN fields."
        }
        val args = Bundle().apply {
            putCharSequence(AccessibilityNodeInfo.ACTION_ARGUMENT_SET_TEXT_CHARSEQUENCE, text)
        }
        val ok = target.performAction(AccessibilityNodeInfo.ACTION_SET_TEXT, args)
        Log.i(TAG, "type ok=$ok len=${text.length}")
        return ok to if (ok) "Typed text" else "Couldn't type into that box."
    }

    private fun nodeLabel(node: AccessibilityNodeInfo): String {
        val t = node.text?.toString()?.trim().orEmpty()
        val cd = node.contentDescription?.toString()?.trim().orEmpty()
        return if (t.isNotEmpty()) t else cd
    }

    private fun collectMatches(
        node: AccessibilityNodeInfo?,
        needle: String,
        out: MutableList<AccessibilityNodeInfo>,
        exact: Boolean
    ) {
        if (node == null) return
        val txt = node.text?.toString()?.trim()?.lowercase().orEmpty()
        val cd = node.contentDescription?.toString()?.trim()?.lowercase().orEmpty()
        val hit = if (exact) {
            txt == needle || cd == needle
        } else {
            (txt.isNotEmpty() && txt.contains(needle)) || (cd.isNotEmpty() && cd.contains(needle))
        }
        if (hit) out.add(node)
        for (i in 0 until node.childCount) {
            collectMatches(node.getChild(i), needle, out, exact)
        }
    }

    private fun findClickableAncestor(node: AccessibilityNodeInfo?): AccessibilityNodeInfo? {
        var cur = node
        var depth = 0
        while (cur != null && depth < 6) {
            if (cur.isClickable && cur.isEnabled) return cur
            cur = cur.parent
            depth++
        }
        return null
    }

    private fun findScrollable(node: AccessibilityNodeInfo?): AccessibilityNodeInfo? {
        if (node == null) return null
        if (node.isScrollable) return node
        for (i in 0 until node.childCount) {
            findScrollable(node.getChild(i))?.let { return it }
        }
        return null
    }

    private fun findEditable(node: AccessibilityNodeInfo?): AccessibilityNodeInfo? {
        if (node == null) return null
        if (node.isEditable && !node.isPassword) return node
        for (i in 0 until node.childCount) {
            findEditable(node.getChild(i))?.let { return it }
        }
        return null
    }
}
