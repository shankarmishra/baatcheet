package com.baatcheet.assistant

import com.baatcheet.assistant.actions.ActionExecutor
import com.baatcheet.assistant.actions.ExecutionOutcome
import com.baatcheet.assistant.actions.isSettingsAppQuery
import com.baatcheet.assistant.actions.resolveAppQuery
import com.baatcheet.assistant.assistant.AssistantController
import com.baatcheet.assistant.core.actions.AttemptResult
import com.baatcheet.assistant.core.actions.ProofStatus
import com.baatcheet.assistant.core.actions.UndoResult
import com.baatcheet.assistant.core.actions.VerificationReport
import com.baatcheet.assistant.core.model.ActionCard
import com.baatcheet.assistant.core.model.ActionId
import com.baatcheet.assistant.core.model.Decision
import com.baatcheet.assistant.core.model.ErrorCode
import com.baatcheet.assistant.core.model.Source
import com.baatcheet.assistant.core.router.W01CommandRouter
import com.baatcheet.assistant.lab.VoiceLabClient
import com.baatcheet.assistant.speech.TtsEngine
import com.baatcheet.assistant.ui.MainActivity
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class DynamicAppsAndVisionClientTest {

    private val infinixApps: List<Pair<String, String>> = listOf(
        "com.instagram.android" to "Instagram",
        "com.android.chrome" to "Chrome",
        "com.chrome.beta" to "Chrome Beta",
        "com.whatsapp" to "WhatsApp",
        "com.whatsapp.w4b" to "WhatsApp Business",
        "com.google.android.youtube" to "YouTube",
        "com.google.android.apps.photos" to "Photos",
        "com.transsion.camera" to "Camera",
        "com.transsion.deskclock" to "Clock",
        "com.transsion.calculator" to "Calculator",
        "com.sh.smart.caller" to "Phone",
        "com.google.android.apps.messaging" to "Messages",
        "com.spotify.music" to "Spotify",
        "org.telegram.messenger" to "Telegram",
        "net.one97.paytm" to "Paytm",
        "com.phonepe.app" to "PhonePe",
        "com.google.android.apps.maps" to "Maps",
        "com.anthropic.claude" to "Claude",
        "com.google.android.gm" to "Gmail",
        "com.google.android.apps.nbu.files" to "Files",
        "com.android.settings" to "Settings"
    )

    @Test
    fun `resolveAppQuery resolves Devanagari nukta and Hinglish aliases across installed apps`() {
        assertEquals("com.instagram.android", resolveAppQuery("इंस्टाग्राम", infinixApps)?.first)
        assertEquals("com.android.chrome", resolveAppQuery("क्रोम", infinixApps)?.first)
        assertEquals("com.android.chrome", resolveAppQuery("ब्राउज़र", infinixApps)?.first)
        assertEquals("com.whatsapp", resolveAppQuery("व्हाट्सऐप", infinixApps)?.first)
        assertEquals("com.whatsapp", resolveAppQuery("व्हाट्सएप", infinixApps)?.first)
        assertEquals("com.google.android.youtube", resolveAppQuery("यूट्यूब", infinixApps)?.first)
        assertEquals("com.google.android.apps.photos", resolveAppQuery("गैलरी", infinixApps)?.first)
        assertEquals("com.google.android.apps.photos", resolveAppQuery("फ़ोटो", infinixApps)?.first)
        assertEquals("com.google.android.apps.photos", resolveAppQuery("फोटो", infinixApps)?.first)
        assertEquals("com.transsion.calculator", resolveAppQuery("कैलकुलेटर", infinixApps)?.first)
        assertEquals("com.transsion.deskclock", resolveAppQuery("घड़ी", infinixApps)?.first)
        assertEquals("com.transsion.deskclock", resolveAppQuery("अलार्म", infinixApps)?.first)
        assertEquals("com.transsion.camera", resolveAppQuery("कैमरा", infinixApps)?.first)
        assertEquals("com.sh.smart.caller", resolveAppQuery("फ़ोन", infinixApps)?.first)
        assertEquals("com.sh.smart.caller", resolveAppQuery("फोन", infinixApps)?.first)
        assertEquals("com.sh.smart.caller", resolveAppQuery("डायलर", infinixApps)?.first)
        assertEquals("com.google.android.apps.messaging", resolveAppQuery("मैसेज", infinixApps)?.first)
        assertEquals("com.google.android.apps.messaging", resolveAppQuery("संदेश", infinixApps)?.first)
        assertEquals("com.spotify.music", resolveAppQuery("स्पॉटिफ़ाई", infinixApps)?.first)
        assertEquals("org.telegram.messenger", resolveAppQuery("टेलीग्राम", infinixApps)?.first)
        assertEquals("net.one97.paytm", resolveAppQuery("पेटीएम", infinixApps)?.first)
        assertEquals("com.phonepe.app", resolveAppQuery("फोनपे", infinixApps)?.first)
        assertEquals("com.google.android.apps.maps", resolveAppQuery("मैप्स", infinixApps)?.first)
        assertEquals("com.google.android.apps.maps", resolveAppQuery("मैप", infinixApps)?.first)
        assertEquals("com.anthropic.claude", resolveAppQuery("क्लॉड", infinixApps)?.first)
        assertEquals("com.google.android.gm", resolveAppQuery("जीमेल", infinixApps)?.first)
        assertEquals("com.google.android.apps.nbu.files", resolveAppQuery("फ़ाइलें", infinixApps)?.first)
        assertEquals("com.google.android.apps.nbu.files", resolveAppQuery("फाइल", infinixApps)?.first)
        assertTrue(isSettingsAppQuery("सेटिंग्स"))
        assertTrue(isSettingsAppQuery("सेटिंग"))
        assertTrue(isSettingsAppQuery("settings"))
    }

    @Test
    fun `resolveAppQuery obeys exact then contains then prefix priority and rejects unknown apps`() {
        // Exact beats contains ("WhatsApp" over "WhatsApp Business", "Chrome" over "Chrome Beta")
        assertEquals("com.whatsapp", resolveAppQuery("whatsapp", infinixApps)?.first)
        assertEquals("com.android.chrome", resolveAppQuery("chrome", infinixApps)?.first)

        // Contains fallback when only OEM-branded label exists
        val oemGallery = listOf("com.transsion.gallery" to "AI Gallery")
        assertEquals("com.transsion.gallery", resolveAppQuery("गैलरी", oemGallery)?.first)
        assertEquals("com.transsion.gallery", resolveAppQuery("gallery", oemGallery)?.first)

        // Token prefix match
        assertEquals("com.spotify.music", resolveAppQuery("spot", infinixApps)?.first)
        assertEquals("com.instagram.android", resolveAppQuery("instag", infinixApps)?.first)

        // Strips polite filler words cleanly
        assertEquals("com.instagram.android", resolveAppQuery("इंस्टाग्राम ऐप खोलो", infinixApps)?.first)
        assertEquals("com.anthropic.claude", resolveAppQuery("open claude app", infinixApps)?.first)

        // Unknown / missing apps return null honestly
        assertNull(resolveAppQuery("NonExistentXyzApp", infinixApps))
        assertNull(resolveAppQuery("फर्जीऐप", infinixApps))
        assertNull(resolveAppQuery("   ", infinixApps))
    }

    @Test
    fun `BrainActionResult parses open_app camera_read chat and safety_blocked responses`() {
        val openAppJson = """
            {
              "ok": true,
              "connected": true,
              "action": "open_app",
              "args": {"app_name": "Instagram", "retry_count": 0, "silent": false},
              "reply": "\u0907\u0902\u0938\u094d\u091f\u093e\u0917\u094d\u0930\u093e\u092e \u0916\u094b\u0932 \u0930\u0939\u0940 \u0939\u0942\u0901\u0964",
              "reply_tts": "Instagram khol rahi hoon.",
              "detected_language": {"code": "hi", "label": "Hindi (Devanagari)"},
              "confidence": 0.94,
              "requires_confirmation": false,
              "safety_blocked": false
            }
        """.trimIndent()
        val openApp = VoiceLabClient.parseBrainActionResponse(openAppJson)
        assertTrue(openApp.ok)
        assertTrue(openApp.backendConnected)
        assertEquals("open_app", openApp.action)
        assertEquals("Instagram", openApp.args["app_name"])
        assertEquals("0", openApp.args["retry_count"])
        assertEquals("false", openApp.args["silent"])
        assertEquals("इंस्टाग्राम खोल रही हूँ।", openApp.reply)
        assertEquals("Instagram khol rahi hoon.", openApp.replyTts)
        assertEquals("Hindi (Devanagari)", openApp.detectedLangLabel)
        assertEquals(0.94f, openApp.confidence, 0.001f)
        assertFalse(openApp.safetyBlocked)

        val cameraJson = """
            {"ok":true,"action":"camera_read","args":{"question":"ye kya likha hai"},"reply":"Camera khol rahi hoon."}
        """.trimIndent()
        val cam = VoiceLabClient.parseBrainActionResponse(cameraJson)
        assertTrue(cam.ok)
        assertEquals("camera_read", cam.action)
        assertEquals("ye kya likha hai", cam.args["question"])

        val chatJson = """
            {"ok":true,"connected":true,"action":"chat","reply":"Aaj mausam suhana hai!","detected_language":"Hinglish (Roman)"}
        """.trimIndent()
        val chat = VoiceLabClient.parseBrainActionResponse(chatJson)
        assertTrue(chat.ok)
        assertEquals("chat", chat.action)
        assertEquals("Aaj mausam suhana hai!", chat.reply)
        assertEquals("Aaj mausam suhana hai!", chat.replyTts)
        assertEquals("Hinglish (Roman)", chat.detectedLangLabel)

        val blockedJson = """
            {"ok":true,"connected":true,"action":"payment","safety_blocked":true,"reply":"UPI payment aap khud karein for safety."}
        """.trimIndent()
        val blocked = VoiceLabClient.parseBrainActionResponse(blockedJson)
        assertTrue(blocked.safetyBlocked)
        assertEquals("UPI payment aap khud karein for safety.", blocked.reply)

        val errJson = """{"error":"Ollama not running"}"""
        val err = VoiceLabClient.parseBrainActionResponse(errJson)
        assertFalse(err.ok)
        assertFalse(err.backendConnected)
        assertEquals("Ollama not running", err.error)

        val bad = VoiceLabClient.parseBrainActionResponse("<<<invalid>>>")
        assertFalse(bad.ok)
        assertFalse(bad.backendConnected)
    }

    @Test
    fun `VisionReadResult parses valid responses and rejects empty or malformed payloads`() {
        val okJson = """
            {
              "ok": true,
              "text": "Paracetamol 500mg - 1 tablet after food",
              "answer": "Yeh Paracetamol 500mg ki goli hai, khane ke baad ek leni hai.",
              "answer_tts": "Yeh Paracetamol 500mg ki goli hai.",
              "detected_language": {"code": "hi-en", "label": "Hinglish (Roman)"},
              "engine": "baatcheet_ocr_v1"
            }
        """.trimIndent()
        val ok = VoiceLabClient.parseVisionReadResponse(okJson)
        assertTrue(ok.ok)
        assertEquals("Paracetamol 500mg - 1 tablet after food", ok.text)
        assertEquals("Yeh Paracetamol 500mg ki goli hai, khane ke baad ek leni hai.", ok.answer)
        assertEquals("Yeh Paracetamol 500mg ki goli hai.", ok.answerTts)
        assertEquals("Hinglish (Roman)", ok.detectedLangLabel)
        assertEquals("baatcheet_ocr_v1", ok.engine)

        val err = VoiceLabClient.parseVisionReadResponse("""{"ok":false,"error":"No text detected"}""")
        assertFalse(err.ok)
        assertEquals("No text detected", err.error)

        val bad = VoiceLabClient.parseVisionReadResponse("not json")
        assertFalse(bad.ok)

        val empty = VoiceLabClient().readImage("http://127.0.0.1:8787", ByteArray(0), "read this")
        assertFalse(empty.ok)
        assertEquals("Empty image", empty.error)
    }

    @Test
    fun `camera read intent detection brain action mapping and TrustFirewall enforcement`() {
        assertTrue(MainActivity.isCameraReadIntent("camera khol ke batao kya likha hai"))
        assertTrue(MainActivity.isCameraReadIntent("read this label"))
        assertTrue(MainActivity.isCameraReadIntent("photo khinch lo"))
        assertTrue(MainActivity.isCameraReadIntent("कैमरा से बताओ"))
        assertTrue(MainActivity.isCameraReadIntent("क्या लिखा है"))
        assertTrue(MainActivity.isCameraReadIntent("फोटो खींच दो"))
        assertFalse(MainActivity.isCameraReadIntent("open camera"))
        assertFalse(MainActivity.isCameraReadIntent("torch on karo"))

        assertEquals(ActionId.OPEN_APP, MainActivity.mapBrainActionToActionId("open_app"))
        assertEquals(ActionId.TORCH_ON, MainActivity.mapBrainActionToActionId("torch_on"))
        assertEquals(ActionId.CALL_CONTACT, MainActivity.mapBrainActionToActionId("call"))
        assertEquals(ActionId.DRAFT_SMS, MainActivity.mapBrainActionToActionId("draft_message"))
        assertEquals(ActionId.NAVIGATE_MAPS, MainActivity.mapBrainActionToActionId("navigate"))
        assertEquals(ActionId.QUERY_BATTERY_TIME_WEATHER, MainActivity.mapBrainActionToActionId("query_battery"))
        assertEquals("battery", MainActivity.normalizeBrainArgs("query_battery", emptyMap())["query_type"])
        assertEquals("time", MainActivity.normalizeBrainArgs("query_time", emptyMap())["query_type"])
        assertNull(MainActivity.mapBrainActionToActionId("camera_read"))
        assertNull(MainActivity.mapBrainActionToActionId("chat"))
        assertNull(MainActivity.mapBrainActionToActionId("unsupported"))

        // Verify handleActionCard NEVER bypasses TrustFirewall and preserves NOT_DONE truth.
        val exec = object : ActionExecutor {
            var calls = 0
            override fun execute(card: ActionCard): ExecutionOutcome {
                calls++
                return ExecutionOutcome(
                    attempt = AttemptResult.Failed(ErrorCode.ACT_01.code, "Missing"),
                    verification = VerificationReport(ProofStatus.NOT_DONE, "FakeApp isn't installed"),
                    reversible = false
                )
            }
            override fun undo(card: ActionCard, previousValue: String?) = UndoResult.NotPossible("none")
        }
        val spoken = mutableListOf<String>()
        val tts = object : TtsEngine {
            override fun speak(text: String) { spoken.add(text) }
            override fun stop() = Unit
            override fun close() = Unit
        }
        val ctrl = AssistantController(W01CommandRouter(), exec, tts)

        // Risk 4 payment from brain MUST still be denied without invoking executor
        val payCard = ActionCard("b1", ActionId.PAYMENT_OR_SENSITIVE_OPEN_ONLY, mapOf("app" to "gpay"), Source.USER_VOICE, 0.99f)
        val payUi = ctrl.handleActionCard(payCard, "pay 500")
        assertTrue(payUi.lastDecision is Decision.Deny)
        assertEquals(0, exec.calls)

        // NOT_DONE must NOT be masked by an overly optimistic Brain reply
        val missingCard = ActionCard("b2", ActionId.OPEN_APP, mapOf("app_name" to "FakeApp"), Source.USER_VOICE, 0.95f)
        val missingUi = ctrl.handleActionCard(missingCard, "open fakeapp", preferredReply = "Opened FakeApp!")
        assertEquals(ProofStatus.NOT_DONE, missingUi.proofStatus)
        assertEquals("FakeApp isn't installed", missingUi.displayMessage)
        assertNotNull(spoken.lastOrNull())
        assertEquals("FakeApp isn't installed", spoken.last())
    }

    @Test
    fun `DocGraphReadResult parses honest not_installed and vision fallback responses`() {
        val notInstalled = """
            {
              "ok": false,
              "mode": "docgraph",
              "engine_used": "null_fallback",
              "ocr_status": "not_installed",
              "docgraph_available": false,
              "raw_text": "",
              "trust_boundary": "UNTRUSTED_DATA",
              "accuracy_status": "not_measured",
              "error": "No offline OCR engine installed"
            }
        """.trimIndent()
        val r1 = VoiceLabClient.parseDocGraphReadResponse(notInstalled)
        assertFalse(r1.ok)
        assertEquals("docgraph", r1.mode)
        assertEquals("not_installed", r1.ocrStatus)
        assertFalse(r1.docGraphAvailable)
        assertEquals("UNTRUSTED_DATA", r1.trustBoundary)
        assertEquals("not_measured", r1.accuracyStatus)

        val fallback = """
            {
              "ok": true,
              "mode": "auto",
              "engine_used": "gemma3:4b-vision-fallback",
              "ocr_status": "not_installed",
              "docgraph_available": false,
              "raw_text": "",
              "reply": "Total: 240",
              "trust_boundary": "UNTRUSTED_DATA",
              "accuracy_status": "not_measured"
            }
        """.trimIndent()
        val r2 = VoiceLabClient.parseDocGraphReadResponse(fallback)
        assertTrue(r2.ok)
        assertEquals("gemma3:4b-vision-fallback", r2.engineUsed)
        assertEquals("Total: 240", r2.reply)
    }

    @Test
    fun `two-turn calling flow opens dialer then confirms spoken digits`() {
        val executedCards = mutableListOf<ActionCard>()
        val exec = object : ActionExecutor {
            override fun execute(card: ActionCard): ExecutionOutcome {
                executedCards.add(card)
                return ExecutionOutcome(
                    attempt = AttemptResult.Executed("ok"),
                    verification = VerificationReport(ProofStatus.UNKNOWN, "Opened dialer with ${card.args["phone"].orEmpty()}"),
                    reversible = false
                )
            }
            override fun undo(card: ActionCard, previousValue: String?) = UndoResult.NotPossible("none")
        }
        val ctrl = AssistantController(W01CommandRouter(), exec, ttsEngine = null)

        // Turn 1: bare call opens empty dialer and sets 25s slot
        val t1 = ctrl.handleCommand("mujhe call karna hai", Source.USER_VOICE)
        assertEquals(ProofStatus.UNKNOWN, t1.proofStatus)
        assertEquals("open_dialer", executedCards.last().args["mode"])
        assertTrue(ctrl.isAwaitingCallSlot())

        // Turn 2: spoken digits trigger Risk 2 confirmation (NEVER silent auto-dial!)
        val t2 = ctrl.handleCommand("नौ आठ सात छह पाँच चार तीन दो एक शून्य", Source.USER_VOICE)
        assertTrue(t2.awaitingApproval)
        assertEquals("9876543210", t2.lastCard?.args?.get("phone"))
        assertEquals(1, executedCards.size)

        // Turn 3: user says "Haan" -> confirmed_direct_call passed to executor
        val t3 = ctrl.handleCommand("haan", Source.USER_VOICE)
        assertFalse(t3.awaitingApproval)
        assertEquals(2, executedCards.size)
        assertEquals("9876543210", executedCards.last().args["phone"])
        assertEquals("true", executedCards.last().args["confirmed_direct_call"])
    }
}
