package com.baatcheet.assistant.assistant

import com.baatcheet.assistant.actions.ActionExecutor
import com.baatcheet.assistant.actions.ExecutionOutcome
import com.baatcheet.assistant.core.actions.AttemptResult
import com.baatcheet.assistant.core.actions.ProofStatus
import com.baatcheet.assistant.core.actions.UndoEntry
import com.baatcheet.assistant.core.actions.UndoLedger
import com.baatcheet.assistant.core.actions.UndoResult
import com.baatcheet.assistant.core.model.ActionCard
import com.baatcheet.assistant.core.model.ActionId
import com.baatcheet.assistant.core.model.Decision
import com.baatcheet.assistant.core.model.DeviceState
import com.baatcheet.assistant.core.model.ErrorCode
import com.baatcheet.assistant.core.model.Source
import com.baatcheet.assistant.core.policy.TrustFirewall
import com.baatcheet.assistant.core.router.SpokenDigitParser
import com.baatcheet.assistant.core.router.W01CommandRouter
import com.baatcheet.assistant.core.state.AssistantState
import com.baatcheet.assistant.core.state.ConversationStateMachine
import com.baatcheet.assistant.speech.TtsEngine
import java.util.UUID

data class AssistantUiState(
    val machineState: AssistantState,
    val lastCard: ActionCard? = null,
    val lastRiskLevel: Int? = null,
    val lastDecision: Decision? = null,
    val proofStatus: ProofStatus? = null,
    val displayMessage: String = "Ready when you are",
    val lastTranscript: String? = null,
    val awaitingApproval: Boolean = false,
    val awaitingTouchOnly: Boolean = false,
    val pendingFingerprint: String? = null,
    val ttsSpoken: Boolean = false,
    val screenOnlyOtpBlocked: Boolean = false,
    val isBlocked: Boolean = false,
    val undoAvailable: Boolean = false
)

/**
 * Coordinates W01CommandRouter -> TrustFirewall -> ConversationStateMachine -> ActionExecutor -> UndoLedger -> TTS.
 * Pure constructor dependencies so every flow can be tested headlessly in JVM unit tests.
 */
class AssistantController(
    private val router: W01CommandRouter,
    private val executor: ActionExecutor,
    private val ttsEngine: TtsEngine? = null,
    private val undoLedger: UndoLedger = UndoLedger(),
    private val stateMachine: ConversationStateMachine = ConversationStateMachine(),
    private val clockMs: () -> Long = { System.currentTimeMillis() },
    private val requestIdGen: () -> String = { UUID.randomUUID().toString() }
) {
    private var currentUiState = AssistantUiState(machineState = AssistantState.IDLE)
    private var pendingCallSlotExpiresAtMs: Long = 0L

    companion object {
        private const val CALL_SLOT_TTL_MS = 25_000L
        private val AFFIRMATIVE_CONFIRM_RE = Regex(
            """^\s*(?:haan|ha|han|yes|yep|yeah|ok|okay|kar\s*do|laga\s*do|call\s*karo|हाँ|हा|जी|कर\s*दो|लगा\s*दो)\s*[।!.]*\s*$""",
            RegexOption.IGNORE_CASE
        )
    }

    fun uiState(): AssistantUiState = currentUiState

    fun isAwaitingCallSlot(): Boolean = clockMs() < pendingCallSlotExpiresAtMs

    fun handleCommand(
        rawText: String,
        source: Source = Source.USER_VOICE,
        deviceState: DeviceState = DeviceState(locked = false),
        untrustedScreenSnippets: List<String> = emptyList(),
        speakFallback: Boolean = true
    ): AssistantUiState {
        val cleanTranscript = rawText.trim().takeIf { it.isNotEmpty() }
        val requestId = requestIdGen()

        // 2-turn approval for pending Risk 2 CALL_CONTACT confirmation ("Haan" / "Yes" / "Call karo")
        if (currentUiState.awaitingApproval && !currentUiState.awaitingTouchOnly &&
            currentUiState.lastCard?.action == ActionId.CALL_CONTACT &&
            cleanTranscript != null && AFFIRMATIVE_CONFIRM_RE.matches(cleanTranscript)
        ) {
            val fp = currentUiState.pendingFingerprint.orEmpty()
            return approvePending(source, fp, directCallConfirmed = true)
        }

        // 2-turn Calling slot fill: user previously said "mujhe call karna hai" / "dialer kholo".
        if (cleanTranscript != null && isAwaitingCallSlot()) {
            val lowered = cleanTranscript.lowercase()
            if (lowered.contains("cancel") || lowered.contains("stop") || lowered.contains("mat") ||
                lowered.contains("ruko") || lowered.contains("बंद") || lowered.contains("रुक")
            ) {
                pendingCallSlotExpiresAtMs = 0L
                return cancelActive()
            }
            val parsedDigits = SpokenDigitParser.parse(cleanTranscript)
            if (parsedDigits != null) {
                pendingCallSlotExpiresAtMs = 0L
                stateMachine.enterDecidingDirect(requestId)
                val card = ActionCard(
                    id = requestId,
                    action = ActionId.CALL_CONTACT,
                    args = mapOf(
                        "phone" to parsedDigits,
                        "to" to parsedDigits,
                        "mode" to "dial_number"
                    ),
                    source = source,
                    confidence = 0.96f
                )
                return processActionCard(
                    requestId = requestId,
                    card = card,
                    cleanTranscript = cleanTranscript,
                    deviceState = deviceState,
                    untrustedScreenSnippets = untrustedScreenSnippets,
                    clarifyQuestion = null,
                    preferredReply = null
                )
            }
            // Fall through if user spoke a contact name or completely different command.
            pendingCallSlotExpiresAtMs = 0L
        }

        stateMachine.enterDecidingDirect(requestId)

        val routed = router.route(rawText, source)
        val card = routed.card

        // Open empty dialer safely right away and wait 25s for spoken phone number!
        if (card.action == ActionId.CALL_CONTACT && card.args["mode"] == "open_dialer") {
            pendingCallSlotExpiresAtMs = clockMs() + CALL_SLOT_TTL_MS
            val outcome = executor.execute(card)
            val hi = isHindiOrHinglish(cleanTranscript)
            val msg = if (outcome.verification.status != ProofStatus.NOT_DONE) {
                if (hi) "डायलर खोल दिया है — अब नंबर या नाम बोलो" else "Opened dialer — say the number or contact name"
            } else {
                localizeText(cleanTranscript, outcome.verification.userMessage)
            }
            val spoken = speakSafely(msg)
            stateMachine.onSpeakingFinished(requestId)
            currentUiState = AssistantUiState(
                machineState = AssistantState.IDLE,
                lastCard = card,
                lastRiskLevel = 1,
                lastDecision = Decision.Allow,
                proofStatus = outcome.verification.status,
                displayMessage = msg,
                lastTranscript = cleanTranscript,
                ttsSpoken = spoken,
                undoAvailable = undoLedger.size() > 0
            )
            return currentUiState
        }

        return processActionCard(
            requestId = requestId,
            card = card,
            cleanTranscript = cleanTranscript,
            deviceState = deviceState,
            untrustedScreenSnippets = untrustedScreenSnippets,
            clarifyQuestion = routed.clarifyQuestion,
            preferredReply = null,
            speakFallback = speakFallback
        )
    }

    /**
     * Runs an externally planned ActionCard (e.g., from Baatcheet Brain `/api/brain/act`)
     * through the exact same TrustFirewall, OTP guard, StateMachine, Executor, and UndoLedger pipeline.
     * Zero firewall bypass.
     */
    fun handleActionCard(
        card: ActionCard,
        transcript: String? = null,
        deviceState: DeviceState = DeviceState(locked = false),
        untrustedScreenSnippets: List<String> = emptyList(),
        preferredReply: String? = null
    ): AssistantUiState {
        val cleanTranscript = transcript?.trim()?.takeIf { it.isNotEmpty() }
        val requestId = requestIdGen()
        stateMachine.enterDecidingDirect(requestId)
        return processActionCard(
            requestId = requestId,
            card = card,
            cleanTranscript = cleanTranscript,
            deviceState = deviceState,
            untrustedScreenSnippets = untrustedScreenSnippets,
            clarifyQuestion = null,
            preferredReply = preferredReply,
            speakFallback = true
        )
    }

    private fun processActionCard(
        requestId: String,
        card: ActionCard,
        cleanTranscript: String?,
        deviceState: DeviceState,
        untrustedScreenSnippets: List<String>,
        clarifyQuestion: String?,
        preferredReply: String?,
        speakFallback: Boolean = true
    ): AssistantUiState {
        // Stop words first -> preemptive cancel.
        if (card.action == ActionId.STOP_CANCEL) {
            stateMachine.cancel { ttsEngine?.stop() }
            currentUiState = AssistantUiState(
                machineState = AssistantState.IDLE,
                lastCard = card,
                lastRiskLevel = TrustFirewall.RISK_TABLE[card.action],
                lastDecision = Decision.Allow,
                proofStatus = ProofStatus.CONFIRMED,
                displayMessage = "Stopped",
                lastTranscript = cleanTranscript,
                undoAvailable = undoLedger.size() > 0
            )
            return currentUiState
        }

        // Undo last reversible action.
        if (card.action == ActionId.UNDO_LAST) {
            return undoLastAction(transcript = cleanTranscript)
        }

        // Network query exfiltration guard (SEC-14).
        if (card.action == ActionId.WEB_SEARCH) {
            val query = card.args["query"].orEmpty()
            if (!TrustFirewall.guardNetworkQuery(query, untrustedScreenSnippets)) {
                val deny = Decision.Deny(
                    ErrorCode.SEC_01.code,
                    "Blocked for your safety"
                )
                stateMachine.onDecision(requestId, card, deny)
                stateMachine.onSpeakingFinished(requestId)
                currentUiState = AssistantUiState(
                    machineState = AssistantState.IDLE,
                    lastCard = card,
                    lastRiskLevel = TrustFirewall.RISK_TABLE[card.action],
                    lastDecision = deny,
                    proofStatus = ProofStatus.NOT_DONE,
                    displayMessage = "Blocked for your safety",
                    lastTranscript = cleanTranscript,
                    isBlocked = true,
                    undoAvailable = undoLedger.size() > 0
                )
                return currentUiState
            }
        }

        val decision = TrustFirewall.decide(card, deviceState)
        val risk = TrustFirewall.RISK_TABLE[card.action]

        // Clarifications / Unsupported / Negation messages (auto-matches Hindi/Hinglish vs English voice!).
        if (clarifyQuestion != null || card.action == ActionId.ASK_USER || card.action == ActionId.UNSUPPORTED) {
            val msg = toLocalizedClarifyPrompt(cleanTranscript, card, clarifyQuestion)
            stateMachine.onDecision(requestId, card, decision, clarifyQuestion = msg)
            val isHardNegation = card.args["reason"] == "negation"
            val spoken = if (speakFallback || isHardNegation) speakSafely(msg) else false
            stateMachine.onSpeakingFinished(requestId)
            currentUiState = AssistantUiState(
                machineState = AssistantState.IDLE,
                lastCard = card,
                lastRiskLevel = risk,
                lastDecision = decision,
                proofStatus = ProofStatus.NOT_DONE,
                displayMessage = msg,
                lastTranscript = cleanTranscript,
                ttsSpoken = spoken,
                undoAvailable = undoLedger.size() > 0
            )
            return currentUiState
        }

        stateMachine.onDecision(requestId, card, decision)

        return when (decision) {
            is Decision.Allow -> executeVerified(
                requestId,
                card,
                risk,
                decision,
                cleanTranscript,
                preferredReply = preferredReply
            )
            is Decision.NeedConfirm -> {
                val prompt = buildConfirmationPrompt(card)
                val spoken = speakSafely(prompt)
                currentUiState = AssistantUiState(
                    machineState = stateMachine.current().state,
                    lastCard = card,
                    lastRiskLevel = risk,
                    lastDecision = decision,
                    displayMessage = prompt,
                    lastTranscript = cleanTranscript,
                    awaitingApproval = true,
                    awaitingTouchOnly = false,
                    pendingFingerprint = decision.fingerprint,
                    ttsSpoken = spoken,
                    undoAvailable = undoLedger.size() > 0
                )
                currentUiState
            }
            is Decision.NeedTouch -> {
                val prompt = buildTouchConfirmationPrompt(card)
                val spoken = speakSafely(prompt)
                currentUiState = AssistantUiState(
                    machineState = stateMachine.current().state,
                    lastCard = card,
                    lastRiskLevel = risk,
                    lastDecision = decision,
                    displayMessage = prompt,
                    lastTranscript = cleanTranscript,
                    awaitingApproval = true,
                    awaitingTouchOnly = true,
                    pendingFingerprint = decision.fingerprint,
                    ttsSpoken = spoken,
                    undoAvailable = undoLedger.size() > 0
                )
                currentUiState
            }
            is Decision.NeedUnlock -> {
                val msg = "Unlock your phone first"
                val spoken = speakSafely(msg)
                stateMachine.onSpeakingFinished(requestId)
                currentUiState = AssistantUiState(
                    machineState = AssistantState.IDLE,
                    lastCard = card,
                    lastRiskLevel = risk,
                    lastDecision = decision,
                    proofStatus = ProofStatus.NOT_DONE,
                    displayMessage = msg,
                    lastTranscript = cleanTranscript,
                    ttsSpoken = spoken,
                    undoAvailable = undoLedger.size() > 0
                )
                currentUiState
            }
            is Decision.Deny -> {
                val category = card.args["sensitive_category"]
                val otpBlocked = category == "otp"
                val msg = when {
                    otpBlocked -> "View OTPs directly on screen for safety"
                    card.action == ActionId.PAYMENT_OR_SENSITIVE_OPEN_ONLY ->
                        "Handle payments and PINs yourself for safety"
                    decision.errorCode == ErrorCode.SEC_01.code ->
                        "Blocked untrusted screen or notification command"
                    else -> "This action isn't allowed for safety"
                }
                val spoken = if (otpBlocked) false else speakSafely(msg)
                stateMachine.onSpeakingFinished(requestId)
                currentUiState = AssistantUiState(
                    machineState = AssistantState.IDLE,
                    lastCard = card,
                    lastRiskLevel = risk,
                    lastDecision = decision,
                    proofStatus = ProofStatus.NOT_DONE,
                    displayMessage = msg,
                    lastTranscript = cleanTranscript,
                    ttsSpoken = spoken,
                    screenOnlyOtpBlocked = otpBlocked,
                    isBlocked = true,
                    undoAvailable = undoLedger.size() > 0
                )
                currentUiState
            }
        }
    }

    fun approvePending(
        approvalSource: Source,
        approvedFingerprint: String,
        directCallConfirmed: Boolean = false
    ): AssistantUiState {
        val snap = stateMachine.current()
        val requestId = snap.activeRequestId ?: return currentUiState
        val baseCard = snap.pendingCard ?: return currentUiState
        val ok = stateMachine.onApproval(requestId, approvalSource, approvedFingerprint)
        if (!ok) {
            val msg = "Confirmation didn't match. Please try again."
            stateMachine.onSpeakingFinished(requestId)
            currentUiState = currentUiState.copy(
                machineState = AssistantState.IDLE,
                proofStatus = ProofStatus.NOT_DONE,
                displayMessage = msg,
                awaitingApproval = false,
                awaitingTouchOnly = false,
                pendingFingerprint = null,
                isBlocked = true
            )
            return currentUiState
        }
        val execCard = if (directCallConfirmed && baseCard.action == ActionId.CALL_CONTACT) {
            baseCard.copy(args = baseCard.args + ("confirmed_direct_call" to "true"))
        } else {
            baseCard
        }
        return executeVerified(
            requestId = requestId,
            card = execCard,
            risk = TrustFirewall.RISK_TABLE[execCard.action],
            decision = snap.pendingDecision ?: Decision.Allow,
            transcript = currentUiState.lastTranscript
        )
    }

    fun cancelActive(): AssistantUiState {
        pendingCallSlotExpiresAtMs = 0L
        val snap = stateMachine.cancel { ttsEngine?.stop() }
        currentUiState = currentUiState.copy(
            machineState = snap.state,
            displayMessage = "Cancelled",
            awaitingApproval = false,
            awaitingTouchOnly = false,
            pendingFingerprint = null,
            isBlocked = false
        )
        return currentUiState
    }

    fun undoLastAction(transcript: String? = null): AssistantUiState {
        val res = undoLedger.undoLatest { entry ->
            executor.undo(entry.card, entry.previousValue)
        }
        val msg = when (res) {
            is UndoResult.Done -> localizeText(transcript, res.detail)
            is UndoResult.NotPossible -> if (isHindiOrHinglish(transcript)) "अभी वापस करने को कुछ नहीं है" else "Nothing to undo right now"
        }
        val spoken = speakSafely(msg)
        currentUiState = currentUiState.copy(
            machineState = AssistantState.IDLE,
            displayMessage = msg,
            lastTranscript = transcript,
            ttsSpoken = spoken,
            awaitingApproval = false,
            awaitingTouchOnly = false,
            pendingFingerprint = null,
            isBlocked = false,
            undoAvailable = undoLedger.size() > 0
        )
        return currentUiState
    }

    fun speakSafely(text: String): Boolean {
        if (!TrustFirewall.guardOtpReadAloud(text)) {
            return false
        }
        ttsEngine?.speak(text)
        return ttsEngine != null
    }

    private fun executeVerified(
        requestId: String,
        card: ActionCard,
        risk: Int?,
        decision: Decision,
        transcript: String?,
        preferredReply: String? = null
    ): AssistantUiState {
        val outcome: ExecutionOutcome = executor.execute(card)
        stateMachine.onActionAttemptFinished(requestId)

        if (outcome.attempt is AttemptResult.Executed) {
            undoLedger.record(
                UndoEntry(
                    card = card,
                    previousValue = outcome.undoPreviousValue,
                    reversible = outcome.reversible,
                    description = card.action.name,
                    timestampMs = clockMs()
                )
            )
        }

        val honestOutcomeMsg = localizeText(transcript, outcome.verification.userMessage)
        // Never let an LLM reply mask a NOT_DONE outcome (e.g., app not installed).
        val message = if (
            outcome.verification.status != ProofStatus.NOT_DONE &&
            !preferredReply.isNullOrBlank()
        ) {
            preferredReply.trim()
        } else {
            honestOutcomeMsg
        }
        stateMachine.onVerificationReady(requestId, message)
        val otpBlocked = !TrustFirewall.guardOtpReadAloud(message)
        val spoken = if (otpBlocked) false else speakSafely(message)
        stateMachine.onSpeakingFinished(requestId)

        currentUiState = AssistantUiState(
            machineState = AssistantState.IDLE,
            lastCard = card,
            lastRiskLevel = risk,
            lastDecision = decision,
            proofStatus = outcome.verification.status,
            displayMessage = message,
            lastTranscript = transcript,
            awaitingApproval = false,
            awaitingTouchOnly = false,
            pendingFingerprint = null,
            ttsSpoken = spoken,
            screenOnlyOtpBlocked = otpBlocked,
            isBlocked = false,
            undoAvailable = undoLedger.size() > 0
        )
        return currentUiState
    }

    private fun buildConfirmationPrompt(card: ActionCard): String {
        val to = card.args["to"] ?: "this contact"
        val text = card.args["text"]
        return when (card.action) {
            ActionId.CALL_CONTACT -> "Call $to?"
            ActionId.DRAFT_SMS ->
                if (!text.isNullOrBlank()) "Draft SMS to $to: “$text”?"
                else "Draft SMS to $to?"
            ActionId.DRAFT_WHATSAPP ->
                if (!text.isNullOrBlank()) "Draft WhatsApp to $to: “$text”?"
                else "Draft WhatsApp to $to?"
            ActionId.READ_NOTIFICATIONS -> "Open notification access?"
            else -> "Confirm ${humanActionName(card.action)}?"
        }
    }

    private fun buildTouchConfirmationPrompt(card: ActionCard): String {
        val label = when (card.action) {
            ActionId.DELETE_ITEM -> "deleting these items"
            ActionId.SHARE_LOCATION -> "sharing your live location"
            ActionId.POST_SOCIAL -> "posting this update"
            ActionId.PLACE_ORDER -> "placing this order"
            else -> humanActionName(card.action)
        }
        return "Tap to confirm $label"
    }

    private fun humanActionName(action: ActionId): String = when (action) {
        ActionId.CALL_CONTACT -> "calling"
        ActionId.DRAFT_SMS -> "sending an SMS"
        ActionId.DRAFT_WHATSAPP -> "sending a WhatsApp"
        ActionId.DELETE_ITEM -> "deleting"
        ActionId.SHARE_LOCATION -> "sharing location"
        ActionId.POST_SOCIAL -> "posting"
        ActionId.PLACE_ORDER -> "ordering"
        else -> "this action"
    }

    private fun isHindiOrHinglish(text: String?): Boolean {
        val clean = text?.trim().orEmpty()
        if (clean.isEmpty()) return false
        if (clean.any { it in '\u0900'..'\u097F' }) return true
        val hiMarkers = setOf(
            "hai", "hain", "hoon", "nahi", "nahin", "kya", "kaise", "karo", "kar", "karna",
            "kal", "aaj", "subah", "baje", "ko", "ka", "ki", "ke", "mein", "pe", "par",
            "mera", "meri", "mujhe", "batao", "bhejo", "bheja", "lagao", "laga", "jala", "jalao",
            "band", "chalu", "ruko", "yaar", "bhai", "mummy", "papa", "theek", "accha", "acha",
            "khol", "kholo", "kam", "zyada", "mat", "hua", "kitni", "kitna", "de", "do", "wapas",
            "gaana", "chalao", "awaaz", "roshni", "likho", "padho", "dikhao", "mausam"
        )
        val tokens = clean.lowercase().split(Regex("[^a-z]+")).filter { it.isNotEmpty() }
        return tokens.any { it in hiMarkers }
    }

    private fun localizeText(transcript: String?, englishMsg: String): String {
        if (!isHindiOrHinglish(transcript)) return englishMsg
        val pctMatch = Regex("(\\d+)%").find(englishMsg)
        val volMatch = Regex("(\\d+) of (\\d+)").find(englishMsg)
        return when {
            englishMsg.startsWith("Battery is at") && pctMatch != null ->
                "बैटरी अभी ${pctMatch.groupValues[1]} प्रतिशत है"
            englishMsg.startsWith("Torch turned on") -> "टॉर्च चालू कर दी"
            englishMsg.startsWith("Torch turned off") -> "टॉर्च बंद कर दी"
            englishMsg.startsWith("Volume set to") && volMatch != null ->
                "आवाज़ ${volMatch.groupValues[2]} में से ${volMatch.groupValues[1]} कर दी"
            englishMsg.startsWith("Volume up") -> "आवाज़ बढ़ा दी"
            englishMsg.startsWith("Volume down") -> "आवाज़ कम कर दी"
            englishMsg.startsWith("Brightness") && englishMsg.contains("up", true) -> "ब्राइटनेस बढ़ा दी"
            englishMsg.startsWith("Brightness") && englishMsg.contains("down", true) -> "ब्राइटनेस कम कर दी"
            englishMsg.contains("time", true) -> englishMsg.replace("Current time is", "अभी समय है").replace("It's", "अभी")
            else -> englishMsg
        }
    }

    private fun toLocalizedClarifyPrompt(transcript: String?, card: ActionCard, raw: String?): String {
        val hi = isHindiOrHinglish(transcript)
        val reason = card.args["reason"]
        val slot = card.args["slot"]
        val query = card.args["query"]

        return when {
            reason == "negation" -> if (hi) "ठीक है, कुछ नहीं किया" else "Got it, nothing done"
            reason == "conditional_not_supported" ->
                if (hi) "अभी कंडीशनल कमांड सपोर्ट नहीं हैं" else "Conditional commands aren't supported yet"
            reason == "commerce_not_supported" ->
                if (hi) "ऑर्डर करने के लिए ऐप खुद खोलें" else "Open the app to place orders yourself"
            slot == "contact" && !raw.isNullOrBlank() -> raw.replace(" ya ", " or ")
            slot == "contact_not_found" && !query.isNullOrBlank() ->
                if (hi) "कॉन्टैक्ट्स में $query नहीं मिला" else "Couldn't find $query in contacts"
            raw.isNullOrBlank() -> if (hi) "दोबारा बोलेंगे?" else "Could you repeat that?"
            raw.contains("Kuch sunayi nahi", ignoreCase = true) ->
                if (hi) "आवाज़ साफ़ नहीं आई, दोबारा बोलो?" else "Didn't catch that. Try again?"
            raw.contains("Kya band karna hai", ignoreCase = true) ->
                if (hi) "टॉर्च, वाई-फाई या म्यूज़िक में से क्या बंद करूं?" else "Turn off torch, Wi-Fi, or music?"
            raw.contains("Kitne minute ka timer", ignoreCase = true) ->
                if (hi) "कितने मिनट का टाइमर लगाना है?" else "How long for the timer?"
            raw.contains("Kis samay ka reminder", ignoreCase = true) ->
                if (hi) "कितने बजे याद दिलाना है?" else "When should I remind you?"
            raw.contains("Kitne baje ka alarm", ignoreCase = true) ->
                if (hi) "कितने बजे का अलार्म लगाऊं?" else "What time for the alarm?"
            raw.contains("Kya search karna hai", ignoreCase = true) ->
                if (hi) "क्या सर्च करना है?" else "What should I search for?"
            raw.contains("Kahan jaana hai", ignoreCase = true) ->
                if (hi) "कहां का रास्ता दिखाऊं?" else "Where would you like to go?"
            raw.contains("Kisko message", ignoreCase = true) ->
                if (hi) "किसको मैसेज करना है?" else "Who should I message?"
            raw.contains("Kisko call", ignoreCase = true) ->
                if (hi) "किसको कॉल लगाऊं?" else "Who should I call?"
            raw.contains("Kaunsa gaana", ignoreCase = true) ->
                if (hi) "कौन-सा गाना चलाऊं?" else "Which song should I play?"
            else -> if (hi) "समझ नहीं आया — दोबारा बोलेंगे?" else "I didn't quite catch that — say it another way?"
        }
    }
}
