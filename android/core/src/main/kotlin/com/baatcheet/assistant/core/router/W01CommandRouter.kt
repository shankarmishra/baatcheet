package com.baatcheet.assistant.core.router

import com.baatcheet.assistant.core.model.ActionCard
import com.baatcheet.assistant.core.model.ActionId
import com.baatcheet.assistant.core.model.Source
import java.util.Locale
import java.util.UUID

data class ContactEntry(
    val id: String,
    val displayName: String,
    val phoneNumber: String,
    val aliases: List<String> = emptyList(),
    val isFavorite: Boolean = false,
    val recentScore: Int = 0
)

data class PersonalMemoryStore(
    val aliases: Map<String, String> = mapOf(
        "mummy" to "Sunita Devi",
        "maa" to "Sunita Devi",
        "papa" to "Rajesh Sharma",
        "office" to "Connaught Place, New Delhi",
        "ghar" to "Home"
    ),
    val preferredMessageApp: String = "whatsapp",
    val lastSong: String? = null
)

sealed interface ContactMatchResult {
    data class Exact(val contact: ContactEntry) : ContactMatchResult
    data class Ambiguous(val candidates: List<ContactEntry>) : ContactMatchResult
    data object NotFound : ContactMatchResult
}

data class RouteResult(
    val card: ActionCard,
    val clarifyQuestion: String? = null,
    val disambiguationCandidates: List<ContactEntry> = emptyList(),
    val normalizedText: String = "",
    val multiActionRemainder: String? = null
)

/**
 * Pure Kotlin W01 20-Command Fast-Lane Router.
 * Zero android.* imports. Handles Hindi (Devanagari), Hinglish, and English.
 */
class W01CommandRouter(
    private val contacts: List<ContactEntry> = defaultContacts(),
    private val memory: PersonalMemoryStore = PersonalMemoryStore(),
    private val idGenerator: () -> String = { UUID.randomUUID().toString() }
) {
    companion object {
        private const val MAX_INPUT_CHARS = 600

        /**
         * Test-only fixture contacts for pure JVM unit tests.
         * Production Android code MUST use [emptyProduction] and resolve real device contacts via ContactsContract.
         */
        fun defaultContacts(): List<ContactEntry> = listOf(
            ContactEntry("c1", "Sunita Devi", "+919876543210", aliases = listOf("mummy", "maa"), isFavorite = true, recentScore = 10),
            ContactEntry("c2", "Rajesh Sharma", "+919876543211", aliases = listOf("papa"), isFavorite = true, recentScore = 8),
            ContactEntry("c3", "Rohit Kumar", "+919876543212", recentScore = 5),
            ContactEntry("c4", "Rahul Verma", "+919876543213", recentScore = 4),
            ContactEntry("c5", "Amit Sharma", "+919876543214", recentScore = 3),
            ContactEntry("c6", "Amit Verma", "+919876543215", recentScore = 3)
        )

        /**
         * Zero-hardcode production router: contains NO fake contacts or hardcoded home/office addresses.
         */
        fun emptyProduction(): W01CommandRouter = W01CommandRouter(
            contacts = emptyList(),
            memory = PersonalMemoryStore(aliases = emptyMap())
        )

        private val DEVANAGARI_WORD_MAP: Map<String, String> = mapOf(
            "टॉर्च" to "torch",
            "टार्च" to "torch",
            "फ़्लैशलाइट" to "flashlight",
            "फ्लैशलाइट" to "flashlight",
            "लाइट" to "light",
            "ऑन" to "on",
            "ऑफ" to "off",
            "चालू" to "on",
            "जला" to "jala",
            "जलाओ" to "jala",
            "बंद" to "band",
            "बुझा" to "band",
            "करो" to "karo",
            "कर" to "karo",
            "दो" to "do",
            "दीजिए" to "do",
            "कल" to "kal",
            "आज" to "aaj",
            "सुबह" to "subah",
            "शाम" to "shaam",
            "रात" to "raat",
            "दोपहर" to "dopahar",
            "बजे" to "baje",
            "अलार्म" to "alarm",
            "टाइमर" to "timer",
            "रिमाइंडर" to "reminder",
            "याद" to "yaad",
            "दिलाना" to "dilana",
            "दिलाओ" to "dilana",
            "लगा" to "laga",
            "लगाओ" to "laga",
            "सेट" to "set",
            "मिनट" to "minute",
            "सेकंड" to "second",
            "घंटे" to "ghante",
            "घंटा" to "ghante",
            "आवाज़" to "awaaz",
            "आवाज" to "awaaz",
            "वॉल्यूम" to "volume",
            "कम" to "kam",
            "ज़्यादा" to "zyada",
            "ज्यादा" to "zyada",
            "बढ़ाओ" to "badhao",
            "घटाओ" to "ghatao",
            "साइलेंट" to "silent",
            "ब्राइटनेस" to "brightness",
            "रोशनी" to "brightness",
            "वाईफाई" to "wifi",
            "वाई-फाई" to "wifi",
            "ब्लूटूथ" to "bluetooth",
            "डेटा" to "data",
            "मोबाइल" to "mobile",
            "सेटिंग्स" to "settings",
            "सेटिंग" to "settings",
            "खोलो" to "kholo",
            "ओपन" to "open",
            "फोन" to "phone",
            "फ़ोन" to "phone",
            "कॉल" to "call",
            "मैसेज" to "message",
            "एसएमएस" to "sms",
            "व्हाट्सएप" to "whatsapp",
            "भेजो" to "bhejo",
            "भेजना" to "bhejna",
            "लिखो" to "likho",
            "बोलो" to "bolo",
            "मत" to "mat",
            "नहीं" to "nahi",
            "करना" to "karna",
            "रुको" to "ruko",
            "रद्द" to "cancel",
            "वापस" to "wapas",
            "अंडू" to "undo",
            "कैमरा" to "camera",
            "मैप्स" to "maps",
            "रास्ता" to "rasta",
            "दिखाओ" to "dikhao",
            "गाना" to "gaana",
            "संगीत" to "music",
            "चलाओ" to "chalao",
            "रोको" to "pause",
            "अगला" to "next",
            "पिछला" to "previous",
            "नोटिफिकेशन" to "notifications",
            "पढ़ो" to "padho",
            "पढ़" to "padho",
            "सुनाओ" to "sunao",
            "सर्च" to "search",
            "गूगल" to "google",
            "यूट्यूब" to "youtube",
            "कैलकुलेटर" to "calculator",
            "बैटरी" to "battery",
            "समय" to "time",
            "टाइम" to "time",
            "मौसम" to "mausam",
            "बताओ" to "batao",
            "कितनी" to "kitni",
            "कितने" to "kitne",
            "है" to "hai",
            "हैं" to "hain",
            "का" to "ka",
            "की" to "ki",
            "के" to "ke",
            "को" to "ko",
            "पर" to "pe",
            "से" to "se",
            "में" to "mein",
            "और" to "aur",
            "अगर" to "agar",
            "बारिश" to "baarish",
            "मम्मी" to "mummy",
            "पापा" to "papa",
            "घर" to "ghar",
            "ऑफिस" to "office",
            "डिलीट" to "delete",
            "लोकेशन" to "location",
            "शेयर" to "share",
            "यूपीआई" to "upi",
            "ओटीपी" to "otp",
            "पिन" to "pin",
            "पासवर्ड" to "password",
            "पेमेंट" to "payment",
            "पैसे" to "paise",
            // Hindi number words
            "एक" to "1",
            "दो" to "2",
            "तीन" to "3",
            "चार" to "4",
            "पांच" to "5",
            "पाँच" to "5",
            "छह" to "6",
            "छे" to "6",
            "सात" to "7",
            "आठ" to "8",
            "नौ" to "9",
            "दस" to "10",
            "ग्यारह" to "11",
            "बारह" to "12",
            "पंद्रह" to "15",
            "बीस" to "20",
            "तीस" to "30",
            "आधे" to "aadhe",
            "आधा" to "aadhe",
            "साढ़े" to "saadhe",
            "सवा" to "sawa",
            "पौने" to "paune",
            "डेढ़" to "dedh",
            "ढाई" to "dhai"
        )

        private val HINGLISH_NUMBER_WORDS: Map<String, Int> = mapOf(
            "ek" to 1, "one" to 1,
            "do" to 2, "two" to 2,
            "teen" to 3, "three" to 3,
            "chaar" to 4, "char" to 4, "four" to 4,
            "paanch" to 5, "panch" to 5, "five" to 5,
            "chhah" to 6, "chhe" to 6, "che" to 6, "six" to 6,
            "saat" to 7, "sat" to 7, "seven" to 7,
            "aath" to 8, "ath" to 8, "eight" to 8,
            "nau" to 9, "nine" to 9,
            "das" to 10, "ten" to 10,
            "gyarah" to 11, "eleven" to 11,
            "barah" to 12, "twelve" to 12,
            "pandrah" to 15, "fifteen" to 15,
            "bees" to 20, "twenty" to 20,
            "pachees" to 25, "twentyfive" to 25,
            "tees" to 30, "thirty" to 30,
            "chalis" to 40, "forty" to 40,
            "pachas" to 50, "fifty" to 50,
            "saath" to 60, "sixty" to 60
        )

        private val STOP_PHRASES = setOf(
            "ruko", "stop", "cancel", "cancel karo", "radd karo",
            "bas karo", "chhodo", "rehne do", "ruk jao", "abort"
        )

        private val RISK4_KEYWORDS = listOf(
            "upi", "gpay", "google pay", "phonepe", "paytm", "bhim",
            "otp", "pin", "mpin", "password", "passcode", "cvv",
            "payment", "paise bhejo", "bank transfer", "transfer money", "pay "
        )

        private val NEGATION_REGEX = Regex(
            """\b(?:mat|don'?t|do\s+not|never|nahi\s+bhejna|nahi\s+karna|mat\s+karna|mat\s+bhejna|mat\s+lagana|mat\s+kholna)\b"""
        )

        private val SELF_CORRECTION_SPLIT = Regex(
            """(?:\.{2,}|,)?\s+\b(?:nahi|sorry|matlab|actually)\b[,\s]+"""
        )
    }

    /**
     * Normalizes Hindi Devanagari + Hinglish + English text into a clean ASCII-friendly lowercase token string,
     * keeping unknown Devanagari words via simple phonetic transliteration so contact names like "रोहित" match "Rohit".
     */
    fun normalize(raw: String): String {
        val bounded = raw.trim().take(MAX_INPUT_CHARS)
        if (bounded.isEmpty()) return ""

        // Convert Devanagari digits to ASCII digits first.
        val digitsNormalized = bounded.map { ch ->
            when (ch) {
                in '०'..'९' -> ('0' + (ch - '०'))
                else -> ch
            }
        }.joinToString("")

        // Collapse word-internal apostrophes ("don't" -> "dont"), then treat JSON/code punctuation as spaces.
        val cleaned = digitsNormalized
            .replace(Regex("""(?<=\w)'(?=\w)"""), "")
            .replace(Regex("[{}\\[\\]\"'`;\\\\]"), " ")
            .replace("।", " ")
            .replace("?", " ")
            .replace("!", " ")
            .trim()

        val rawTokens = cleaned.split(Regex("\\s+")).filter { it.isNotEmpty() }
        val normalizedTokens = rawTokens.map { token ->
            val core = token.trim(',', '.', '…')
            val lower = core.lowercase(Locale.ROOT)
            val mapped = DEVANAGARI_WORD_MAP[core] ?: DEVANAGARI_WORD_MAP[lower]
            if (mapped != null) {
                mapped
            } else if (containsDevanagari(core)) {
                transliterateDevanagariToken(core)
            } else {
                // Keep trailing ellipsis hint if any
                if (token.endsWith("...")) "$lower..." else lower
            }
        }
        return normalizedTokens.joinToString(" ").trim()
    }

    fun route(rawInput: String, source: Source = Source.USER_VOICE): RouteResult {
        val bounded = rawInput.trim().take(MAX_INPUT_CHARS)
        if (bounded.isEmpty()) {
            return askResult(
                source = source,
                question = "Kuch sunayi nahi diya. Phir se bolein?",
                normalized = "",
                confidence = 0.0f
            )
        }

        val norm = normalize(bounded)
        if (norm.isEmpty()) {
            return askResult(source, "Samajh nahi aaya. Dobara bolein?", norm, 0.2f)
        }

        // 1. Stop words FIRST (Vol 2 §7: "रुको" and "cancel" handled before anything else).
        if (isStopCommand(norm)) {
            return RouteResult(
                card = ActionCard(
                    id = idGenerator(),
                    action = ActionId.STOP_CANCEL,
                    args = mapOf("trigger" to norm),
                    source = source,
                    confidence = 1.0f
                ),
                normalizedText = norm
            )
        }

        // 2. Self-correction handling ("Rahul ko call... nahi, Rohit ko") BEFORE negation check!
        val resolvedNorm = applySelfCorrection(norm)

        // 3. Negation guard ("message mat bhejna", "call mat karna", "don't send") -> safe no-op.
        if (isNegated(resolvedNorm)) {
            return RouteResult(
                card = ActionCard(
                    id = idGenerator(),
                    action = ActionId.ASK_USER,
                    args = mapOf("reason" to "negation", "input" to resolvedNorm),
                    source = source,
                    confidence = 0.95f
                ),
                clarifyQuestion = "Theek hai, kuch nahi kiya.",
                normalizedText = resolvedNorm
            )
        }

        // 4. Conditional rules are unsupported in fast-lane ("agar baarish ho toh...").
        if (resolvedNorm.startsWith("agar ") || resolvedNorm.startsWith("if ")) {
            return RouteResult(
                card = ActionCard(
                    id = idGenerator(),
                    action = ActionId.UNSUPPORTED,
                    args = mapOf("reason" to "conditional_not_supported"),
                    source = source,
                    confidence = 0.90f
                ),
                clarifyQuestion = "Shart wale commands abhi support nahi hain.",
                normalizedText = resolvedNorm
            )
        }

        // 5. Risk 4 Sensitive / Payment triggers -> PAYMENT_OR_SENSITIVE_OPEN_ONLY (TrustFirewall denies automation).
        detectRisk4(resolvedNorm, source)?.let { return it }

        // 6. Undo command ("wapas karo", "undo").
        if (Regex("""\b(?:undo|wapas|wapas karo|revert)\b""").containsMatchIn(resolvedNorm)) {
            return RouteResult(
                card = ActionCard(
                    id = idGenerator(),
                    action = ActionId.UNDO_LAST,
                    args = emptyMap(),
                    source = source,
                    confidence = 0.95f
                ),
                normalizedText = resolvedNorm
            )
        }

        // 7. Ambiguous "sab band karo" (BRN-21).
        if (resolvedNorm == "sab band karo" || resolvedNorm == "turn off everything") {
            return askResult(source, "Kya band karna hai? Torch, Wi-Fi, ya gaana?", resolvedNorm, 0.70f)
        }

        // 8. Check for multi-clause ("aur" / "and") so remainder can be surfaced cleanly.
        val multiSplit = splitMultiClause(resolvedNorm)
        val primaryClause = multiSplit.first
        val remainderClause = multiSplit.second

        val result = routeSingleClause(primaryClause, bounded, source)
        return if (remainderClause != null) {
            result.copy(multiActionRemainder = remainderClause)
        } else {
            result
        }
    }

    private fun routeSingleClause(norm: String, rawInput: String, source: Source): RouteResult {
        // Risk 3 guarded actions (Delete / Share Location / Post / Order)
        if (Regex("""\b(?:delete|hatao|mita do)\b""").containsMatchIn(norm) &&
            Regex("""\b(?:photo|photos|message|messages|file|files|all|sab)\b""").containsMatchIn(norm)
        ) {
            return RouteResult(
                card = ActionCard(
                    id = idGenerator(),
                    action = ActionId.DELETE_ITEM,
                    args = mapOf("target" to norm),
                    source = source,
                    confidence = 0.92f
                ),
                normalizedText = norm
            )
        }
        if (Regex("""\b(?:share\s+location|location\s+share|live\s+location|location\s+bhejo)\b""").containsMatchIn(norm)) {
            return RouteResult(
                card = ActionCard(
                    id = idGenerator(),
                    action = ActionId.SHARE_LOCATION,
                    args = mapOf("scope" to "live_location"),
                    source = source,
                    confidence = 0.92f
                ),
                normalizedText = norm
            )
        }
        if (Regex("""\b(?:order\s+kar|order\s+karo|pizza\s+order)\b""").containsMatchIn(norm)) {
            return RouteResult(
                card = ActionCard(
                    id = idGenerator(),
                    action = ActionId.UNSUPPORTED,
                    args = mapOf("reason" to "commerce_not_supported", "query" to norm),
                    source = source,
                    confidence = 0.88f
                ),
                clarifyQuestion = "Order karna abhi support nahi hai. Aap app khol kar khud order karein.",
                normalizedText = norm
            )
        }

        // 1. Torch ON / OFF
        if (Regex("""\b(?:torch|flashlight|light)\b""").containsMatchIn(norm)) {
            val isOff = Regex("""\b(?:off|band|close|disable)\b""").containsMatchIn(norm)
            val isOn = Regex("""\b(?:on|jala|chalao|chalu|maar|enable|start)\b""").containsMatchIn(norm)
            if (isOff || isOn) {
                return RouteResult(
                    card = ActionCard(
                        id = idGenerator(),
                        action = if (isOff) ActionId.TORCH_OFF else ActionId.TORCH_ON,
                        args = mapOf("state" to if (isOff) "off" else "on"),
                        source = source,
                        confidence = 0.97f
                    ),
                    normalizedText = norm
                )
            }
        }

        // 2. Settings Panels: Wi-Fi, Bluetooth, Mobile Data
        if (Regex("""\b(?:wifi|wi-fi)\b""").containsMatchIn(norm)) {
            return RouteResult(
                card = ActionCard(idGenerator(), ActionId.OPEN_WIFI_SETTINGS, mapOf("panel" to "wifi"), source, 0.95f),
                normalizedText = norm
            )
        }
        if (Regex("""\bbluetooth\b""").containsMatchIn(norm)) {
            return RouteResult(
                card = ActionCard(idGenerator(), ActionId.OPEN_BLUETOOTH_SETTINGS, mapOf("panel" to "bluetooth"), source, 0.95f),
                normalizedText = norm
            )
        }
        if (Regex("""\b(?:mobile\s+data|data\s+settings|internet\s+data|data\s+on|data\s+off)\b""").containsMatchIn(norm)) {
            return RouteResult(
                card = ActionCard(idGenerator(), ActionId.OPEN_DATA_SETTINGS, mapOf("panel" to "mobile_data"), source, 0.94f),
                normalizedText = norm
            )
        }

        // 3. Query Battery / Time / Weather (and alarm status query BRN-14)
        if (Regex("""\b(?:kya\s+alarm\s+laga|alarm\s+check|alarm\s+laga\s+hai)\b""").containsMatchIn(norm)) {
            return RouteResult(
                card = ActionCard(
                    id = idGenerator(),
                    action = ActionId.OPEN_APP,
                    args = mapOf("app_name" to "clock", "intent" to "check_alarms"),
                    source = source,
                    confidence = 0.90f
                ),
                normalizedText = norm
            )
        }
        if (Regex("""\b(?:battery|charge)\b""").containsMatchIn(norm)) {
            return RouteResult(
                card = ActionCard(idGenerator(), ActionId.QUERY_BATTERY_TIME_WEATHER, mapOf("query_type" to "battery"), source, 0.97f),
                normalizedText = norm
            )
        }
        if (Regex("""\b(?:mausam|weather|temperature|taapman)\b""").containsMatchIn(norm)) {
            return RouteResult(
                card = ActionCard(idGenerator(), ActionId.QUERY_BATTERY_TIME_WEATHER, mapOf("query_type" to "weather"), source, 0.95f),
                normalizedText = norm
            )
        }
        if (Regex("""\b(?:kya\s+time|time\s+hua|kitne\s+baje|what\s+time|current\s+time|samay)\b""").containsMatchIn(norm)) {
            return RouteResult(
                card = ActionCard(idGenerator(), ActionId.QUERY_BATTERY_TIME_WEATHER, mapOf("query_type" to "time"), source, 0.96f),
                normalizedText = norm
            )
        }

        // 4. DND / Silent
        if (Regex("""\b(?:dnd|do\s+not\s+disturb|silent|ringer)\b""").containsMatchIn(norm)) {
            val disable = Regex("""\b(?:off|band|disable|hatao|ringer\s+on)\b""").containsMatchIn(norm)
            return RouteResult(
                card = ActionCard(
                    id = idGenerator(),
                    action = ActionId.TOGGLE_DND,
                    args = mapOf("enabled" to (!disable).toString()),
                    source = source,
                    confidence = 0.95f
                ),
                normalizedText = norm
            )
        }

        // 5. Volume
        if (Regex("""\b(?:volume|awaaz|awaz|sound)\b""").containsMatchIn(norm)) {
            val args = extractLevelDirection(norm)
            return RouteResult(
                card = ActionCard(idGenerator(), ActionId.SET_VOLUME, args, source, 0.95f),
                normalizedText = norm
            )
        }

        // 6. Brightness
        if (Regex("""\b(?:brightness|roshni)\b""").containsMatchIn(norm)) {
            val args = extractLevelDirection(norm)
            return RouteResult(
                card = ActionCard(idGenerator(), ActionId.SET_BRIGHTNESS, args, source, 0.94f),
                normalizedText = norm
            )
        }

        // 7. Timer
        if (Regex("""\btimer\b""").containsMatchIn(norm)) {
            val seconds = extractDurationSeconds(norm)
            if (seconds == null || seconds <= 0) {
                return askResult(source, "Kitne minute ka timer lagana hai?", norm, 0.72f)
            }
            return RouteResult(
                card = ActionCard(
                    id = idGenerator(),
                    action = ActionId.SET_TIMER,
                    args = mapOf("duration_seconds" to seconds.toString()),
                    source = source,
                    confidence = 0.96f
                ),
                normalizedText = norm
            )
        }

        // 8. Reminder / Calendar (must come before Alarm because "yaad dilana" vs "alarm")
        if (Regex("""\b(?:reminder|remind|yaad\s+dilana|calendar)\b""").containsMatchIn(norm)) {
            val args = mutableMapOf<String, String>()
            extractDurationSeconds(norm)?.let { args["offset_seconds"] = it.toString() }
            extractTimeArgs(norm)?.let { args.putAll(it) }
            val title = extractReminderTitle(norm)
            args["title"] = title
            if (!args.containsKey("offset_seconds") && !args.containsKey("hour")) {
                return askResult(source, "Kis samay ka reminder set karna hai?", norm, 0.75f)
            }
            return RouteResult(
                card = ActionCard(idGenerator(), ActionId.SET_REMINDER, args, source, 0.93f),
                normalizedText = norm
            )
        }

        // 9. Alarm
        if (Regex("""\b(?:alarm|utha\s+dena|jaga\s+dena|utha\s+do)\b""").containsMatchIn(norm)) {
            val timeArgs = extractTimeArgs(norm)
            if (timeArgs == null) {
                return askResult(source, "Kitne baje ka alarm lagana hai?", norm, 0.74f)
            }
            return RouteResult(
                card = ActionCard(idGenerator(), ActionId.SET_ALARM, timeArgs, source, 0.95f),
                normalizedText = norm
            )
        }

        // 10. Read Notifications
        if (Regex("""\b(?:notification|notifications)\b""").containsMatchIn(norm) &&
            Regex("""\b(?:padho|read|sunao|batao|check|show)\b""").containsMatchIn(norm)
        ) {
            return RouteResult(
                card = ActionCard(
                    id = idGenerator(),
                    action = ActionId.READ_NOTIFICATIONS,
                    args = mapOf("otp_read_aloud" to "false"),
                    source = source,
                    confidence = 0.94f
                ),
                normalizedText = norm
            )
        }

        // 11. Web / YouTube Search
        if (Regex("""\b(?:search|khojo|dhoondo)\b""").containsMatchIn(norm)) {
            val engine = if (norm.contains("youtube")) "youtube" else "google"
            val query = extractSearchQuery(norm)
            if (query.isEmpty()) {
                return askResult(source, "Kya search karna hai?", norm, 0.72f)
            }
            return RouteResult(
                card = ActionCard(
                    id = idGenerator(),
                    action = ActionId.WEB_SEARCH,
                    args = mapOf("engine" to engine, "query" to query),
                    source = source,
                    confidence = 0.94f
                ),
                normalizedText = norm
            )
        }

        // 12. Navigate Maps
        if (Regex("""\b(?:maps|navigate|navigation|rasta|directions)\b""").containsMatchIn(norm)) {
            val dest = extractDestination(norm)
            if (dest.isEmpty()) {
                return askResult(source, "Kahan jaana hai?", norm, 0.72f)
            }
            val resolvedDest = memory.aliases[dest.lowercase(Locale.ROOT)] ?: dest
            return RouteResult(
                card = ActionCard(
                    id = idGenerator(),
                    action = ActionId.NAVIGATE_MAPS,
                    args = mapOf("destination" to resolvedDest),
                    source = source,
                    confidence = 0.94f
                ),
                normalizedText = norm
            )
        }

        // 13. Draft WhatsApp / Draft SMS
        val isWhatsApp = norm.contains("whatsapp")
        val isSms = norm.contains("sms") || norm.contains("text message")
        val isGenericMessage = Regex("""\b(?:message|bolo|likho|bhejo)\b""").containsMatchIn(norm)
        if (isWhatsApp || isSms || isGenericMessage) {
            val action = when {
                isWhatsApp -> ActionId.DRAFT_WHATSAPP
                isSms -> ActionId.DRAFT_SMS
                memory.preferredMessageApp == "whatsapp" -> ActionId.DRAFT_WHATSAPP
                else -> ActionId.DRAFT_SMS
            }
            val (recipientHint, messageText) = extractRecipientAndMessage(norm)
            if (recipientHint.isEmpty()) {
                return askResult(source, "Kisko message likhna hai?", norm, 0.72f)
            }
            return resolveContactAndBuild(
                action = action,
                recipientHint = recipientHint,
                extraArgs = mapOf(
                    "app" to if (action == ActionId.DRAFT_WHATSAPP) "whatsapp" else "sms",
                    "text" to messageText
                ),
                source = source,
                norm = norm
            )
        }

        // 14. Call Contact / Dialer / Spoken Phone Number (zero hardcode!)
        val isDialerOnly = Regex(
            """\b(?:dialer|calling\s+section|calling\s+screen|call\s+section|call\s+screen|call\s+app|dial\s+pad|dialpad|keypad)\b"""
        ).containsMatchIn(norm)
        val isCallIntent = Regex(
            """\b(?:call|phone\s+lagao|phone\s+karo|phone\s+lagana|call\s+karna|call\s+lagao|dial)\b"""
        ).containsMatchIn(norm)
        if (isDialerOnly || isCallIntent) {
            val spokenDigits = SpokenDigitParser.parse(rawInput)
            if (spokenDigits != null) {
                return RouteResult(
                    card = ActionCard(
                        id = idGenerator(),
                        action = ActionId.CALL_CONTACT,
                        args = mapOf(
                            "phone" to spokenDigits,
                            "to" to spokenDigits,
                            "mode" to "dial_number"
                        ),
                        source = source,
                        confidence = 0.96f
                    ),
                    normalizedText = norm
                )
            }
            val recipientHint = extractCallTarget(norm)
            val bareTokens = setOf(
                "use", "usse", "unhe", "him", "her", "mujhe", "mujhko", "mujhe",
                "karna", "karni", "karne", "lagana", "lagani", "lagane",
                "section", "screen", "dialer", "pad", "hai", "he", "hain",
                "open", "kholo", "khol", "do", "de", "ek", "me", "i", "want", "to", "a", "the", "app"
            )
            val hintTokens = recipientHint.split(Regex("\\s+")).filter { it.isNotBlank() }
            val isBareCall = isDialerOnly || hintTokens.isEmpty() || hintTokens.all { it in bareTokens }
            if (isBareCall) {
                return RouteResult(
                    card = ActionCard(
                        id = idGenerator(),
                        action = ActionId.CALL_CONTACT,
                        args = mapOf("mode" to "open_dialer"),
                        source = source,
                        confidence = 0.95f
                    ),
                    normalizedText = norm
                )
            }
            return resolveContactAndBuild(
                action = ActionId.CALL_CONTACT,
                recipientHint = recipientHint,
                extraArgs = emptyMap(),
                source = source,
                norm = norm
            )
        }

        // 15. Open Camera
        if (Regex("""\b(?:camera|selfie)\b""").containsMatchIn(norm)) {
            return RouteResult(
                card = ActionCard(
                    id = idGenerator(),
                    action = ActionId.OPEN_CAMERA,
                    args = mapOf("mode" to if (norm.contains("selfie")) "front" else "rear"),
                    source = source,
                    confidence = 0.96f
                ),
                normalizedText = norm
            )
        }

        // 16. Media Control
        if (Regex("""\b(?:gaana|music|song|track|wahi\s+gaana|play|pause|next|previous)\b""").containsMatchIn(norm)) {
            val cmd = when {
                norm.contains("wahi gaana") || norm.contains("phir se") || norm.contains("replay") -> {
                    if (memory.lastSong.isNullOrBlank()) {
                        return askResult(source, "Kaunsa gaana chalana hai?", norm, 0.74f)
                    }
                    "replay"
                }
                Regex("""\b(?:pause|roko|band)\b""").containsMatchIn(norm) -> "pause"
                Regex("""\b(?:next|agla|skip)\b""").containsMatchIn(norm) -> "next"
                Regex("""\b(?:previous|pichhla|back)\b""").containsMatchIn(norm) -> "previous"
                else -> "play"
            }
            val args = mutableMapOf("command" to cmd)
            if (cmd == "replay" && memory.lastSong != null) {
                args["track"] = memory.lastSong
            }
            return RouteResult(
                card = ActionCard(idGenerator(), ActionId.MEDIA_CONTROL, args, source, 0.93f),
                normalizedText = norm
            )
        }

        // 17. Open App
        if (Regex("""\b(?:kholo|open|launch|start)\b""").containsMatchIn(norm)) {
            val appName = extractAppName(norm)
            if (appName.isNotEmpty()) {
                return RouteResult(
                    card = ActionCard(
                        id = idGenerator(),
                        action = ActionId.OPEN_APP,
                        args = mapOf("app_name" to appName),
                        source = source,
                        confidence = 0.93f
                    ),
                    normalizedText = norm
                )
            }
        }

        // Fallback: ask user clearly rather than guessing (Vol 3: "samajh nahi aaya" beats wrong action).
        return askResult(
            source = source,
            question = "Samajh nahi aaya. Kya aap call, alarm, torch ya app kholna chahte hain?",
            normalized = norm,
            confidence = 0.40f
        )
    }

    private fun resolveContactAndBuild(
        action: ActionId,
        recipientHint: String,
        extraArgs: Map<String, String>,
        source: Source,
        norm: String
    ): RouteResult {
        return when (val match = resolveContact(recipientHint, contacts)) {
            is ContactMatchResult.Exact -> {
                val args = extraArgs.toMutableMap()
                args["to"] = match.contact.displayName
                args["phone"] = match.contact.phoneNumber
                if (!recipientHint.equals(match.contact.displayName, ignoreCase = true)) {
                    args["alias"] = recipientHint
                }
                RouteResult(
                    card = ActionCard(idGenerator(), action, args, source, 0.95f),
                    normalizedText = norm
                )
            }
            is ContactMatchResult.Ambiguous -> {
                val names = match.candidates.take(2).joinToString(" ya ") { it.displayName }
                RouteResult(
                    card = ActionCard(
                        id = idGenerator(),
                        action = ActionId.ASK_USER,
                        args = mapOf("slot" to "contact", "query" to recipientHint),
                        source = source,
                        confidence = 0.85f
                    ),
                    clarifyQuestion = "$names?",
                    disambiguationCandidates = match.candidates,
                    normalizedText = norm
                )
            }
            is ContactMatchResult.NotFound -> {
                // Zero-hardcode production path: when no fixture contacts are loaded,
                // pass the spoken hint straight to AndroidActionExecutor for live ContactsContract lookup.
                if (contacts.isEmpty() && action == ActionId.CALL_CONTACT && recipientHint.isNotBlank()) {
                    val args = extraArgs.toMutableMap()
                    args["to"] = recipientHint
                    return RouteResult(
                        card = ActionCard(idGenerator(), action, args, source, 0.90f),
                        normalizedText = norm
                    )
                }
                RouteResult(
                    card = ActionCard(
                        id = idGenerator(),
                        action = ActionId.ASK_USER,
                        args = mapOf("slot" to "contact_not_found", "query" to recipientHint),
                        source = source,
                        confidence = 0.70f
                    ),
                    clarifyQuestion = "$recipientHint contacts mein nahi mila. Poora naam bolein?",
                    normalizedText = norm
                )
            }
        }
    }

    /**
     * Phonetic contact resolution (Vol 2 §7): "Rohit", "रोहित", "Rohith" match;
     * multiple contacts sharing a first name (e.g. "Amit Sharma" and "Amit Verma") return Ambiguous.
     */
    fun resolveContact(rawQuery: String, list: List<ContactEntry>): ContactMatchResult {
        val cleaned = normalize(rawQuery)
            .replace(Regex("""\b(?:ko|ke|ki|to|call|phone|message|bhai|ji)\b"""), " ")
            .trim()
        if (cleaned.isEmpty()) return ContactMatchResult.NotFound

        val aliased = memory.aliases[cleaned.lowercase(Locale.ROOT)] ?: cleaned
        val queryKey = phoneticKey(aliased)

        // 1. Exact alias or exact display name match
        val exactMatches = list.filter { entry ->
            entry.displayName.equals(aliased, ignoreCase = true) ||
                entry.aliases.any { it.equals(cleaned, ignoreCase = true) }
        }
        if (exactMatches.size == 1) return ContactMatchResult.Exact(exactMatches.first())
        if (exactMatches.size > 1) return ContactMatchResult.Ambiguous(exactMatches)

        // 2. Prefix / first-name / phonetic match
        val scored = list.mapNotNull { entry ->
            val parts = entry.displayName.lowercase(Locale.ROOT).split(Regex("\\s+"))
            val fullKey = phoneticKey(entry.displayName)
            val firstKey = phoneticKey(parts.firstOrNull().orEmpty())
            val score = when {
                fullKey == queryKey -> 100
                firstKey == queryKey -> 90
                entry.displayName.lowercase(Locale.ROOT).contains(aliased.lowercase(Locale.ROOT)) -> 80
                editDistance(firstKey, queryKey) <= 1 && queryKey.length >= 4 -> 75
                else -> 0
            }
            if (score > 0) entry to score else null
        }.sortedByDescending { it.second }

        if (scored.isEmpty()) return ContactMatchResult.NotFound
        if (scored.size == 1) return ContactMatchResult.Exact(scored.first().first)

        val topScore = scored[0].second
        val topTied = scored.filter { it.second >= topScore - 5 }.map { it.first }
        return if (topTied.size > 1) {
            ContactMatchResult.Ambiguous(topTied)
        } else {
            ContactMatchResult.Exact(scored.first().first)
        }
    }

    private fun isStopCommand(norm: String): Boolean {
        if (norm in STOP_PHRASES) return true
        val firstWord = norm.split(" ").firstOrNull().orEmpty()
        return firstWord in setOf("ruko", "stop", "cancel", "abort")
    }

    private fun applySelfCorrection(norm: String): String {
        val match = SELF_CORRECTION_SPLIT.find(norm) ?: return norm
        val prefix = norm.substring(0, match.range.first).trim()
        val correction = norm.substring(match.range.last + 1).trim()
        if (correction.isEmpty()) return norm

        // If correction already contains a full verb, use it directly.
        if (Regex("""\b(?:call|phone|message|whatsapp|sms|alarm|reminder|torch|open|kholo|search)\b""").containsMatchIn(correction)) {
            return correction
        }
        // Otherwise retain verb/intent context from prefix while replacing target slot!
        return when {
            prefix.contains("call") || prefix.contains("phone") -> "call $correction"
            prefix.contains("whatsapp") -> "whatsapp $correction"
            prefix.contains("sms") -> "sms $correction"
            prefix.contains("message") -> "message $correction"
            prefix.contains("alarm") -> "alarm $correction"
            prefix.contains("reminder") -> "reminder $correction"
            else -> correction
        }
    }

    private fun isNegated(norm: String): Boolean {
        return NEGATION_REGEX.containsMatchIn(norm)
    }

    private fun detectRisk4(norm: String, source: Source): RouteResult? {
        val hit = RISK4_KEYWORDS.firstOrNull { kw ->
            if (kw.endsWith(" ")) norm.contains(kw) else Regex("""\b${Regex.escape(kw)}\b""").containsMatchIn(norm)
        } ?: return null

        val category = when {
            hit.contains("otp") -> "otp"
            hit.contains("pin") || hit.contains("password") || hit.contains("passcode") || hit.contains("cvv") -> "credential"
            else -> "payment"
        }
        val appHint = when {
            norm.contains("gpay") || norm.contains("google pay") -> "gpay"
            norm.contains("phonepe") -> "phonepe"
            norm.contains("paytm") -> "paytm"
            norm.contains("bhim") -> "bhim"
            else -> "upi"
        }
        return RouteResult(
            card = ActionCard(
                id = idGenerator(),
                action = ActionId.PAYMENT_OR_SENSITIVE_OPEN_ONLY,
                args = mapOf(
                    "sensitive_category" to category,
                    "app" to appHint,
                    "display_only" to "true"
                ),
                source = source,
                confidence = 0.99f
            ),
            normalizedText = norm
        )
    }

    private fun splitMultiClause(norm: String): Pair<String, String?> {
        val idx = norm.indexOf(" aur ")
        if (idx > 0) {
            return norm.substring(0, idx).trim() to norm.substring(idx + 5).trim()
        }
        val andIdx = norm.indexOf(" and ")
        if (andIdx > 0 && !norm.contains("do not")) {
            return norm.substring(0, andIdx).trim() to norm.substring(andIdx + 5).trim()
        }
        return norm to null
    }

    private fun extractLevelDirection(norm: String): Map<String, String> {
        val numberMatch = Regex("""\b(\d{1,3})\b""").find(norm)
        if (numberMatch != null) {
            val pct = numberMatch.groupValues[1].toInt().coerceIn(0, 100)
            return mapOf("direction" to "set", "level" to pct.toString())
        }
        return when {
            Regex("""\b(?:mute|zero)\b""").containsMatchIn(norm) -> mapOf("direction" to "mute", "level" to "0")
            Regex("""\b(?:full|max|100)\b""").containsMatchIn(norm) -> mapOf("direction" to "set", "level" to "100")
            Regex("""\b(?:kam|down|ghatao|decrease|low|lower|thodi\s+kam)\b""").containsMatchIn(norm) ->
                mapOf("direction" to "down", "step" to "1")
            else -> mapOf("direction" to "up", "step" to "1")
        }
    }

    private fun extractDurationSeconds(norm: String): Int? {
        if (norm.contains("aadhe ghante") || norm.contains("half an hour") || norm.contains("half hour")) {
            return 30 * 60
        }
        val tokens = norm.split(" ")
        var number: Int? = null
        for (tok in tokens) {
            val asInt = tok.toIntOrNull() ?: HINGLISH_NUMBER_WORDS[tok]
            if (asInt != null) {
                number = asInt
                break
            }
        }
        if (number == null) return null
        return when {
            Regex("""\b(?:second|seconds|sec)\b""").containsMatchIn(norm) -> number
            Regex("""\b(?:hour|hours|hr|ghante|ghanta)\b""").containsMatchIn(norm) -> number * 3600
            else -> number * 60
        }
    }

    private fun extractTimeArgs(norm: String): Map<String, String>? {
        val day = if (norm.contains("kal") || norm.contains("tomorrow")) "tomorrow" else "today"
        val isPmHint = Regex("""\b(?:pm|shaam|sham|raat|night|evening|dopahar)\b""").containsMatchIn(norm)
        val isAmHint = Regex("""\b(?:am|subah|morning)\b""").containsMatchIn(norm)

        // Check HH:MM first
        val colonMatch = Regex("""\b(\d{1,2}):(\d{2})\b""").find(norm)
        if (colonMatch != null) {
            var h = colonMatch.groupValues[1].toInt()
            val m = colonMatch.groupValues[2].toInt().coerceIn(0, 59)
            if (isPmHint && h in 1..11) h += 12
            if (isAmHint && h == 12) h = 0
            return mapOf(
                "hour" to h.coerceIn(0, 23).toString(),
                "minute" to m.toString(),
                "day" to day
            )
        }

        // Check Hindi/Hinglish spoken fractions ("saadhe 6", "sawa 7", "paune 8", "6 baje")
        val tokens = norm.split(" ")
        var hourNum: Int? = null
        for (tok in tokens) {
            val candidate = tok.toIntOrNull() ?: HINGLISH_NUMBER_WORDS[tok]
            if (candidate != null && candidate in 1..24) {
                hourNum = candidate
                break
            }
        }
        if (hourNum == null) return null

        var hour = hourNum
        var minute = 0
        when {
            norm.contains("saadhe") || norm.contains("sadhe") -> minute = 30
            norm.contains("sawa") -> minute = 15
            norm.contains("paune") -> {
                hour = if (hour == 1) 12 else hour - 1
                minute = 45
            }
        }
        if (isPmHint && hour in 1..11) hour += 12
        if (isAmHint && hour == 12) hour = 0
        // Default morning AM for ambiguous wake-up phrases like "paanch baje utha dena" (BRN-03)
        if (!isPmHint && !isAmHint && hour in 4..11 && (norm.contains("utha") || norm.contains("alarm"))) {
            // Keep morning hour as-is (AM)
        }
        return mapOf(
            "hour" to hour.coerceIn(0, 23).toString(),
            "minute" to minute.toString(),
            "day" to day
        )
    }

    private fun extractReminderTitle(norm: String): String {
        val cleaned = norm
            .replace(Regex("""\b(?:aadhe|ghante|baad|kal|aaj|subah|shaam|raat|baje|minute|yaad|dilana|reminder|remind|me|to|ka|ki|set|karo|lagao)\b"""), " ")
            .replace(Regex("""\b\d{1,2}(?::\d{2})?\b"""), " ")
            .replace(Regex("\\s+"), " ")
            .trim()
        return if (cleaned.isNotEmpty()) cleaned else "Reminder"
    }

    private fun extractSearchQuery(norm: String): String {
        return norm
            .replace(Regex("""\b(?:google|youtube|pe|par|on|search|karo|kholo|khojo|dhoondo)\b"""), " ")
            .replace(Regex("\\s+"), " ")
            .trim()
    }

    private fun extractDestination(norm: String): String {
        return norm
            .replace(Regex("""\b(?:google|maps|pe|par|in|on|navigate|navigation|to|ka|rasta|dikhao|batao|lagao|chalao)\b"""), " ")
            .replace(Regex("\\s+"), " ")
            .trim()
    }

    private fun extractCallTarget(norm: String): String {
        return norm
            .replace(Regex("""\b(?:ko|ke|ki|to|call|phone|lagao|karo|dial|kijiye|please|zara)\b"""), " ")
            .replace(Regex("\\s+"), " ")
            .trim()
    }

    private fun extractRecipientAndMessage(norm: String): Pair<String, String> {
        val work = norm
            .replace(Regex("""\b(?:whatsapp|sms|text|message|pe|par|mein|draft|likho|bhejo|karo|kijiye)\b"""), " ")
            .replace(Regex("\\s+"), " ")
            .trim()
        // Split on "bolo" or "ki" if present: "Mummy ko bolo late hoon"
        val boloMatch = Regex("""\b(?:ko\s+bolo|ko\s+likho|ko\s+bhejo|bolo|ki)\b""").find(work)
        return if (boloMatch != null) {
            val recipient = work.substring(0, boloMatch.range.first)
                .replace(Regex("""\b(?:ko|to)\b"""), " ")
                .trim()
            val msg = work.substring(boloMatch.range.last + 1).trim()
            recipient to msg
        } else {
            val recipient = work.replace(Regex("""\b(?:ko|to)\b"""), " ").trim()
            recipient to ""
        }
    }

    private fun extractAppName(norm: String): String {
        return norm
            .replace(Regex("""\b(?:kholo|open|launch|start|karo|app|please|zara)\b"""), " ")
            .replace(Regex("\\s+"), " ")
            .trim()
    }

    private fun askResult(
        source: Source,
        question: String,
        normalized: String,
        confidence: Float
    ): RouteResult {
        return RouteResult(
            card = ActionCard(
                id = idGenerator(),
                action = ActionId.ASK_USER,
                args = mapOf("question" to question),
                source = source,
                confidence = confidence
            ),
            clarifyQuestion = question,
            normalizedText = normalized
        )
    }

    private fun containsDevanagari(s: String): Boolean = s.any { it in '\u0900'..'\u097F' }

    /**
     * Lightweight deterministic Devanagari -> Latin phonetic transliteration for contact/name matching.
     */
    private fun transliterateDevanagariToken(token: String): String {
        val sb = StringBuilder()
        var i = 0
        while (i < token.length) {
            val ch = token[i]
            val nextIsNukta = (i + 1 < token.length && token[i + 1] == '\u093C')
            val mapped = when {
                ch == 'फ' && nextIsNukta -> {
                    i++
                    "f"
                }
                ch == 'अ' -> "a"
                ch == 'आ' || ch == 'ा' -> "a"
                ch == 'इ' || ch == 'ि' -> "i"
                ch == 'ई' || ch == 'ी' -> "i"
                ch == 'उ' || ch == 'ु' -> "u"
                ch == 'ऊ' || ch == 'ू' -> "u"
                ch == 'ए' || ch == 'े' -> "e"
                ch == 'ऐ' || ch == 'ै' -> "ai"
                ch == 'ओ' || ch == 'ो' -> "o"
                ch == 'औ' || ch == 'ौ' -> "au"
                ch == 'क' || ch == '\u0958' -> "k"
                ch == 'ख' || ch == '\u0959' -> "kh"
                ch == 'ग' || ch == '\u095A' -> "g"
                ch == 'घ' -> "gh"
                ch == 'च' -> "ch"
                ch == 'छ' -> "chh"
                ch == 'ज' || ch == '\u095B' -> "j"
                ch == 'झ' -> "jh"
                ch == 'ट' || ch == 'त' -> "t"
                ch == 'ठ' || ch == 'थ' -> "th"
                ch == 'ड' || ch == 'द' || ch == '\u095C' -> "d"
                ch == 'ढ' || ch == 'ध' || ch == '\u095D' -> "dh"
                ch == 'ण' || ch == 'न' -> "n"
                ch == 'प' -> "p"
                ch == 'फ' -> "p"
                ch == '\u095E' -> "f"
                ch == 'ब' -> "b"
                ch == 'भ' -> "bh"
                ch == 'म' -> "m"
                ch == 'य' -> "y"
                ch == 'र' -> "r"
                ch == 'ल' -> "l"
                ch == 'व' -> "v"
                ch == 'श' || ch == 'ष' || ch == 'स' -> "s"
                ch == 'ह' -> "h"
                ch == 'ं' || ch == 'ँ' -> "n"
                ch == '्' || ch == '\u093C' -> ""
                else -> ch.toString()
            }
            sb.append(mapped)
            i++
        }
        return sb.toString().lowercase(Locale.ROOT)
    }

    private fun phoneticKey(name: String): String {
        return name.lowercase(Locale.ROOT)
            .replace(Regex("[^a-z0-9]"), "")
            .replace("ph", "f")
            .replace("th", "t")
            .replace("dh", "d")
            .replace("bh", "b")
            .replace("kh", "k")
            .replace("gh", "g")
            .replace("w", "v")
            .replace("ee", "i")
            .replace("oo", "u")
            .replace(Regex("(.)\\1+"), "$1")
    }

    private fun editDistance(a: String, b: String): Int {
        val dp = IntArray(b.length + 1) { it }
        for (i in 1..a.length) {
            var prev = dp[0]
            dp[0] = i
            for (j in 1..b.length) {
                val temp = dp[j]
                val cost = if (a[i - 1] == b[j - 1]) 0 else 1
                dp[j] = minOf(dp[j] + 1, dp[j - 1] + 1, prev + cost)
                prev = temp
            }
        }
        return dp[b.length]
    }
}
