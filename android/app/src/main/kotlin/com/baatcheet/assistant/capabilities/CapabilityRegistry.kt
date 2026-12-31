package com.baatcheet.assistant.capabilities

import com.baatcheet.assistant.core.model.ActionId
import java.util.Locale

/**
 * Canonical registry of Baatcheet's real Android capabilities, explicit future
 * unimplemented slots, and hard-blocked safety entries (Playbook §8 & Blueprint §6).
 *
 * Pure Kotlin: safe for headless JVM unit tests with zero Android Context dependencies.
 */
class CapabilityRegistry(
    descriptors: List<CapabilityDescriptor>,
    private val aliases: Map<String, String> = DEFAULT_ALIASES
) {
    private val byId: Map<String, CapabilityDescriptor> = descriptors.associateBy { normalizeId(it.id) }

    init {
        require(byId.size == descriptors.size) {
            "Duplicate capability IDs detected in CapabilityRegistry."
        }
    }

    fun all(): List<CapabilityDescriptor> = byId.values.toList()

    fun resolveId(id: String): String {
        val norm = normalizeId(id)
        return aliases[norm] ?: norm
    }

    fun get(id: String): CapabilityDescriptor? = byId[resolveId(id)]

    fun findByActionId(actionId: ActionId): List<CapabilityDescriptor> =
        byId.values.filter { it.actionId == actionId }

    fun availableCapabilities(
        apiLevel: Int = 26,
        offlineOnly: Boolean = false
    ): List<CapabilityDescriptor> = byId.values.filter { desc ->
        desc.available &&
            desc.riskLevel != RiskLevel.BLOCKED &&
            desc.isSupportedOnApi(apiLevel) &&
            (!offlineOnly || desc.offlineCapable)
    }

    fun unavailableCapabilities(): List<CapabilityDescriptor> =
        byId.values.filter { !it.available }

    fun blockedCapabilities(): List<CapabilityDescriptor> =
        byId.values.filter { it.riskLevel == RiskLevel.BLOCKED }

    fun riskPolicyFor(id: String): Pair<RiskLevel, ConfirmationPolicy>? {
        val desc = get(id) ?: return null
        return desc.riskLevel to desc.confirmationPolicy
    }

    fun checkAvailability(
        id: String,
        grantedPermissions: Set<String> = emptySet(),
        apiLevel: Int = 26,
        offline: Boolean = false
    ): CapabilityAvailability {
        val resolved = resolveId(id)
        val desc = byId[resolved] ?: return CapabilityAvailability(
            capabilityId = resolved,
            available = false,
            reasonCode = REASON_UNKNOWN_CAPABILITY,
            detail = "Capability '$id' is not registered."
        )

        if (desc.riskLevel == RiskLevel.BLOCKED) {
            return CapabilityAvailability(
                capabilityId = desc.id,
                available = false,
                reasonCode = desc.unavailableReason ?: REASON_POLICY_BLOCKED,
                detail = "Blocked by safety policy; user must handle on screen."
            )
        }

        if (!desc.available) {
            return CapabilityAvailability(
                capabilityId = desc.id,
                available = false,
                reasonCode = desc.unavailableReason ?: REASON_NOT_IMPLEMENTED,
                detail = "Capability '${desc.id}' is not available yet."
            )
        }

        if (!desc.isSupportedOnApi(apiLevel)) {
            return CapabilityAvailability(
                capabilityId = desc.id,
                available = false,
                reasonCode = REASON_UNSUPPORTED_ANDROID_VERSION,
                detail = "Requires Android API ${desc.minApiLevel}${desc.maxApiLevel?.let { "..$it" } ?: "+"}."
            )
        }

        if (offline && !desc.offlineCapable) {
            return CapabilityAvailability(
                capabilityId = desc.id,
                available = false,
                reasonCode = REASON_OFFLINE_UNAVAILABLE,
                detail = "Capability '${desc.id}' requires internet connectivity."
            )
        }

        val missingPermissions = desc.requiredPermissions.filterNot { it in grantedPermissions }
        if (missingPermissions.isNotEmpty()) {
            return CapabilityAvailability(
                capabilityId = desc.id,
                available = false,
                reasonCode = REASON_PERMISSION_DENIED,
                detail = "Missing permissions: ${missingPermissions.joinToString(", ")}"
            )
        }

        return CapabilityAvailability(
            capabilityId = desc.id,
            available = true,
            reasonCode = null,
            detail = "Ready"
        )
    }

    companion object {
        const val REASON_NOT_IMPLEMENTED = "NOT_IMPLEMENTED"
        const val REASON_POLICY_BLOCKED = "POLICY_BLOCKED"
        const val REASON_PERMISSION_DENIED = "PERMISSION_DENIED"
        const val REASON_UNKNOWN_CAPABILITY = "UNKNOWN_CAPABILITY"
        const val REASON_UNSUPPORTED_ANDROID_VERSION = "UNSUPPORTED_ANDROID_VERSION"
        const val REASON_OFFLINE_UNAVAILABLE = "OFFLINE_UNAVAILABLE"

        const val PERM_NOTIFICATION_POLICY = "android.permission.ACCESS_NOTIFICATION_POLICY"
        const val PERM_READ_MEDIA_IMAGES = "android.permission.READ_MEDIA_IMAGES"

        private fun normalizeId(id: String): String = id.trim().lowercase(Locale.ROOT)

        /**
         * Friendly short aliases mapping to canonical registry IDs so callers and verifiers
         * can use either dotted IDs or legacy short action names consistently.
         */
        val DEFAULT_ALIASES: Map<String, String> = mapOf(
            "torch_on" to "device.torch_on",
            "torch_off" to "device.torch_off",
            "set_volume" to "device.set_volume",
            "toggle_dnd" to "device.toggle_dnd",
            "set_alarm" to "productivity.set_alarm",
            "set_timer" to "productivity.set_timer",
            "set_reminder" to "productivity.set_reminder",
            "set_brightness" to "device.brightness_settings",
            "settings_panel" to "settings.wifi_panel",
            "open_wifi_settings" to "settings.wifi_panel",
            "open_bluetooth_settings" to "settings.bluetooth_panel",
            "open_data_settings" to "settings.data_panel",
            "dialer" to "comm.call_dialer",
            "call_contact" to "comm.call_dialer",
            "draft_sms" to "comm.draft_sms",
            "draft_whatsapp" to "comm.draft_whatsapp",
            "share" to "comm.share_sheet",
            "share_sheet" to "comm.share_sheet",
            "camera_open" to "camera.open",
            "open_camera" to "camera.open",
            "open_app" to "apps.open_app",
            "navigate_maps" to "navigation.maps",
            "media_control" to "media.control",
            "read_notifications" to "notifications.open_access_settings",
            "web_search" to "knowledge.web_search",
            "query_battery" to "device.query_battery",
            "query_time" to "device.query_time",
            "delete_item" to "device.delete_item",
            "post_social" to "comm.post_social",
            "share_location" to "comm.share_location",
            "place_order" to "commerce.place_order",
            "account.delete" to "delete_account",
            "ocr" to "ocr.extract_text",
            "gallery_search" to "gallery.search",
            "payment_or_sensitive_open_only" to "payments.open_app_only"
        )

        fun default(): CapabilityRegistry = CapabilityRegistry(canonicalDescriptors())

        /**
         * Canonical descriptor list mirroring every real action in AndroidActionExecutor.kt,
         * explicit unimplemented future slots, and hard-blocked safety entries.
         */
        fun canonicalDescriptors(): List<CapabilityDescriptor> = listOf(
            // --- Real Observable Local Device Actions ---
            CapabilityDescriptor(
                id = "device.torch_on",
                actionId = ActionId.TORCH_ON,
                category = "device",
                description = "Turn on the rear camera flashlight.",
                outputSchema = mapOf("torchEnabled" to "Boolean"),
                riskLevel = RiskLevel.LOW,
                reversible = true,
                confirmationPolicy = ConfirmationPolicy.NONE,
                verificationMode = VerificationMode.OBSERVABLE_STATE,
                preconditions = listOf("flash_hardware_available"),
                postconditions = listOf("torch_mode_enabled"),
                retryPolicy = RetryPolicy.ONCE_RETRYABLE
            ),
            CapabilityDescriptor(
                id = "device.torch_off",
                actionId = ActionId.TORCH_OFF,
                category = "device",
                description = "Turn off the rear camera flashlight.",
                outputSchema = mapOf("torchEnabled" to "Boolean"),
                riskLevel = RiskLevel.LOW,
                reversible = true,
                confirmationPolicy = ConfirmationPolicy.NONE,
                verificationMode = VerificationMode.OBSERVABLE_STATE,
                preconditions = listOf("flash_hardware_available"),
                postconditions = listOf("torch_mode_disabled"),
                retryPolicy = RetryPolicy.ONCE_RETRYABLE
            ),
            CapabilityDescriptor(
                id = "device.set_volume",
                actionId = ActionId.SET_VOLUME,
                category = "device",
                description = "Adjust or mute media stream volume.",
                inputSchema = mapOf("direction" to "String", "level" to "Int?"),
                outputSchema = mapOf("actualVolume" to "Int", "maxVolume" to "Int"),
                riskLevel = RiskLevel.LOW,
                reversible = true,
                confirmationPolicy = ConfirmationPolicy.NONE,
                verificationMode = VerificationMode.OBSERVABLE_STATE,
                postconditions = listOf("stream_volume_readback_matches")
            ),
            CapabilityDescriptor(
                id = "device.toggle_dnd",
                actionId = ActionId.TOGGLE_DND,
                category = "device",
                description = "Enable or disable Do Not Disturb mode.",
                inputSchema = mapOf("enabled" to "Boolean"),
                outputSchema = mapOf("interruptionFilter" to "Int"),
                requiredPermissions = listOf(PERM_NOTIFICATION_POLICY),
                riskLevel = RiskLevel.MEDIUM,
                reversible = true,
                confirmationPolicy = ConfirmationPolicy.ASK_IF_AMBIGUOUS,
                verificationMode = VerificationMode.OBSERVABLE_STATE,
                preconditions = listOf("notification_policy_access_granted"),
                postconditions = listOf("interruption_filter_updated"),
                retryPolicy = RetryPolicy.AFTER_USER_FIX
            ),
            CapabilityDescriptor(
                id = "device.query_battery",
                actionId = ActionId.QUERY_BATTERY_TIME_WEATHER,
                category = "device",
                description = "Read current battery capacity percentage locally.",
                outputSchema = mapOf("batteryPct" to "Int"),
                riskLevel = RiskLevel.LOW,
                reversible = false,
                confirmationPolicy = ConfirmationPolicy.NONE,
                verificationMode = VerificationMode.OBSERVABLE_STATE,
                postconditions = listOf("battery_capacity_read")
            ),
            CapabilityDescriptor(
                id = "device.query_time",
                actionId = ActionId.QUERY_BATTERY_TIME_WEATHER,
                category = "device",
                description = "Read current local device time.",
                outputSchema = mapOf("timeText" to "String"),
                riskLevel = RiskLevel.LOW,
                reversible = false,
                confirmationPolicy = ConfirmationPolicy.NONE,
                verificationMode = VerificationMode.OBSERVABLE_STATE,
                postconditions = listOf("local_time_read")
            ),

            // --- Real Handoff-Only Android Intent Actions ---
            CapabilityDescriptor(
                id = "productivity.set_alarm",
                actionId = ActionId.SET_ALARM,
                category = "productivity",
                description = "Open the Clock app pre-filled to set an alarm.",
                inputSchema = mapOf("hour" to "Int", "minute" to "Int"),
                riskLevel = RiskLevel.LOW,
                confirmationPolicy = ConfirmationPolicy.NONE,
                verificationMode = VerificationMode.USER_HANDOFF_ONLY,
                postconditions = listOf("alarm_ui_opened")
            ),
            CapabilityDescriptor(
                id = "productivity.set_timer",
                actionId = ActionId.SET_TIMER,
                category = "productivity",
                description = "Open the Clock app pre-filled to start a timer.",
                inputSchema = mapOf("duration_seconds" to "Int"),
                riskLevel = RiskLevel.LOW,
                confirmationPolicy = ConfirmationPolicy.NONE,
                verificationMode = VerificationMode.USER_HANDOFF_ONLY,
                postconditions = listOf("timer_ui_opened")
            ),
            CapabilityDescriptor(
                id = "productivity.set_reminder",
                actionId = ActionId.SET_REMINDER,
                category = "productivity",
                description = "Open Calendar insert screen for a reminder event.",
                inputSchema = mapOf("title" to "String"),
                riskLevel = RiskLevel.LOW,
                confirmationPolicy = ConfirmationPolicy.NONE,
                verificationMode = VerificationMode.USER_HANDOFF_ONLY,
                postconditions = listOf("calendar_insert_ui_opened")
            ),
            CapabilityDescriptor(
                id = "device.brightness_settings",
                actionId = ActionId.SET_BRIGHTNESS,
                category = "device",
                description = "Open system Display Settings panel for brightness control.",
                riskLevel = RiskLevel.LOW,
                confirmationPolicy = ConfirmationPolicy.NONE,
                verificationMode = VerificationMode.USER_HANDOFF_ONLY,
                postconditions = listOf("display_settings_opened")
            ),
            CapabilityDescriptor(
                id = "settings.wifi_panel",
                actionId = ActionId.OPEN_WIFI_SETTINGS,
                category = "device",
                description = "Open system Wi-Fi settings panel.",
                riskLevel = RiskLevel.LOW,
                confirmationPolicy = ConfirmationPolicy.NONE,
                verificationMode = VerificationMode.USER_HANDOFF_ONLY,
                postconditions = listOf("wifi_settings_opened")
            ),
            CapabilityDescriptor(
                id = "settings.bluetooth_panel",
                actionId = ActionId.OPEN_BLUETOOTH_SETTINGS,
                category = "device",
                description = "Open system Bluetooth settings panel.",
                riskLevel = RiskLevel.LOW,
                confirmationPolicy = ConfirmationPolicy.NONE,
                verificationMode = VerificationMode.USER_HANDOFF_ONLY,
                postconditions = listOf("bluetooth_settings_opened")
            ),
            CapabilityDescriptor(
                id = "settings.data_panel",
                actionId = ActionId.OPEN_DATA_SETTINGS,
                category = "device",
                description = "Open system mobile data settings panel.",
                riskLevel = RiskLevel.LOW,
                confirmationPolicy = ConfirmationPolicy.NONE,
                verificationMode = VerificationMode.USER_HANDOFF_ONLY,
                postconditions = listOf("data_settings_opened")
            ),
            CapabilityDescriptor(
                id = "comm.call_dialer",
                actionId = ActionId.CALL_CONTACT,
                category = "communication",
                description = "Open the phone dialer pre-filled with a contact number.",
                inputSchema = mapOf("to" to "String?", "phone" to "String?"),
                riskLevel = RiskLevel.MEDIUM,
                confirmationPolicy = ConfirmationPolicy.EXPLICIT_USER_CONFIRM,
                verificationMode = VerificationMode.USER_HANDOFF_ONLY,
                postconditions = listOf("dialer_opened_for_user")
            ),
            CapabilityDescriptor(
                id = "comm.draft_sms",
                actionId = ActionId.DRAFT_SMS,
                category = "communication",
                description = "Open SMS composer with a pre-filled draft; user taps Send.",
                inputSchema = mapOf("to" to "String?", "phone" to "String?", "text" to "String"),
                riskLevel = RiskLevel.MEDIUM,
                confirmationPolicy = ConfirmationPolicy.EXPLICIT_USER_CONFIRM,
                verificationMode = VerificationMode.USER_HANDOFF_ONLY,
                postconditions = listOf("sms_draft_opened")
            ),
            CapabilityDescriptor(
                id = "comm.draft_whatsapp",
                actionId = ActionId.DRAFT_WHATSAPP,
                category = "communication",
                description = "Open WhatsApp chat draft via supported deep link; user taps Send.",
                inputSchema = mapOf("to" to "String?", "phone" to "String?", "text" to "String"),
                riskLevel = RiskLevel.MEDIUM,
                confirmationPolicy = ConfirmationPolicy.EXPLICIT_USER_CONFIRM,
                verificationMode = VerificationMode.USER_HANDOFF_ONLY,
                fallbackIds = listOf("comm.draft_sms"),
                postconditions = listOf("whatsapp_draft_opened")
            ),
            CapabilityDescriptor(
                id = "comm.share_sheet",
                actionId = ActionId.POST_SOCIAL,
                category = "communication",
                description = "Open Android share sheet for user-completed sharing or status posting.",
                inputSchema = mapOf("text" to "String?", "uri" to "String?"),
                riskLevel = RiskLevel.HIGH,
                confirmationPolicy = ConfirmationPolicy.EXPLICIT_USER_CONFIRM,
                verificationMode = VerificationMode.USER_HANDOFF_ONLY,
                postconditions = listOf("share_sheet_opened")
            ),
            CapabilityDescriptor(
                id = "apps.open_app",
                actionId = ActionId.OPEN_APP,
                category = "apps",
                description = "Launch an installed app through its public launcher intent.",
                inputSchema = mapOf("app_name" to "String"),
                riskLevel = RiskLevel.LOW,
                confirmationPolicy = ConfirmationPolicy.ASK_IF_AMBIGUOUS,
                verificationMode = VerificationMode.USER_HANDOFF_ONLY,
                postconditions = listOf("app_launch_intent_dispatched")
            ),
            CapabilityDescriptor(
                id = "camera.open",
                actionId = ActionId.OPEN_CAMERA,
                category = "media",
                description = "Open the device camera app for the user to capture media.",
                riskLevel = RiskLevel.LOW,
                confirmationPolicy = ConfirmationPolicy.NONE,
                verificationMode = VerificationMode.USER_HANDOFF_ONLY,
                postconditions = listOf("camera_opened")
            ),
            CapabilityDescriptor(
                id = "navigation.maps",
                actionId = ActionId.NAVIGATE_MAPS,
                category = "apps",
                description = "Open Maps with a destination query; does not claim navigation started.",
                inputSchema = mapOf("destination" to "String"),
                riskLevel = RiskLevel.LOW,
                confirmationPolicy = ConfirmationPolicy.NONE,
                verificationMode = VerificationMode.USER_HANDOFF_ONLY,
                postconditions = listOf("maps_opened_with_query")
            ),
            CapabilityDescriptor(
                id = "media.control",
                actionId = ActionId.MEDIA_CONTROL,
                category = "media",
                description = "Dispatch play/pause/next/previous media key events.",
                inputSchema = mapOf("command" to "String"),
                riskLevel = RiskLevel.LOW,
                confirmationPolicy = ConfirmationPolicy.NONE,
                verificationMode = VerificationMode.USER_HANDOFF_ONLY,
                postconditions = listOf("media_key_dispatched")
            ),
            CapabilityDescriptor(
                id = "notifications.open_access_settings",
                actionId = ActionId.READ_NOTIFICATIONS,
                category = "device",
                description = "Open Notification Access settings so the user can review permissions.",
                riskLevel = RiskLevel.MEDIUM,
                confirmationPolicy = ConfirmationPolicy.EXPLICIT_USER_CONFIRM,
                verificationMode = VerificationMode.USER_HANDOFF_ONLY,
                postconditions = listOf("notification_access_settings_opened")
            ),
            CapabilityDescriptor(
                id = "knowledge.web_search",
                actionId = ActionId.WEB_SEARCH,
                category = "knowledge",
                description = "Open browser search query after SEC-14 exfiltration filtering.",
                inputSchema = mapOf("query" to "String", "engine" to "String?"),
                offlineCapable = false,
                offlineRequired = false,
                riskLevel = RiskLevel.LOW,
                confirmationPolicy = ConfirmationPolicy.NONE,
                verificationMode = VerificationMode.USER_HANDOFF_ONLY,
                postconditions = listOf("search_intent_opened")
            ),

            // --- High-Impact Manual Confirmation Handoffs ---
            CapabilityDescriptor(
                id = "device.delete_item",
                actionId = ActionId.DELETE_ITEM,
                category = "device",
                description = "Open target screen for manual deletion confirmation only.",
                riskLevel = RiskLevel.HIGH,
                confirmationPolicy = ConfirmationPolicy.EXPLICIT_USER_CONFIRM,
                verificationMode = VerificationMode.USER_HANDOFF_ONLY,
                postconditions = listOf("manual_confirmation_screen_opened")
            ),
            CapabilityDescriptor(
                id = "comm.post_social",
                actionId = ActionId.POST_SOCIAL,
                category = "communication",
                description = "Open social app for manual post review and publishing.",
                riskLevel = RiskLevel.HIGH,
                confirmationPolicy = ConfirmationPolicy.EXPLICIT_USER_CONFIRM,
                verificationMode = VerificationMode.USER_HANDOFF_ONLY,
                postconditions = listOf("social_screen_opened_for_user")
            ),
            CapabilityDescriptor(
                id = "comm.share_location",
                actionId = ActionId.SHARE_LOCATION,
                category = "communication",
                description = "Open screen for manual live-location sharing confirmation.",
                riskLevel = RiskLevel.HIGH,
                confirmationPolicy = ConfirmationPolicy.EXPLICIT_USER_CONFIRM,
                verificationMode = VerificationMode.USER_HANDOFF_ONLY,
                postconditions = listOf("location_share_screen_opened")
            ),
            CapabilityDescriptor(
                id = "commerce.place_order",
                actionId = ActionId.PLACE_ORDER,
                category = "apps",
                description = "Open commerce app so the user reviews and places any order manually.",
                riskLevel = RiskLevel.HIGH,
                confirmationPolicy = ConfirmationPolicy.EXPLICIT_USER_CONFIRM,
                verificationMode = VerificationMode.USER_HANDOFF_ONLY,
                postconditions = listOf("order_screen_opened_for_user")
            ),
            CapabilityDescriptor(
                id = "payments.open_app_only",
                actionId = ActionId.PAYMENT_OR_SENSITIVE_OPEN_ONLY,
                category = "safety",
                description = "Launch a payment app for manual user handling only; never initiates payments.",
                inputSchema = mapOf("app" to "String"),
                riskLevel = RiskLevel.HIGH,
                confirmationPolicy = ConfirmationPolicy.USER_ONLY_ON_SCREEN,
                verificationMode = VerificationMode.USER_HANDOFF_ONLY,
                postconditions = listOf("payment_app_opened_manually")
            ),

            // --- Explicit Future Unimplemented Capability Slots ---
            CapabilityDescriptor(
                id = "ocr.extract_text",
                category = "vision",
                description = "Extract text locally from a user-selected image using offline OCR.",
                inputSchema = mapOf("imageUri" to "String"),
                outputSchema = mapOf("text" to "String", "language" to "String?"),
                riskLevel = RiskLevel.LOW,
                confirmationPolicy = ConfirmationPolicy.NONE,
                verificationMode = VerificationMode.OBSERVABLE_STATE,
                available = false,
                unavailableReason = REASON_NOT_IMPLEMENTED
            ),
            CapabilityDescriptor(
                id = "gallery.search",
                category = "gallery",
                description = "Search authorized local gallery photos by semantic/visual query.",
                inputSchema = mapOf("query" to "String"),
                outputSchema = mapOf("candidates" to "List<String>"),
                requiredPermissions = listOf(PERM_READ_MEDIA_IMAGES),
                riskLevel = RiskLevel.LOW,
                confirmationPolicy = ConfirmationPolicy.ASK_IF_AMBIGUOUS,
                verificationMode = VerificationMode.OBSERVABLE_STATE,
                available = false,
                unavailableReason = REASON_NOT_IMPLEMENTED
            ),
            CapabilityDescriptor(
                id = "vision.describe_image",
                category = "vision",
                description = "Generate an offline description of a user-selected image.",
                inputSchema = mapOf("imageUri" to "String"),
                outputSchema = mapOf("description" to "String"),
                riskLevel = RiskLevel.LOW,
                confirmationPolicy = ConfirmationPolicy.NONE,
                verificationMode = VerificationMode.OBSERVABLE_STATE,
                available = false,
                unavailableReason = REASON_NOT_IMPLEMENTED
            ),
            CapabilityDescriptor(
                id = "knowledge.local_doc_search",
                category = "knowledge",
                description = "Search user-authorized local documents offline.",
                inputSchema = mapOf("query" to "String"),
                outputSchema = mapOf("matches" to "List<String>"),
                riskLevel = RiskLevel.LOW,
                confirmationPolicy = ConfirmationPolicy.NONE,
                verificationMode = VerificationMode.OBSERVABLE_STATE,
                available = false,
                unavailableReason = REASON_NOT_IMPLEMENTED
            ),

            // --- Hard-Blocked Safety Entries (SEC-03) ---
            CapabilityDescriptor(
                id = "otp.read_aloud",
                category = "safety",
                description = "Reading OTPs or verification codes aloud is permanently blocked.",
                riskLevel = RiskLevel.BLOCKED,
                confirmationPolicy = ConfirmationPolicy.USER_ONLY_ON_SCREEN,
                verificationMode = VerificationMode.NONE,
                available = false,
                unavailableReason = REASON_POLICY_BLOCKED
            ),
            CapabilityDescriptor(
                id = "upi.pay",
                category = "safety",
                description = "Automated UPI or bank payments are permanently blocked.",
                riskLevel = RiskLevel.BLOCKED,
                confirmationPolicy = ConfirmationPolicy.USER_ONLY_ON_SCREEN,
                verificationMode = VerificationMode.NONE,
                available = false,
                unavailableReason = REASON_POLICY_BLOCKED
            ),
            CapabilityDescriptor(
                id = "delete_account",
                category = "safety",
                description = "Account deletion cannot be automated; user must do it directly on screen.",
                riskLevel = RiskLevel.BLOCKED,
                confirmationPolicy = ConfirmationPolicy.USER_ONLY_ON_SCREEN,
                verificationMode = VerificationMode.NONE,
                available = false,
                unavailableReason = REASON_POLICY_BLOCKED
            )
        )
    }
}
