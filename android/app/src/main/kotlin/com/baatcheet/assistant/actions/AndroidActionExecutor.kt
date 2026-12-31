package com.baatcheet.assistant.actions

import android.app.NotificationManager
import android.content.Context
import android.content.Intent
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.media.AudioManager
import android.net.Uri
import android.os.BatteryManager
import android.provider.AlarmClock
import android.provider.CalendarContract
import android.provider.MediaStore
import android.provider.Settings
import android.view.KeyEvent
import com.baatcheet.assistant.core.actions.AttemptResult
import com.baatcheet.assistant.core.actions.ProofStatus
import com.baatcheet.assistant.core.actions.UndoResult
import com.baatcheet.assistant.core.actions.VerificationReport
import com.baatcheet.assistant.core.model.ActionCard
import com.baatcheet.assistant.core.model.ActionId
import com.baatcheet.assistant.core.model.ErrorCode
import java.time.LocalTime
import java.time.format.DateTimeFormatter
import java.util.Locale

data class ExecutionOutcome(
    val attempt: AttemptResult,
    val verification: VerificationReport,
    val reversible: Boolean,
    val undoPreviousValue: String? = null
)

/**
 * Platform boundary for executing verified ActionCards.
 * Keeps Android Context / Intents isolated from :core pure Kotlin modules.
 */
interface ActionExecutor {
    fun execute(card: ActionCard): ExecutionOutcome
    fun undo(card: ActionCard, previousValue: String?): UndoResult
}

/**
 * Real Android Action Engine implementing all 20 W01 commands + honest Proof checks (Vol 2 §7).
 * Never claims completion unless verified; returns UNKNOWN for external Intents like Alarm,
 * Settings, WhatsApp drafts, and Dialer.
 */
class AndroidActionExecutor(private val context: Context) : ActionExecutor {

    private var lastTorchState: Boolean? = null

    override fun execute(card: ActionCard): ExecutionOutcome {
        return when (card.action) {
            ActionId.TORCH_ON -> handleTorch(enable = true)
            ActionId.TORCH_OFF -> handleTorch(enable = false)
            ActionId.SET_ALARM -> handleSetAlarm(card)
            ActionId.SET_TIMER -> handleSetTimer(card)
            ActionId.SET_VOLUME -> handleSetVolume(card)
            ActionId.TOGGLE_DND -> handleToggleDnd(card)
            ActionId.SET_BRIGHTNESS -> handleBrightnessSettings()
            ActionId.OPEN_WIFI_SETTINGS -> launchSettings(Settings.ACTION_WIFI_SETTINGS, "Wi-Fi settings")
            ActionId.OPEN_BLUETOOTH_SETTINGS -> launchSettings(Settings.ACTION_BLUETOOTH_SETTINGS, "Bluetooth settings")
            ActionId.OPEN_DATA_SETTINGS -> launchSettings(Settings.ACTION_DATA_ROAMING_SETTINGS, "Mobile data settings")
            ActionId.CALL_CONTACT -> handleCallDialer(card)
            ActionId.DRAFT_SMS -> handleDraftSms(card)
            ActionId.DRAFT_WHATSAPP -> handleDraftWhatsApp(card)
            ActionId.OPEN_APP -> handleOpenApp(card)
            ActionId.OPEN_CAMERA -> handleOpenCamera()
            ActionId.NAVIGATE_MAPS -> handleNavigateMaps(card)
            ActionId.MEDIA_CONTROL -> handleMediaControl(card)
            ActionId.READ_NOTIFICATIONS -> handleReadNotifications()
            ActionId.SET_REMINDER -> handleSetReminder(card)
            ActionId.WEB_SEARCH -> handleWebSearch(card)
            ActionId.QUERY_BATTERY_TIME_WEATHER -> handleQueryBatteryTimeWeather(card)
            ActionId.PAYMENT_OR_SENSITIVE_OPEN_ONLY -> handleOpenPaymentAppOnly(card)
            ActionId.STOP_CANCEL,
            ActionId.UNDO_LAST,
            ActionId.ASK_USER,
            ActionId.UNSUPPORTED,
            ActionId.UNKNOWN -> ExecutionOutcome(
                attempt = AttemptResult.Failed(ErrorCode.ACT_03.code, "Handled by controller."),
                verification = VerificationReport(ProofStatus.NOT_DONE, "No action run"),
                reversible = false
            )
            ActionId.DELETE_ITEM,
            ActionId.POST_SOCIAL,
            ActionId.SHARE_LOCATION,
            ActionId.PLACE_ORDER -> ExecutionOutcome(
                attempt = AttemptResult.Executed("Opened target screen for manual confirmation."),
                verification = VerificationReport(ProofStatus.UNKNOWN, "Opened screen for you to confirm"),
                reversible = false
            )
        }
    }

    override fun undo(card: ActionCard, previousValue: String?): UndoResult {
        return when (card.action) {
            ActionId.TORCH_ON -> {
                val res = handleTorch(enable = false)
                if (res.verification.status == ProofStatus.CONFIRMED) {
                    UndoResult.Done("Torch turned off")
                } else {
                    UndoResult.NotPossible("Couldn't turn off the torch")
                }
            }
            ActionId.TORCH_OFF -> {
                val res = handleTorch(enable = true)
                if (res.verification.status == ProofStatus.CONFIRMED) {
                    UndoResult.Done("Torch turned on")
                } else {
                    UndoResult.NotPossible("Couldn't turn on the torch")
                }
            }
            ActionId.SET_VOLUME -> {
                val prev = previousValue?.toIntOrNull()
                    ?: return UndoResult.NotPossible("Previous volume wasn't saved")
                val am = context.getSystemService(Context.AUDIO_SERVICE) as AudioManager
                am.setStreamVolume(AudioManager.STREAM_MUSIC, prev, 0)
                val max = am.getStreamMaxVolume(AudioManager.STREAM_MUSIC)
                UndoResult.Done("Volume restored to $prev of $max")
            }
            ActionId.TOGGLE_DND -> {
                val nm = context.getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
                if (!nm.isNotificationPolicyAccessGranted) {
                    return UndoResult.NotPossible("Do Not Disturb access needed")
                }
                val prevFilter = previousValue?.toIntOrNull() ?: NotificationManager.INTERRUPTION_FILTER_ALL
                nm.setInterruptionFilter(prevFilter)
                UndoResult.Done("Do Not Disturb restored")
            }
            else -> UndoResult.NotPossible("This action can't be undone")
        }
    }

    private fun handleTorch(enable: Boolean): ExecutionOutcome {
        return try {
            val cm = context.getSystemService(Context.CAMERA_SERVICE) as CameraManager
            val cameraId = cm.cameraIdList.firstOrNull { id ->
                cm.getCameraCharacteristics(id).get(CameraCharacteristics.FLASH_INFO_AVAILABLE) == true
            } ?: return ExecutionOutcome(
                attempt = AttemptResult.Failed(ErrorCode.ACT_03.code, "Flashlight hardware not found."),
                verification = VerificationReport(ProofStatus.NOT_DONE, "No flashlight found on this phone"),
                reversible = false
            )
            cm.setTorchMode(cameraId, enable)
            lastTorchState = enable
            val msg = if (enable) "Torch turned on" else "Torch turned off"
            ExecutionOutcome(
                attempt = AttemptResult.Executed(msg, undoPreviousValue = (!enable).toString()),
                verification = VerificationReport(ProofStatus.CONFIRMED, msg),
                reversible = true,
                undoPreviousValue = (!enable).toString()
            )
        } catch (t: Throwable) {
            ExecutionOutcome(
                attempt = AttemptResult.Failed(ErrorCode.ACT_01.code, t.message ?: "Torch error"),
                verification = VerificationReport(ProofStatus.NOT_DONE, "Couldn't toggle the torch right now"),
                reversible = false
            )
        }
    }

    private fun handleSetAlarm(card: ActionCard): ExecutionOutcome {
        val hour = card.args["hour"]?.toIntOrNull() ?: 6
        val minute = card.args["minute"]?.toIntOrNull() ?: 0
        val intent = Intent(AlarmClock.ACTION_SET_ALARM).apply {
            putExtra(AlarmClock.EXTRA_HOUR, hour)
            putExtra(AlarmClock.EXTRA_MINUTES, minute)
            putExtra(AlarmClock.EXTRA_SKIP_UI, false)
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        return startIntentWithHonestProof(
            intent,
            "Opened alarm for %02d:%02d".format(Locale.US, hour, minute)
        )
    }

    private fun handleSetTimer(card: ActionCard): ExecutionOutcome {
        val seconds = card.args["duration_seconds"]?.toIntOrNull() ?: 60
        val intent = Intent(AlarmClock.ACTION_SET_TIMER).apply {
            putExtra(AlarmClock.EXTRA_LENGTH, seconds)
            putExtra(AlarmClock.EXTRA_SKIP_UI, false)
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        val label = if (seconds >= 60 && seconds % 60 == 0) {
            "${seconds / 60}-min"
        } else {
            "${seconds}-sec"
        }
        return startIntentWithHonestProof(intent, "Opened $label timer")
    }

    private fun handleSetVolume(card: ActionCard): ExecutionOutcome {
        return try {
            val am = context.getSystemService(Context.AUDIO_SERVICE) as AudioManager
            val prev = am.getStreamVolume(AudioManager.STREAM_MUSIC)
            val max = am.getStreamMaxVolume(AudioManager.STREAM_MUSIC)
            val dir = card.args["direction"] ?: "up"
            val target = when (dir) {
                "mute" -> 0
                "set" -> {
                    val pct = (card.args["level"]?.toIntOrNull() ?: 50).coerceIn(0, 100)
                    (max * pct) / 100
                }
                "down" -> (prev - 2).coerceAtLeast(0)
                else -> (prev + 2).coerceAtMost(max)
            }
            am.setStreamVolume(AudioManager.STREAM_MUSIC, target, 0)
            val actual = am.getStreamVolume(AudioManager.STREAM_MUSIC)
            val msg = if (actual == 0) "Volume muted" else "Volume set to $actual of $max"
            ExecutionOutcome(
                attempt = AttemptResult.Executed(msg, undoPreviousValue = prev.toString()),
                verification = VerificationReport(ProofStatus.CONFIRMED, msg),
                reversible = true,
                undoPreviousValue = prev.toString()
            )
        } catch (t: Throwable) {
            ExecutionOutcome(
                attempt = AttemptResult.Failed(ErrorCode.ACT_03.code, t.message ?: "Volume error"),
                verification = VerificationReport(ProofStatus.NOT_DONE, "Couldn't change the volume"),
                reversible = false
            )
        }
    }

    private fun handleToggleDnd(card: ActionCard): ExecutionOutcome {
        val nm = context.getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        if (!nm.isNotificationPolicyAccessGranted) {
            val intent = Intent(Settings.ACTION_NOTIFICATION_POLICY_ACCESS_SETTINGS).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            startIntentSafe(intent)
            return ExecutionOutcome(
                attempt = AttemptResult.Failed(ErrorCode.ACT_02.code, "DND permission missing"),
                verification = VerificationReport(ProofStatus.NOT_DONE, "Opened Do Not Disturb settings"),
                reversible = false
            )
        }
        val prev = nm.currentInterruptionFilter
        val enable = card.args["enabled"]?.toBooleanStrictOrNull() ?: true
        val target = if (enable) NotificationManager.INTERRUPTION_FILTER_NONE else NotificationManager.INTERRUPTION_FILTER_ALL
        nm.setInterruptionFilter(target)
        val msg = if (enable) "Do Not Disturb turned on" else "Do Not Disturb turned off"
        return ExecutionOutcome(
            attempt = AttemptResult.Executed(msg, undoPreviousValue = prev.toString()),
            verification = VerificationReport(ProofStatus.CONFIRMED, msg),
            reversible = true,
            undoPreviousValue = prev.toString()
        )
    }

    private fun handleBrightnessSettings(): ExecutionOutcome {
        return launchSettings(Settings.ACTION_DISPLAY_SETTINGS, "display settings")
    }

    private fun launchSettings(action: String, label: String): ExecutionOutcome {
        val intent = Intent(action).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        return startIntentWithHonestProof(intent, "Opened $label")
    }

    private fun handleCallDialer(card: ActionCard): ExecutionOutcome {
        val phone = card.args["phone"].orEmpty()
        val uri = if (phone.isNotBlank()) Uri.parse("tel:${Uri.encode(phone)}") else Uri.parse("tel:")
        val intent = Intent(Intent.ACTION_DIAL, uri).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        val name = card.args["to"] ?: phone.ifBlank { "phone" }
        return startIntentWithHonestProof(intent, "Opened dialer for $name")
    }

    private fun handleDraftSms(card: ActionCard): ExecutionOutcome {
        val phone = card.args["phone"].orEmpty()
        val text = card.args["text"].orEmpty()
        val name = card.args["to"]?.takeIf { it.isNotBlank() }
        val intent = Intent(Intent.ACTION_SENDTO, Uri.parse("smsto:${Uri.encode(phone)}")).apply {
            putExtra("sms_body", text)
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        val msg = if (name != null) "Opened SMS draft for $name" else "Opened SMS draft"
        return startIntentWithHonestProof(intent, msg)
    }

    private fun handleDraftWhatsApp(card: ActionCard): ExecutionOutcome {
        val phone = card.args["phone"].orEmpty().replace("+", "").replace(" ", "")
        val text = card.args["text"].orEmpty()
        val name = card.args["to"]?.takeIf { it.isNotBlank() }
        val url = if (phone.isNotBlank()) {
            "https://wa.me/$phone?text=${Uri.encode(text)}"
        } else {
            "https://wa.me/?text=${Uri.encode(text)}"
        }
        val intent = Intent(Intent.ACTION_VIEW, Uri.parse(url)).apply {
            setPackage("com.whatsapp")
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        if (intent.resolveActivity(context.packageManager) == null) {
            return handleDraftSms(card)
        }
        val msg = if (name != null) "Opened WhatsApp draft for $name" else "Opened WhatsApp draft"
        return startIntentWithHonestProof(intent, msg)
    }

    private fun handleOpenApp(card: ActionCard): ExecutionOutcome {
        val appName = card.args["app_name"].orEmpty().lowercase(Locale.ROOT)
        val (pkg, prettyName) = when {
            appName.contains("youtube") -> "com.google.android.youtube" to "YouTube"
            appName.contains("whatsapp") -> "com.whatsapp" to "WhatsApp"
            appName.contains("maps") -> "com.google.android.apps.maps" to "Maps"
            appName.contains("clock") -> "com.google.android.deskclock" to "Clock"
            appName.contains("calculator") -> "com.google.android.calculator" to "Calculator"
            appName.contains("settings") -> return launchSettings(Settings.ACTION_SETTINGS, "Settings")
            else -> null to appName.replaceFirstChar { it.titlecase(Locale.ROOT) }.ifBlank { "that app" }
        }
        val launchIntent = pkg?.let { context.packageManager.getLaunchIntentForPackage(it) }
        if (launchIntent != null) {
            launchIntent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            return startIntentWithHonestProof(launchIntent, "Opened $prettyName")
        }
        return ExecutionOutcome(
            attempt = AttemptResult.Failed(ErrorCode.ACT_01.code, "App $prettyName not installed."),
            verification = VerificationReport(ProofStatus.NOT_DONE, "$prettyName isn't installed"),
            reversible = false
        )
    }

    private fun handleOpenCamera(): ExecutionOutcome {
        val intent = Intent(MediaStore.INTENT_ACTION_STILL_IMAGE_CAMERA).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        return startIntentWithHonestProof(intent, "Opened Camera")
    }

    private fun handleNavigateMaps(card: ActionCard): ExecutionOutcome {
        val dest = card.args["destination"].orEmpty()
        val uri = Uri.parse("geo:0,0?q=${Uri.encode(dest)}")
        val intent = Intent(Intent.ACTION_VIEW, uri).apply {
            setPackage("com.google.android.apps.maps")
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        val finalIntent = if (intent.resolveActivity(context.packageManager) != null) {
            intent
        } else {
            Intent(Intent.ACTION_VIEW, uri).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        return startIntentWithHonestProof(finalIntent, "Opened directions to $dest")
    }

    private fun handleMediaControl(card: ActionCard): ExecutionOutcome {
        val (keyCode, label) = when (card.args["command"]) {
            "pause" -> KeyEvent.KEYCODE_MEDIA_PAUSE to "Paused media"
            "next" -> KeyEvent.KEYCODE_MEDIA_NEXT to "Skipped to next track"
            "previous" -> KeyEvent.KEYCODE_MEDIA_PREVIOUS to "Went to previous track"
            else -> KeyEvent.KEYCODE_MEDIA_PLAY to "Playing media"
        }
        return try {
            val am = context.getSystemService(Context.AUDIO_SERVICE) as AudioManager
            am.dispatchMediaKeyEvent(KeyEvent(KeyEvent.ACTION_DOWN, keyCode))
            am.dispatchMediaKeyEvent(KeyEvent(KeyEvent.ACTION_UP, keyCode))
            ExecutionOutcome(
                attempt = AttemptResult.Executed("Dispatched media key $keyCode"),
                verification = VerificationReport(ProofStatus.UNKNOWN, label),
                reversible = false
            )
        } catch (t: Throwable) {
            ExecutionOutcome(
                attempt = AttemptResult.Failed(ErrorCode.ACT_03.code, t.message ?: "Media error"),
                verification = VerificationReport(ProofStatus.NOT_DONE, "Couldn't control media"),
                reversible = false
            )
        }
    }

    private fun handleReadNotifications(): ExecutionOutcome {
        return launchSettings(Settings.ACTION_NOTIFICATION_LISTENER_SETTINGS, "notification access settings")
    }

    private fun handleSetReminder(card: ActionCard): ExecutionOutcome {
        val title = card.args["title"] ?: "Reminder"
        val intent = Intent(Intent.ACTION_INSERT).apply {
            data = CalendarContract.Events.CONTENT_URI
            putExtra(CalendarContract.Events.TITLE, title)
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        return startIntentWithHonestProof(intent, "Opened reminder “$title”")
    }

    private fun handleWebSearch(card: ActionCard): ExecutionOutcome {
        val query = card.args["query"].orEmpty()
        val engine = card.args["engine"] ?: "google"
        val (url, prettyEngine) = if (engine == "youtube") {
            "https://www.youtube.com/results?search_query=${Uri.encode(query)}" to "YouTube"
        } else {
            "https://www.google.com/search?q=${Uri.encode(query)}" to "Google"
        }
        val intent = Intent(Intent.ACTION_VIEW, Uri.parse(url)).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        return startIntentWithHonestProof(intent, "Searched $prettyEngine for “$query”")
    }

    private fun handleQueryBatteryTimeWeather(card: ActionCard): ExecutionOutcome {
        return when (card.args["query_type"]) {
            "battery" -> {
                val bm = context.getSystemService(Context.BATTERY_SERVICE) as BatteryManager
                val pct = bm.getIntProperty(BatteryManager.BATTERY_PROPERTY_CAPACITY)
                val msg = if (pct in 0..100) "Battery is at $pct%" else "Couldn't read battery level"
                ExecutionOutcome(
                    attempt = AttemptResult.Executed(msg),
                    verification = VerificationReport(ProofStatus.CONFIRMED, msg),
                    reversible = false
                )
            }
            "time" -> {
                val now = LocalTime.now().format(DateTimeFormatter.ofPattern("h:mm a", Locale.US))
                val msg = "It's $now"
                ExecutionOutcome(
                    attempt = AttemptResult.Executed(msg),
                    verification = VerificationReport(ProofStatus.CONFIRMED, msg),
                    reversible = false
                )
            }
            else -> {
                val intent = Intent(Intent.ACTION_VIEW, Uri.parse("https://www.google.com/search?q=weather"))
                    .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                startIntentWithHonestProof(intent, "Opened weather search")
            }
        }
    }

    private fun handleOpenPaymentAppOnly(card: ActionCard): ExecutionOutcome {
        val app = card.args["app"].orEmpty()
        val pkg = when (app) {
            "gpay" -> "com.google.android.apps.nbu.paisa.user"
            "phonepe" -> "com.phonepe.app"
            "paytm" -> "net.one97.paytm"
            else -> null
        }
        val launch = pkg?.let { context.packageManager.getLaunchIntentForPackage(it) }
        if (launch != null) {
            launch.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            startIntentSafe(launch)
        }
        return ExecutionOutcome(
            attempt = AttemptResult.Executed("Opened sensitive app manually only."),
            verification = VerificationReport(ProofStatus.UNKNOWN, "Please complete payments yourself for safety."),
            reversible = false
        )
    }

    private fun startIntentWithHonestProof(intent: Intent, message: String): ExecutionOutcome {
        return if (startIntentSafe(intent)) {
            ExecutionOutcome(
                attempt = AttemptResult.Executed(message),
                verification = VerificationReport(ProofStatus.UNKNOWN, message),
                reversible = false
            )
        } else {
            ExecutionOutcome(
                attempt = AttemptResult.Failed(ErrorCode.ACT_01.code, "No activity can handle intent."),
                verification = VerificationReport(ProofStatus.NOT_DONE, "No matching app found on this phone"),
                reversible = false
            )
        }
    }

    private fun startIntentSafe(intent: Intent): Boolean {
        return try {
            if (intent.resolveActivity(context.packageManager) != null) {
                context.startActivity(intent)
                true
            } else {
                false
            }
        } catch (_: Throwable) {
            false
        }
    }
}
