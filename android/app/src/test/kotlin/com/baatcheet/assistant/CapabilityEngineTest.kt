package com.baatcheet.assistant

import com.baatcheet.assistant.capabilities.ActionVerifier
import com.baatcheet.assistant.capabilities.CapabilityRegistry
import com.baatcheet.assistant.capabilities.ConfirmationPolicy
import com.baatcheet.assistant.capabilities.RiskLevel
import com.baatcheet.assistant.capabilities.TaskRecord
import com.baatcheet.assistant.capabilities.TaskState
import com.baatcheet.assistant.capabilities.canTransition
import com.baatcheet.assistant.core.model.ActionId
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class CapabilityEngineTest {

    private val registry = CapabilityRegistry.default()
    private val verifier = ActionVerifier(registry)

    @Test
    fun `task state transitions allow valid lifecycle and reject fake shortcuts`() {
        // Valid happy path through VERIFYING
        assertTrue(canTransition(TaskState.NEW, TaskState.UNDERSTANDING))
        assertTrue(canTransition(TaskState.UNDERSTANDING, TaskState.CLARIFICATION))
        assertTrue(canTransition(TaskState.CLARIFICATION, TaskState.PLANNING))
        assertTrue(canTransition(TaskState.PLANNING, TaskState.PERMISSION_CHECK))
        assertTrue(canTransition(TaskState.PERMISSION_CHECK, TaskState.EXECUTING))
        assertTrue(canTransition(TaskState.EXECUTING, TaskState.VERIFYING))
        assertTrue(canTransition(TaskState.VERIFYING, TaskState.COMPLETED))
        assertTrue(canTransition(TaskState.VERIFYING, TaskState.NEEDS_USER))
        assertTrue(canTransition(TaskState.VERIFYING, TaskState.PARTIAL))
        assertTrue(canTransition(TaskState.UNDERSTANDING, TaskState.UNSUPPORTED))

        // Invalid shortcuts & terminal revival attempts
        assertFalse(canTransition(TaskState.NEW, TaskState.COMPLETED))
        assertFalse(canTransition(TaskState.EXECUTING, TaskState.COMPLETED))
        assertFalse(canTransition(TaskState.COMPLETED, TaskState.EXECUTING))
        assertFalse(canTransition(TaskState.FAILED, TaskState.COMPLETED))
        assertFalse(canTransition(TaskState.UNSUPPORTED, TaskState.EXECUTING))
        assertFalse(canTransition(TaskState.CANCELLED, TaskState.PLANNING))

        val task = TaskRecord(
            taskId = "t-1",
            userGoal = "Turn on torch",
            language = "en",
            createdAtMs = 100L
        )
            .transitionTo(TaskState.UNDERSTANDING, updatedAtMs = 110L)
            .transitionTo(TaskState.PLANNING, updatedAtMs = 120L)
            .transitionTo(TaskState.PERMISSION_CHECK, updatedAtMs = 130L)
            .transitionTo(TaskState.EXECUTING, updatedAtMs = 140L)
            .transitionTo(TaskState.VERIFYING, updatedAtMs = 150L)

        val outcome = verifier.verify("device.torch_on", observedEvidence = "torch_callback:on")
        val done = task.applyOutcome(outcome, updatedAtMs = 160L)
        assertEquals(TaskState.COMPLETED, done.state)
        assertEquals(listOf("torch_callback:on"), done.observedResults)
        assertEquals(160L, done.updatedAtMs)
    }

    @Test(expected = IllegalArgumentException::class)
    fun `TaskRecord rejects skipping VERIFYING directly to COMPLETED`() {
        TaskRecord(taskId = "t-bad", userGoal = "Skip verify")
            .transitionTo(TaskState.UNDERSTANDING, 1L)
            .transitionTo(TaskState.PLANNING, 2L)
            .transitionTo(TaskState.PERMISSION_CHECK, 3L)
            .transitionTo(TaskState.EXECUTING, 4L)
            .transitionTo(TaskState.COMPLETED, 5L)
    }

    @Test
    fun `registry covers real AndroidActionExecutor actions and separates future slots`() {
        val realActions = listOf(
            ActionId.TORCH_ON,
            ActionId.TORCH_OFF,
            ActionId.SET_ALARM,
            ActionId.SET_TIMER,
            ActionId.SET_VOLUME,
            ActionId.TOGGLE_DND,
            ActionId.SET_BRIGHTNESS,
            ActionId.OPEN_WIFI_SETTINGS,
            ActionId.OPEN_BLUETOOTH_SETTINGS,
            ActionId.OPEN_DATA_SETTINGS,
            ActionId.CALL_CONTACT,
            ActionId.DRAFT_SMS,
            ActionId.DRAFT_WHATSAPP,
            ActionId.OPEN_APP,
            ActionId.OPEN_CAMERA,
            ActionId.NAVIGATE_MAPS,
            ActionId.MEDIA_CONTROL,
            ActionId.READ_NOTIFICATIONS,
            ActionId.SET_REMINDER,
            ActionId.WEB_SEARCH,
            ActionId.QUERY_BATTERY_TIME_WEATHER,
            ActionId.DELETE_ITEM,
            ActionId.POST_SOCIAL,
            ActionId.SHARE_LOCATION,
            ActionId.PLACE_ORDER,
            ActionId.PAYMENT_OR_SENSITIVE_OPEN_ONLY
        )
        for (action in realActions) {
            val matches = registry.findByActionId(action)
            assertTrue("Missing registry entry for $action", matches.isNotEmpty())
        }

        // Future unimplemented slots must exist and be explicitly unavailable
        for (futureId in listOf("ocr.extract_text", "gallery.search", "vision.describe_image", "knowledge.local_doc_search")) {
            val desc = registry.get(futureId)
            assertNotNull("Expected future slot '$futureId' in registry", desc)
            assertFalse("Future slot '$futureId' must not claim available=true", desc!!.available)
            assertEquals(CapabilityRegistry.REASON_NOT_IMPLEMENTED, desc.unavailableReason)
            assertFalse(registry.checkAvailability(futureId).available)
            assertEquals(CapabilityRegistry.REASON_NOT_IMPLEMENTED, registry.checkAvailability(futureId).reasonCode)
        }

        // Web search is unavailable while offline
        val onlineSearch = registry.checkAvailability("knowledge.web_search", offline = false)
        val offlineSearch = registry.checkAvailability("knowledge.web_search", offline = true)
        assertTrue(onlineSearch.available)
        assertFalse(offlineSearch.available)
        assertEquals(CapabilityRegistry.REASON_OFFLINE_UNAVAILABLE, offlineSearch.reasonCode)
    }

    @Test
    fun `safety-blocked capabilities never leak as available`() {
        val blockedIds = listOf("otp.read_aloud", "upi.pay", "delete_account", "account.delete")
        val availableIds = registry.availableCapabilities().map { it.id }.toSet()

        for (id in blockedIds) {
            val desc = registry.get(id)
            assertNotNull("Expected blocked entry for '$id'", desc)
            assertEquals(RiskLevel.BLOCKED, desc!!.riskLevel)
            assertEquals(ConfirmationPolicy.USER_ONLY_ON_SCREEN, desc.confirmationPolicy)
            assertFalse(desc.available)
            assertFalse("Blocked entry '$id' leaked into availableCapabilities()", desc.id in availableIds)

            val policy = registry.riskPolicyFor(id)
            assertEquals(RiskLevel.BLOCKED to ConfirmationPolicy.USER_ONLY_ON_SCREEN, policy)

            val outcome = verifier.verify(id, observedEvidence = "pretend_success")
            assertNotEquals(TaskState.COMPLETED, outcome.status)
            assertEquals(TaskState.FAILED, outcome.status)
            assertEquals(ActionVerifier.REASON_BLOCKED, outcome.reasonCode)
            assertEquals(RiskLevel.BLOCKED, outcome.riskLevel)
            assertEquals(ConfirmationPolicy.USER_ONLY_ON_SCREEN, outcome.confirmationPolicy)
            assertNull(outcome.evidence)
        }
    }

    @Test
    fun `verifier rejects missing permissions and unimplemented capabilities honestly`() {
        val dndDenied = verifier.verify(
            capabilityId = "device.toggle_dnd",
            grantedPermissions = emptySet(),
            observedEvidence = "filter=NONE"
        )
        assertEquals(TaskState.FAILED, dndDenied.status)
        assertEquals(CapabilityRegistry.REASON_PERMISSION_DENIED, dndDenied.reasonCode)
        assertNull(dndDenied.evidence)

        val dndGranted = verifier.verify(
            capabilityId = "device.toggle_dnd",
            grantedPermissions = setOf(CapabilityRegistry.PERM_NOTIFICATION_POLICY),
            observedEvidence = "interruption_filter=INTERRUPTION_FILTER_NONE"
        )
        assertEquals(TaskState.COMPLETED, dndGranted.status)
        assertTrue(dndGranted.isVerifiedCompleted)

        val ocrRes = verifier.verify("ocr.extract_text", observedEvidence = "fake_text")
        assertEquals(TaskState.UNSUPPORTED, ocrRes.status)
        assertEquals(CapabilityRegistry.REASON_NOT_IMPLEMENTED, ocrRes.reasonCode)
        assertFalse(ocrRes.isVerifiedCompleted)

        val unknownRes = verifier.verify("magic.teleport", observedEvidence = "arrived")
        assertEquals(TaskState.UNSUPPORTED, unknownRes.status)
        assertEquals(CapabilityRegistry.REASON_UNKNOWN_CAPABILITY, unknownRes.reasonCode)
    }

    @Test
    fun `verifier enforces handoff-only never completes and observable torch requires evidence`() {
        // Handoff-only actions must ALWAYS yield NEEDS_USER, never COMPLETED
        for (handoffId in listOf("share", "dialer", "settings_panel", "camera_open", "comm.draft_whatsapp")) {
            val res = verifier.verify(handoffId, observedEvidence = "intent_launched")
            assertNotEquals("Handoff '$handoffId' must never claim COMPLETED", TaskState.COMPLETED, res.status)
            assertEquals(TaskState.NEEDS_USER, res.status)
            assertEquals(ActionVerifier.REASON_USER_HANDOFF_ONLY, res.reasonCode)
            assertFalse(res.isVerifiedCompleted)
        }

        // Observable torch without callback evidence must NOT claim COMPLETED
        val torchUnverified = verifier.verify("device.torch_on", observedEvidence = null)
        assertNotEquals(TaskState.COMPLETED, torchUnverified.status)
        assertEquals(TaskState.PARTIAL, torchUnverified.status)
        assertEquals(ActionVerifier.REASON_UNVERIFIED_POSTCONDITION, torchUnverified.reasonCode)

        val torchBlankEvidence = verifier.verify("torch_on", observedEvidence = "   ")
        assertNotEquals(TaskState.COMPLETED, torchBlankEvidence.status)
        assertEquals(TaskState.PARTIAL, torchBlankEvidence.status)

        // Observable torch WITH callback evidence proves COMPLETED
        val torchVerified = verifier.verify("torch_on", observedEvidence = "camera_manager:torch_mode=true")
        assertEquals(TaskState.COMPLETED, torchVerified.status)
        assertEquals(ActionVerifier.REASON_VERIFIED, torchVerified.reasonCode)
        assertEquals("camera_manager:torch_mode=true", torchVerified.evidence)
        assertTrue(torchVerified.isVerifiedCompleted)

        // Observable action that fails during invocation yields FAILED
        val torchFailed = verifier.verify(
            capabilityId = "torch_on",
            observedEvidence = "ignored",
            invocationSucceeded = false,
            executionError = "Camera in use"
        )
        assertEquals(TaskState.FAILED, torchFailed.status)
        assertEquals(ActionVerifier.REASON_EXECUTION_FAILED, torchFailed.reasonCode)
        assertEquals("Camera in use", torchFailed.userMessage)
    }
}
