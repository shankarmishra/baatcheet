package com.baatcheet.assistant.vision

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class VisionSdkFoundationTest {

    @Test
    fun deviceTieringRespectsEntryMidFlagshipAndThermal() {
        val infinix = DeviceCapabilityProfile(
            apiLevel = 30, manufacturer = "INFINIX", socHint = "mt6785",
            cpuCores = 8, totalRamMb = 5767, availableRamMb = 2100,
            freeStorageMb = 12000, thermalSevere = false, lowBattery = false,
        )
        assertEquals(DeviceTier.MID_RANGE, infinix.tier)
        assertFalse(infinix.recommendedPolicy().allowAutoDeepVlm)
        assertTrue(infinix.recommendedPolicy().allowOnDemandDeepVlm)

        val hotPhone = infinix.copy(thermalSevere = true)
        assertEquals(DeviceTier.ENTRY, hotPhone.tier)
        assertFalse(hotPhone.recommendedPolicy().allowOnDemandDeepVlm)

        val samsungFlagship = DeviceCapabilityProfile(
            apiLevel = 35, manufacturer = "samsung", socHint = "sm8750",
            cpuCores = 8, totalRamMb = 12288, availableRamMb = 6400,
            freeStorageMb = 80000, thermalSevere = false, lowBattery = false,
            probedProviders = setOf("CPUExecutionProvider", "XNNPACK"),
        )
        assertEquals(DeviceTier.FLAGSHIP, samsungFlagship.tier)
        assertFalse(samsungFlagship.supportsVerifiedProvider("QNNExecutionProvider"))
        assertTrue(samsungFlagship.supportsVerifiedProvider("XNNPACK"))
    }

    @Test
    fun modelMemoryManagerEvictsLruAndRejectsOversizedModel() {
        val evicted = mutableListOf<String>()
        val mgr = ModelMemoryManager(maxBudgetMb = 40) { evicted.add(it) }

        assertTrue(mgr.acquire("docquadnet", 13))
        assertTrue(mgr.acquire("ppocrv5_det", 5))
        assertTrue(mgr.acquire("ppocrv5_deva", 8))
        assertEquals(26, mgr.usedMb)

        // Touch docquadnet so ppocrv5_det becomes least recently used
        assertTrue(mgr.acquire("docquadnet", 13))
        assertTrue(mgr.acquire("ppocrv5_en", 18)) // 26 + 18 = 44 > 40 -> evicts ppocrv5_det!
        assertTrue(evicted.contains("ppocrv5_det"))
        assertTrue(mgr.usedMb <= 40)

        // Reject oversized VLM safely instead of OOM crashing!
        assertFalse(mgr.acquire("paddleocr_vl_18_bf16", 1700))
    }
}
