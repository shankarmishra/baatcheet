package com.baatcheet.assistant.vision

/**
 * Adaptive device tiering for Baatcheet Vision Engine.
 * Works across Samsung, Snapdragon, MediaTek, Exynos, and budget devices (incl. Infinix X693).
 *
 * NOTE: Never claims NPU execution merely because an NPU chip exists — runtime providers
 * must be explicitly probed and verified at load time.
 */
enum class DeviceTier {
    ENTRY,
    MID_RANGE,
    FLAGSHIP,
}

data class InferencePolicy(
    val tier: DeviceTier,
    val maxModelCacheMb: Int,
    val allowAutoDeepVlm: Boolean,
    val allowOnDemandDeepVlm: Boolean,
    val maxConcurrentJobs: Int,
    val preferQuantizedCpu: Boolean,
)

data class DeviceCapabilityProfile(
    val apiLevel: Int,
    val manufacturer: String,
    val socHint: String,
    val cpuCores: Int,
    val totalRamMb: Int,
    val availableRamMb: Int,
    val freeStorageMb: Int,
    val thermalSevere: Boolean,
    val lowBattery: Boolean,
    val probedProviders: Set<String> = setOf("CPUExecutionProvider"),
) {
    val tier: DeviceTier
        get() = when {
            thermalSevere || lowBattery || totalRamMb < 4500 || availableRamMb < 1400 -> DeviceTier.ENTRY
            totalRamMb >= 9000 && cpuCores >= 8 && availableRamMb >= 3200 -> DeviceTier.FLAGSHIP
            else -> DeviceTier.MID_RANGE
        }

    fun recommendedPolicy(): InferencePolicy = when (tier) {
        DeviceTier.ENTRY -> InferencePolicy(
            tier = DeviceTier.ENTRY,
            maxModelCacheMb = 64,
            allowAutoDeepVlm = false,
            allowOnDemandDeepVlm = false,
            maxConcurrentJobs = 1,
            preferQuantizedCpu = true,
        )
        DeviceTier.MID_RANGE -> InferencePolicy(
            tier = DeviceTier.MID_RANGE,
            maxModelCacheMb = 160,
            allowAutoDeepVlm = false,
            allowOnDemandDeepVlm = freeStorageMb >= 2500 && !lowBattery,
            maxConcurrentJobs = 1,
            preferQuantizedCpu = true,
        )
        DeviceTier.FLAGSHIP -> InferencePolicy(
            tier = DeviceTier.FLAGSHIP,
            maxModelCacheMb = 600,
            allowAutoDeepVlm = false, // Explicit user opt-in / pack check required
            allowOnDemandDeepVlm = freeStorageMb >= 2500,
            maxConcurrentJobs = 2,
            preferQuantizedCpu = false,
        )
    }

    fun supportsVerifiedProvider(provider: String): Boolean = probedProviders.contains(provider)
}
