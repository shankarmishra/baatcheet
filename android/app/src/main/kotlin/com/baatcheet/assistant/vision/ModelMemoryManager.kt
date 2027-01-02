package com.baatcheet.assistant.vision

/**
 * Memory-budgeted LRU model manager preventing OOM crashes on Android.
 *
 * Strict rules:
 *  - Never load every model simultaneously.
 *  - Enforce device-tier memory budget (`maxBudgetMb`).
 *  - Explicit pack registration & user-controlled deletion (zero silent GB downloads).
 */
class ModelMemoryManager(
    private val maxBudgetMb: Int,
    private val onEvict: (String) -> Unit = {},
) {
    private val loaded = LinkedHashMap<String, Int>(8, 0.75f, true)

    val usedMb: Int
        get() = loaded.values.sum()

    fun isLoaded(modelId: String): Boolean = loaded.containsKey(modelId)

    fun loadedIds(): List<String> = loaded.keys.toList()

    /**
     * Reserve memory for `modelId` (size `sizeMb`). Evicts least-recently-used models first.
     * Returns `false` if a single model exceeds the total device memory budget (safe reject!).
     */
    @Synchronized
    fun acquire(modelId: String, sizeMb: Int): Boolean {
        if (sizeMb <= 0) return false
        if (sizeMb > maxBudgetMb) return false
        if (loaded.containsKey(modelId)) {
            loaded[modelId] // touch LRU
            return true
        }
        val iter = loaded.entries.iterator()
        while (usedMb + sizeMb > maxBudgetMb && iter.hasNext()) {
            val evicted = iter.next()
            iter.remove()
            onEvict(evicted.key)
        }
        if (usedMb + sizeMb > maxBudgetMb) return false
        loaded[modelId] = sizeMb
        return true
    }

    @Synchronized
    fun unload(modelId: String): Boolean {
        val removed = loaded.remove(modelId) != null
        if (removed) onEvict(modelId)
        return removed
    }

    @Synchronized
    fun unloadAll() {
        val ids = loaded.keys.toList()
        loaded.clear()
        ids.forEach(onEvict)
    }
}
