package com.baatcheet.assistant.vision

/**
 * Kotlin contract mirroring Python `baatcheet.document_graph.v2` & `fusion.py`.
 * Keeps verbatim OCR text, alternative candidates, bounding boxes, and grounded
 * Vision Assistant answers strictly separate.
 */
enum class VerificationStatus {
    VERIFIED,
    AGREED,
    NEEDS_REVIEW,
    FAST_ONLY,
    DEEP_ONLY,
}

data class ModelCandidate(
    val model: String,
    val text: String,
    val confidence: Float? = null,
    val similarity: Float? = null,
)

data class FusedLineV2(
    val lineId: String,
    val page: Int,
    val bbox: List<Float>, // [x1, y1, x2, y2] in original-image coordinates
    val selectedText: String,
    val selectedModel: String,
    val rawConfidence: Float,
    val agreementScore: Float,
    val verificationStatus: VerificationStatus,
    val reviewReasons: List<String> = emptyList(),
    val candidates: List<ModelCandidate> = emptyList(),
    val manualCorrected: Boolean = false,
)

data class GroundedCitation(
    val page: Int,
    val nodeId: String,
    val bbox: List<Float>,
    val text: String,
)

data class GroundedAnswerV2(
    val answer: String,
    val grounded: Boolean,
    val citations: List<GroundedCitation> = emptyList(),
    val uncertainty: String? = null,
    val verbatimOcrMutated: Boolean = false, // Always false invariant
)
