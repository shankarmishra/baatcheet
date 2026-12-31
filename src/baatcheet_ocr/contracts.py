"""Core immutable data contracts and engine interface for Baatcheet Offline OCR.

Follows docs/v2_blueprints/Baatcheet_Offline_OCR_Intelligence_Complete_Engineering_Guide.pdf
(sections 3, 6, 8, 9, 13, 14, and 15):
- Raw OCR output is strictly immutable and stored separately from correction suggestions.
- Script confidence, raw engine confidence, and calibrated confidence are kept separate.
- Extracted text is always tagged as UNTRUSTED_DATA (prompt-injection boundary).
- Offline-only invariant: offline=False is rejected at construction time.
- Accuracy metrics default to not_measured / None until measured on a real benchmark.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .quality import ImageQualityReport
    from .script_router import ScriptRoutingResult


class OcrStatus(str, Enum):
    """Explicit execution status for an OCR request (zero fake success)."""

    OK = "ok"
    UNSUPPORTED = "unsupported"
    NOT_INSTALLED = "not_installed"
    FAILED = "failed"
    REJECTED_INPUT = "rejected_input"


class ScriptType(str, Enum):
    """Coarse Unicode script classification for region/line routing."""

    DEVANAGARI = "Devanagari"
    LATIN = "Latin"
    TAMIL = "Tamil"
    TELUGU = "Telugu"
    MIXED = "Mixed"
    UNKNOWN = "Unknown"


class PreprocessingVariant(str, Enum):
    """Non-destructive image preprocessing variants (original is always baseline)."""

    ORIGINAL = "original"
    GRAYSCALE = "grayscale"
    CLAHE_CONTRAST = "clahe_contrast"
    ILLUMINATION_NORM = "illumination_norm"
    BILATERAL_DENOISE = "bilateral_denoise"
    DESKEW = "deskew"
    UPSCALE_2X = "upscale_2x"
    TILE_CROP = "tile_crop"


class SafetyRiskLevel(str, Enum):
    """Risk severity assigned by the offline safety boundary."""

    NONE = "none"
    LOW = "low"
    HIGH = "high"
    CRITICAL = "critical"


class FindingKind(str, Enum):
    """Categories of sensitive content or prompt-injection signals."""

    PROMPT_INJECTION = "prompt_injection"
    OTP = "otp"
    PHONE_NUMBER = "phone_number"
    AADHAAR_LIKE = "aadhaar_like"
    PAN_LIKE = "pan_like"
    CURRENCY_AMOUNT = "currency_amount"
    DATE = "date"
    BANK_ACCOUNT_LIKE = "bank_account_like"
    IFSC_CODE = "ifsc_code"
    UPI_ID = "upi_id"


@dataclass(frozen=True)
class BoundingBox:
    """Axis-aligned pixel bounding box (x1, y1, x2, y2)."""

    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        if self.x2 < self.x1 or self.y2 < self.y1:
            raise ValueError(
                f"Invalid BoundingBox coordinates: ({self.x1}, {self.y1}, {self.x2}, {self.y2})"
            )

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    def to_dict(self) -> dict[str, float]:
        return {
            "x1": self.x1,
            "y1": self.y1,
            "x2": self.x2,
            "y2": self.y2,
        }


@dataclass(frozen=True)
class OcrRequest:
    """Input request for offline OCR processing.

    Enforces privacy and parser-safety limits (PDF §15).
    """

    image_path: str | Path | None = None
    image_bytes: bytes | None = None
    requested_languages: tuple[str, ...] = ()
    allow_preprocessing_variants: bool = True
    compare_engines: bool = False
    max_file_bytes: int = 25 * 1024 * 1024
    max_pixels: int = 40_000_000
    request_id: str | None = None

    def __post_init__(self) -> None:
        if self.image_path is None and self.image_bytes is None:
            raise ValueError("Either image_path or image_bytes must be provided.")
        if self.image_path is not None and self.image_bytes is not None:
            raise ValueError("Provide only one of image_path or image_bytes, not both.")
        if not isinstance(self.requested_languages, tuple):
            object.__setattr__(self, "requested_languages", tuple(self.requested_languages))
        if self.max_file_bytes <= 0:
            raise ValueError("max_file_bytes must be positive.")
        if self.max_pixels <= 0:
            raise ValueError("max_pixels must be positive.")


@dataclass(frozen=True)
class PreparedOcrInput:
    """Decoded, EXIF-normalised, limit-checked image ready for an OcrEngine."""

    image_array: np.ndarray
    width: int
    height: int
    channels: int
    preprocessing_id: str
    source_sha256: str
    requested_languages: tuple[str, ...] = ()
    script_hint: ScriptType = ScriptType.UNKNOWN
    exif_orientation: int = 1
    metadata: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError("Prepared image dimensions must be positive.")
        if not self.preprocessing_id:
            raise ValueError("preprocessing_id must be non-empty.")
        if not isinstance(self.requested_languages, tuple):
            object.__setattr__(self, "requested_languages", tuple(self.requested_languages))
        if not isinstance(self.metadata, tuple):
            object.__setattr__(self, "metadata", tuple(self.metadata))


@dataclass(frozen=True)
class OcrLine:
    """Single recognised text line with separated script & recognition confidence."""

    text: str
    bounding_box: BoundingBox | None = None
    script: ScriptType = ScriptType.UNKNOWN
    script_confidence: float | None = None
    engine_confidence: float | None = None
    calibrated_confidence: float | None = None
    reading_order: int | None = None
    warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.warnings, tuple):
            object.__setattr__(self, "warnings", tuple(self.warnings))
        for name, val in (
            ("script_confidence", self.script_confidence),
            ("engine_confidence", self.engine_confidence),
            ("calibrated_confidence", self.calibrated_confidence),
        ):
            if val is not None and not (0.0 <= val <= 1.0):
                raise ValueError(f"{name} must be within [0.0, 1.0], got {val}.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "bounding_box": self.bounding_box.to_dict() if self.bounding_box else None,
            "script": self.script.value,
            "script_confidence": self.script_confidence,
            "engine_confidence": self.engine_confidence,
            "calibrated_confidence": self.calibrated_confidence,
            "reading_order": self.reading_order,
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class OcrRegion:
    """Logical block/region grouping one or more ordered OcrLine objects."""

    region_id: str
    lines: tuple[OcrLine, ...]
    bounding_box: BoundingBox | None = None
    script: ScriptType = ScriptType.UNKNOWN
    script_confidence: float | None = None
    region_type: str = "block"
    reading_order: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.lines, tuple):
            object.__setattr__(self, "lines", tuple(self.lines))

    @property
    def text(self) -> str:
        return "\n".join(line.text for line in self.lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "region_id": self.region_id,
            "region_type": self.region_type,
            "reading_order": self.reading_order,
            "script": self.script.value,
            "script_confidence": self.script_confidence,
            "bounding_box": self.bounding_box.to_dict() if self.bounding_box else None,
            "text": self.text,
            "lines": [line.to_dict() for line in self.lines],
        }


@dataclass(frozen=True)
class OcrSuggestion:
    """Non-destructive suggestion layer entry (never overwrites raw_text)."""

    span: tuple[int, int]
    original_text: str
    suggested_text: str
    reason: str
    requires_user_review: bool = True
    blocked: bool = False
    block_reason: str | None = None
    source: str = "local_suggester"

    def __post_init__(self) -> None:
        start, end = self.span
        if start < 0 or end < start:
            raise ValueError(f"Invalid suggestion span: {self.span}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "span": [self.span[0], self.span[1]],
            "original_text": self.original_text,
            "suggested_text": self.suggested_text,
            "reason": self.reason,
            "requires_user_review": self.requires_user_review,
            "blocked": self.blocked,
            "block_reason": self.block_reason,
            "source": self.source,
        }


@dataclass(frozen=True)
class SafetyFinding:
    """Single prompt-injection or high-risk sensitive-field finding."""

    kind: FindingKind
    risk_level: SafetyRiskLevel
    span: tuple[int, int]
    matched_text: str
    message: str
    requires_user_review: bool = True
    blocks_silent_modification: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "risk_level": self.risk_level.value,
            "span": [self.span[0], self.span[1]],
            "matched_text": self.matched_text,
            "message": self.message,
            "requires_user_review": self.requires_user_review,
            "blocks_silent_modification": self.blocks_silent_modification,
        }


@dataclass(frozen=True)
class SafetyReport:
    """Safety evaluation of extracted OCR text (always untrusted data)."""

    trust_boundary: str = "UNTRUSTED_DATA"
    prompt_injection_detected: bool = False
    has_sensitive_fields: bool = False
    requires_user_review: bool = False
    findings: tuple[SafetyFinding, ...] = ()
    blocked_suggestions: tuple[OcrSuggestion, ...] = ()

    def __post_init__(self) -> None:
        if self.trust_boundary != "UNTRUSTED_DATA":
            raise ValueError("OCR text trust_boundary must remain 'UNTRUSTED_DATA'.")
        if not isinstance(self.findings, tuple):
            object.__setattr__(self, "findings", tuple(self.findings))
        if not isinstance(self.blocked_suggestions, tuple):
            object.__setattr__(self, "blocked_suggestions", tuple(self.blocked_suggestions))

    def to_dict(self) -> dict[str, Any]:
        return {
            "trust_boundary": self.trust_boundary,
            "prompt_injection_detected": self.prompt_injection_detected,
            "has_sensitive_fields": self.has_sensitive_fields,
            "requires_user_review": self.requires_user_review,
            "findings": [f.to_dict() for f in self.findings],
            "blocked_suggestions": [s.to_dict() for s in self.blocked_suggestions],
        }


@dataclass(frozen=True)
class OcrResult:
    """Immutable OCR result with separate suggestion layer and provenance."""

    status: OcrStatus
    raw_text: str
    engine_id: str
    model_version: str
    preprocessing_id: str
    lines: tuple[OcrLine, ...] = ()
    regions: tuple[OcrRegion, ...] = ()
    suggestions: tuple[OcrSuggestion, ...] = ()
    warnings: tuple[str, ...] = ()
    elapsed_ms: int = 0
    offline: bool = True
    error_message: str | None = None
    accuracy_status: str = "not_measured"
    measured_cer: float | None = None
    measured_wer: float | None = None
    quality_report: ImageQualityReport | None = None
    script_routing: ScriptRoutingResult | None = None
    safety_report: SafetyReport | None = None
    trust_boundary: str = "UNTRUSTED_DATA"
    provenance: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if not self.offline:
            raise ValueError("Cloud/online OCR is strictly forbidden: offline must be True.")
        if self.trust_boundary != "UNTRUSTED_DATA":
            raise ValueError("Extracted OCR output must remain tagged as 'UNTRUSTED_DATA'.")
        if self.elapsed_ms < 0:
            raise ValueError("elapsed_ms cannot be negative.")
        if not isinstance(self.lines, tuple):
            object.__setattr__(self, "lines", tuple(self.lines))
        if not isinstance(self.regions, tuple):
            object.__setattr__(self, "regions", tuple(self.regions))
        if not isinstance(self.suggestions, tuple):
            object.__setattr__(self, "suggestions", tuple(self.suggestions))
        if not isinstance(self.warnings, tuple):
            object.__setattr__(self, "warnings", tuple(self.warnings))
        if not isinstance(self.provenance, tuple):
            object.__setattr__(self, "provenance", tuple(self.provenance))

    @property
    def provenance_dict(self) -> dict[str, str]:
        return dict(self.provenance)

    def build_derived_text(self, approved_indices: set[int] | frozenset[int] = frozenset()) -> str:
        """Build a separate derived preview text without modifying raw_text.

        Only unblocked suggestions explicitly approved by the user are applied.
        """
        if not approved_indices:
            return self.raw_text

        chosen: list[OcrSuggestion] = []
        for idx in approved_indices:
            if idx < 0 or idx >= len(self.suggestions):
                continue
            suggestion = self.suggestions[idx]
            if suggestion.blocked:
                continue
            start, end = suggestion.span
            if self.raw_text[start:end] != suggestion.original_text:
                continue
            chosen.append(suggestion)

        # Apply from right to left so spans remain valid.
        chosen.sort(key=lambda s: s.span[0], reverse=True)
        derived = self.raw_text
        last_start = len(derived) + 1
        for suggestion in chosen:
            start, end = suggestion.span
            if end > last_start:
                # Skip overlapping suggestions deterministically.
                continue
            derived = derived[:start] + suggestion.suggested_text + derived[end:]
            last_start = start
        return derived

    def to_suggestion_envelope(self) -> dict[str, Any]:
        """Return the PDF §9 side-by-side raw vs suggestions JSON structure."""
        return {
            "original": self.raw_text,
            "suggestions": [s.to_dict() for s in self.suggestions],
            "corrected_text": self.raw_text,  # Never auto-applied; derived only after review.
            "trust_boundary": self.trust_boundary,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "raw_text": self.raw_text,
            "lines": [line.to_dict() for line in self.lines],
            "regions": [region.to_dict() for region in self.regions],
            "suggestions": [s.to_dict() for s in self.suggestions],
            "engine_id": self.engine_id,
            "model_version": self.model_version,
            "preprocessing_id": self.preprocessing_id,
            "warnings": list(self.warnings),
            "elapsed_ms": self.elapsed_ms,
            "offline": self.offline,
            "error_message": self.error_message,
            "accuracy_status": self.accuracy_status,
            "measured_cer": self.measured_cer,
            "measured_wer": self.measured_wer,
            "trust_boundary": self.trust_boundary,
            "quality_report": self.quality_report.to_dict() if self.quality_report else None,
            "script_routing": self.script_routing.to_dict() if self.script_routing else None,
            "safety_report": self.safety_report.to_dict() if self.safety_report else None,
            "provenance": dict(self.provenance),
        }


def merge_provenance(
    base: tuple[tuple[str, str], ...],
    updates: Mapping[str, str],
) -> tuple[tuple[str, str], ...]:
    """Return a new immutable provenance tuple with updated key/value entries."""
    merged = dict(base)
    merged.update(updates)
    return tuple(sorted(merged.items()))


class OcrEngine(ABC):
    """Stable offline OCR engine interface (PDF §4 & §6)."""

    @property
    @abstractmethod
    def engine_id(self) -> str:
        """Stable identifier for this engine (e.g. 'paddle_ppocrv5', 'tesseract')."""

    @property
    @abstractmethod
    def model_version(self) -> str:
        """Exact pinned model/binary version, or 'not_installed' / 'none'."""

    @property
    @abstractmethod
    def license_id(self) -> str:
        """SPDX or explicit licence identifier (must be non-copyleft)."""

    @property
    @abstractmethod
    def supported_languages(self) -> tuple[str, ...]:
        """Languages this engine may handle once installed and verified."""

    @abstractmethod
    def is_available(self) -> bool:
        """Return True only when local runtime and weights/data are ready offline."""

    @abstractmethod
    def availability_detail(self) -> str:
        """Human-readable status explaining readiness or what is missing."""

    @abstractmethod
    def recognize(self, prepared: PreparedOcrInput) -> OcrResult:
        """Run local offline OCR on a prepared image (no cloud fallback)."""
