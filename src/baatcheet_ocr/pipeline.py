"""End-to-end offline OCR vertical slice pipeline (PDF §4, §6, §7, §9, §14, §15).

Flow:
    OcrRequest
      -> privacy/size/pixel limit checks + EXIF-aware local decode
      -> ImageQualityAnalyzer (always ORIGINAL first)
      -> pre-engine script hint
      -> OcrEngine.recognize (offline only; honest UNSUPPORTED/NOT_INSTALLED when missing)
      -> ScriptRouter per-line routing (script confidence kept separate)
      -> SafetyGuard prompt-injection & high-risk field scan
      -> Separate suggestion filtering (never mutates raw_text; blocks silent edits to sensitive/numeric spans)
      -> Immutable OcrResult
"""

from __future__ import annotations

import hashlib
import io
import time
from pathlib import Path
from typing import Protocol, Sequence

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from .contracts import (
    OcrEngine,
    OcrLine,
    OcrRegion,
    OcrRequest,
    OcrResult,
    OcrStatus,
    OcrSuggestion,
    PreparedOcrInput,
    PreprocessingVariant,
    SafetyReport,
    ScriptType,
    merge_provenance,
)
from .engines import select_default_engine
from .quality import ImageQualityAnalyzer
from .safety import SafetyGuard
from .script_router import ScriptRouter


class CorrectionSuggester(Protocol):
    """Optional local-only suggestion generator (never mutates raw OCR output)."""

    def suggest(self, raw_text: str, lines: tuple[OcrLine, ...]) -> Sequence[OcrSuggestion]:
        ...


class InputValidationError(ValueError):
    """Raised when an OCR input fails safety, size, pixel, or decoding checks."""


def _pil_to_bgr(pil_image: Image.Image) -> np.ndarray:
    """Convert a PIL image to an OpenCV BGR/grayscale uint8 array."""
    if pil_image.mode == "L":
        return np.array(pil_image, dtype=np.uint8)
    rgb = pil_image.convert("RGB")
    arr = np.array(rgb, dtype=np.uint8)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


class BaatcheetOcrPipeline:
    """Offline-only vertical slice orchestrator for Baatcheet OCR Intelligence."""

    def __init__(
        self,
        engine: OcrEngine | None = None,
        quality_analyzer: ImageQualityAnalyzer | None = None,
        script_router: ScriptRouter | None = None,
        safety_guard: SafetyGuard | None = None,
        suggester: CorrectionSuggester | None = None,
    ) -> None:
        self.engine = engine if engine is not None else select_default_engine()
        self.quality_analyzer = quality_analyzer or ImageQualityAnalyzer()
        self.script_router = script_router or ScriptRouter()
        self.safety_guard = safety_guard or SafetyGuard()
        self.suggester = suggester

    def prepare_input(self, request: OcrRequest) -> PreparedOcrInput:
        """Load, limit-check, EXIF-normalise, and hash an image locally."""
        if request.image_bytes is not None:
            raw_bytes = request.image_bytes
        else:
            assert request.image_path is not None
            path = Path(request.image_path)
            if not path.is_file():
                raise InputValidationError(f"Image file not found: {path}")
            file_size = path.stat().st_size
            if file_size > request.max_file_bytes:
                raise InputValidationError(
                    f"Image file size ({file_size} bytes) exceeds limit ({request.max_file_bytes})."
                )
            raw_bytes = path.read_bytes()

        if not raw_bytes:
            raise InputValidationError("Input image bytes are empty.")
        if len(raw_bytes) > request.max_file_bytes:
            raise InputValidationError(
                f"Image byte length ({len(raw_bytes)}) exceeds limit ({request.max_file_bytes})."
            )

        sha256 = hashlib.sha256(raw_bytes).hexdigest()
        exif_orientation = 1
        try:
            with Image.open(io.BytesIO(raw_bytes)) as img:
                width, height = img.size
                if width * height > request.max_pixels:
                    raise InputValidationError(
                        f"Image pixel count ({width * height}) exceeds limit ({request.max_pixels})."
                    )
                exif = img.getexif()
                exif_orientation = int(exif.get(274, 1)) if exif else 1
                transposed = ImageOps.exif_transpose(img)
                image_array = _pil_to_bgr(transposed)
        except InputValidationError:
            raise
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
            raise InputValidationError(f"Invalid or unsafe image file: {exc}") from exc

        h, w = int(image_array.shape[0]), int(image_array.shape[1])
        channels = 1 if image_array.ndim == 2 else int(image_array.shape[2])
        script_hint = self.script_router.infer_hint_from_languages(request.requested_languages)
        metadata = (
            ("source_sha256", sha256),
            ("exif_orientation", str(exif_orientation)),
            ("offline_only", "true"),
            ("engine_license", self.engine.license_id),
        )
        return PreparedOcrInput(
            image_array=image_array,
            width=w,
            height=h,
            channels=channels,
            preprocessing_id=PreprocessingVariant.ORIGINAL.value,
            source_sha256=sha256,
            requested_languages=request.requested_languages,
            script_hint=script_hint,
            exif_orientation=exif_orientation,
            metadata=metadata,
        )

    def run(
        self,
        request: OcrRequest,
        *,
        extra_suggestions: Sequence[OcrSuggestion] = (),
    ) -> OcrResult:
        """Execute the full offline OCR pipeline on request."""
        start_ns = time.monotonic_ns()
        try:
            prepared = self.prepare_input(request)
        except InputValidationError as exc:
            elapsed_ms = int((time.monotonic_ns() - start_ns) / 1_000_000)
            return OcrResult(
                status=OcrStatus.REJECTED_INPUT,
                raw_text="",
                engine_id=self.engine.engine_id,
                model_version=self.engine.model_version,
                preprocessing_id=PreprocessingVariant.ORIGINAL.value,
                warnings=(str(exc),),
                elapsed_ms=elapsed_ms,
                offline=True,
                error_message=str(exc),
                accuracy_status="not_measured",
                measured_cer=None,
                measured_wer=None,
                safety_report=SafetyReport(trust_boundary="UNTRUSTED_DATA"),
            )

        quality_report = self.quality_analyzer.analyze(prepared.image_array)
        planned_variants = self.quality_analyzer.plan_preprocessing(
            quality_report,
            allow_variants=request.allow_preprocessing_variants,
        )

        engine_result = self.engine.recognize(prepared)
        raw_text = engine_result.raw_text  # Immutable source record.

        # Route scripts on extracted lines (or empty list if engine returned no text).
        line_texts = [line.text for line in engine_result.lines]
        if not line_texts and raw_text:
            line_texts = raw_text.splitlines()
        script_routing = self.script_router.route_lines(
            line_texts,
            requested_languages=request.requested_languages,
        )

        routed_lines: list[OcrLine] = []
        if engine_result.lines:
            for idx, line in enumerate(engine_result.lines):
                detection = script_routing.line_routes[idx].detection
                routed_lines.append(
                    OcrLine(
                        text=line.text,
                        bounding_box=line.bounding_box,
                        script=detection.script,
                        script_confidence=detection.script_confidence,
                        engine_confidence=line.engine_confidence,
                        calibrated_confidence=line.calibrated_confidence,
                        reading_order=line.reading_order if line.reading_order is not None else idx,
                        warnings=line.warnings,
                    )
                )
        elif raw_text:
            for idx, line_text in enumerate(line_texts):
                detection = script_routing.line_routes[idx].detection
                routed_lines.append(
                    OcrLine(
                        text=line_text,
                        script=detection.script,
                        script_confidence=detection.script_confidence,
                        engine_confidence=None,
                        calibrated_confidence=None,
                        reading_order=idx,
                    )
                )

        lines_tuple = tuple(routed_lines)
        regions_tuple = engine_result.regions
        if not regions_tuple and lines_tuple:
            regions_tuple = (
                OcrRegion(
                    region_id="region_0",
                    lines=lines_tuple,
                    script=script_routing.document_script,
                    script_confidence=script_routing.document_script_confidence,
                    region_type="block",
                    reading_order=0,
                ),
            )

        # Safety scan on immutable raw_text.
        base_safety = self.safety_guard.scan_text(raw_text)

        # Collect suggestions from engine, optional local suggester, and caller extras.
        candidate_suggestions: list[OcrSuggestion] = list(engine_result.suggestions)
        if self.suggester is not None and raw_text:
            candidate_suggestions.extend(self.suggester.suggest(raw_text, lines_tuple))
        candidate_suggestions.extend(extra_suggestions)

        filtered_suggestions, blocked_suggestions = self.safety_guard.filter_suggestions(
            raw_text,
            candidate_suggestions,
            report=base_safety,
        )

        safety_report = SafetyReport(
            trust_boundary="UNTRUSTED_DATA",
            prompt_injection_detected=base_safety.prompt_injection_detected,
            has_sensitive_fields=base_safety.has_sensitive_fields,
            requires_user_review=base_safety.requires_user_review or bool(blocked_suggestions),
            findings=base_safety.findings,
            blocked_suggestions=blocked_suggestions,
        )

        warnings: list[str] = list(engine_result.warnings)
        warnings.extend(quality_report.warnings)
        if safety_report.prompt_injection_detected:
            warnings.append(
                "Prompt-injection signal detected in extracted text; output MUST remain untrusted data."
            )
        if safety_report.has_sensitive_fields:
            warnings.append(
                "Sensitive/high-risk fields detected; user verification required before any action."
            )
        if blocked_suggestions:
            warnings.append(
                f"{len(blocked_suggestions)} correction suggestion(s) blocked to prevent silent modification."
            )

        provenance = merge_provenance(
            prepared.metadata,
            {
                **engine_result.provenance_dict,
                "planned_variants": ",".join(v.value for v in planned_variants),
                "script_hint": prepared.script_hint.value,
                "document_script": script_routing.document_script.value,
                "trust_boundary": "UNTRUSTED_DATA",
            },
        )
        if request.request_id:
            provenance = merge_provenance(provenance, {"request_id": request.request_id})

        elapsed_ms = int((time.monotonic_ns() - start_ns) / 1_000_000)
        return OcrResult(
            status=engine_result.status,
            raw_text=raw_text,
            lines=lines_tuple,
            regions=regions_tuple,
            suggestions=filtered_suggestions,
            engine_id=engine_result.engine_id,
            model_version=engine_result.model_version,
            preprocessing_id=engine_result.preprocessing_id,
            warnings=tuple(dict.fromkeys(warnings)),
            elapsed_ms=elapsed_ms,
            offline=True,
            error_message=engine_result.error_message,
            accuracy_status=engine_result.accuracy_status,
            measured_cer=engine_result.measured_cer,
            measured_wer=engine_result.measured_wer,
            quality_report=quality_report,
            script_routing=script_routing,
            safety_report=safety_report,
            trust_boundary="UNTRUSTED_DATA",
            provenance=provenance,
        )
