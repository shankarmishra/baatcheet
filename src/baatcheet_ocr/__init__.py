"""Baatcheet Offline OCR Intelligence vertical slice.

Zero paid OCR APIs. Zero hosted inference. Zero cloud fallback.
"""

from .contracts import (
    BoundingBox,
    FindingKind,
    OcrEngine,
    OcrLine,
    OcrRegion,
    OcrRequest,
    OcrResult,
    OcrStatus,
    OcrSuggestion,
    PreparedOcrInput,
    PreprocessingVariant,
    SafetyFinding,
    SafetyReport,
    SafetyRiskLevel,
    ScriptType,
    merge_provenance,
)
from .engines import (
    NullFallbackEngine,
    PaddleOcrEngine,
    TesseractOcrEngine,
    select_default_engine,
)
from .pipeline import (
    BaatcheetOcrPipeline,
    CorrectionSuggester,
    InputValidationError,
)
from .quality import (
    ImageQualityAnalyzer,
    ImageQualityReport,
    QualityThresholds,
)
from .safety import SafetyGuard
from .script_router import (
    LineScriptRoute,
    ScriptDetection,
    ScriptRouter,
    ScriptRoutingResult,
)

__all__ = [
    "BaatcheetOcrPipeline",
    "BoundingBox",
    "CorrectionSuggester",
    "FindingKind",
    "ImageQualityAnalyzer",
    "ImageQualityReport",
    "InputValidationError",
    "LineScriptRoute",
    "NullFallbackEngine",
    "OcrEngine",
    "OcrLine",
    "OcrRegion",
    "OcrRequest",
    "OcrResult",
    "OcrStatus",
    "OcrSuggestion",
    "PaddleOcrEngine",
    "PreparedOcrInput",
    "PreprocessingVariant",
    "QualityThresholds",
    "SafetyFinding",
    "SafetyGuard",
    "SafetyReport",
    "SafetyRiskLevel",
    "ScriptDetection",
    "ScriptRouter",
    "ScriptRoutingResult",
    "ScriptType",
    "TesseractOcrEngine",
    "merge_provenance",
    "select_default_engine",
]
