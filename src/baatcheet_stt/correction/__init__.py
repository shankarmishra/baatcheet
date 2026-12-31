"""Iterative transcript testing and one-by-one correction loop package."""

from baatcheet_stt.correction.loop import LoopConfig, run_correction_loop
from baatcheet_stt.correction.stt_adapters import (
    IndicConformerAdapter,
    MEASUREMENT_STATUSES,
    Qwen3ASRAdapter,
    SttModelAdapter,
    StubSttAdapter,
)
from baatcheet_stt.correction.text_utils import (
    NEGATION_TOKENS,
    cer,
    check_negation_preserved,
    fold_nukta,
    levenshtein_distance,
    normalize_text,
    oi_wer,
    oi_wer_counts,
    rebuild_variants,
    tokenize,
    wer,
)
from baatcheet_stt.correction.verifier import VerificationResult, verify_clip

__all__ = [
    "IndicConformerAdapter",
    "LoopConfig",
    "MEASUREMENT_STATUSES",
    "NEGATION_TOKENS",
    "Qwen3ASRAdapter",
    "SttModelAdapter",
    "StubSttAdapter",
    "VerificationResult",
    "cer",
    "check_negation_preserved",
    "fold_nukta",
    "levenshtein_distance",
    "normalize_text",
    "oi_wer",
    "oi_wer_counts",
    "rebuild_variants",
    "run_correction_loop",
    "tokenize",
    "verify_clip",
    "wer",
]
