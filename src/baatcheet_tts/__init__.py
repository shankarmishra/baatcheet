"""Baatcheet-TTS T1 Text Brain package (clean-room, zero external copyleft/C dependencies)."""

from .exception_dict import DEFAULT_SEED_PATH, ExceptionDictionary, ExceptionEntry
from .t1_normalizer import (
    PauseMarker,
    T1NormalizationResult,
    T1TextBrain,
    TokenTag,
    normalize_for_tts,
)

__all__ = [
    "DEFAULT_SEED_PATH",
    "ExceptionDictionary",
    "ExceptionEntry",
    "PauseMarker",
    "T1NormalizationResult",
    "T1TextBrain",
    "TokenTag",
    "normalize_for_tts",
]
