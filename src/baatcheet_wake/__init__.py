"""Baatcheet-Wake ('Hey Mitter') private on-device ONNX detector package."""

from baatcheet_wake.config import WAKE_WORD_SPEC, WakeWordSpec, validate_wake_spec
from baatcheet_wake.onnx_detector import HeyMitterWakeDetector, get_wake_detector

__all__ = [
    "HeyMitterWakeDetector",
    "WAKE_WORD_SPEC",
    "WakeWordSpec",
    "get_wake_detector",
    "validate_wake_spec",
]
