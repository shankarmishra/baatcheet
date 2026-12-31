"""Unit tests for the Indic Tiny TTS ONNX wrapper."""

from __future__ import annotations

from baatcheet_tts.indic_tiny import INDIC_VOICE_MAP, get_indic_tiny_tts


def test_indic_tiny_voices_and_singleton() -> None:
    a = get_indic_tiny_tts()
    b = get_indic_tiny_tts()
    assert a is b
    assert "indic_hi_female" in INDIC_VOICE_MAP
    assert "indic_en_male" in INDIC_VOICE_MAP
    avail = a.available_voices()
    assert isinstance(avail, list)
