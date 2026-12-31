from __future__ import annotations

from baatcheet_wake import WAKE_WORD_SPEC, validate_wake_spec


def test_wake_spec_obeys_blueprint_and_privacy() -> None:
    assert WAKE_WORD_SPEC.phrase == "Hey Avi"
    assert WAKE_WORD_SPEC.model_name == "baatcheet_wake_hey_avi"
    assert WAKE_WORD_SPEC.syllable_count >= 3
    assert WAKE_WORD_SPEC.frame_samples == 1280
    assert WAKE_WORD_SPEC.ring_buffer_sec == 2.0
    assert WAKE_WORD_SPEC.max_onnx_size_mb <= 5.0
    assert WAKE_WORD_SPEC.private_ownership is True
    assert WAKE_WORD_SPEC.public_release is False
    assert WAKE_WORD_SPEC.use_pretrained_noncommercial_models is False
    assert validate_wake_spec(WAKE_WORD_SPEC) == []
