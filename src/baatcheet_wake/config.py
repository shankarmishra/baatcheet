"""Canonical M7 wake-word spec for 'Hey Mitter' (openWakeWord Apache-2.0 code, private weights)."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class WakeWordSpec:
    model_name: str = "baatcheet_wake_hey_mitter"
    phrase: str = "Hey Mitter"
    phrase_devanagari: str = "हे मिटर"
    phonetic_aliases: tuple[str, ...] = ("Hey Miter", "Hey Mitar", "Hey Mitra", "हे मित्र")
    syllable_count: int = 3  # Hey-Mit-ter (meets PDF 3+ syllable rule)
    sample_rate_hz: int = 16_000
    bit_depth: int = 16
    frame_ms: int = 80
    ring_buffer_sec: float = 2.0  # RAM-only pre-wake buffer (Vol 2 p.11)
    default_threshold: float = 0.50  # Vol 1 §11 openWakeWord starting threshold
    tts_speaking_threshold: float = 0.78  # Raise threshold while TTS plays (echo guard)
    stage2_verify_sec: float = 1.5  # Second-stage Pocket STT verification window
    max_onnx_size_mb: float = 5.0  # Vol 1 p.2 target: under 5 MB
    target_false_wakes_per_day: float = 1.0  # Vol 1 §11 target: <1 / day
    private_ownership: bool = True
    public_release: bool = False
    openwakeword_code_license: str = "Apache-2.0"
    use_pretrained_noncommercial_models: bool = False
    hard_negatives: tuple[str, ...] = field(
        default_factory=lambda: (
            "hey mister",
            "hey master",
            "hey mother",
            "hey matter",
            "hey better",
            "hey letter",
            "hey water",
            "hey buddy",
            "hey bhai",
            "suno yaar",
            "meter reading",
            "twitter",
            "filter",
            "baatcheet",
        )
    )

    @property
    def frame_samples(self) -> int:
        return int(self.sample_rate_hz * self.frame_ms / 1000)


WAKE_WORD_SPEC = WakeWordSpec()


def validate_wake_spec(spec: WakeWordSpec = WAKE_WORD_SPEC) -> list[str]:
    errors: list[str] = []
    if spec.syllable_count < 3:
        errors.append("Wake phrase must have 3+ syllables per blueprint M2/M7.")
    if spec.public_release:
        errors.append("Wake model must remain private (public_release must be False).")
    if spec.use_pretrained_noncommercial_models:
        errors.append("Ready-made openWakeWord pretrained models are non-commercial; train private weights.")
    if spec.frame_samples != 1280:
        errors.append(f"Expected 1280 samples per 80 ms frame at 16 kHz, got {spec.frame_samples}.")
    if spec.phrase.lower() in {n.lower() for n in spec.hard_negatives}:
        errors.append("Exact wake phrase must not appear in hard_negatives.")
    if spec.tts_speaking_threshold <= spec.default_threshold:
        errors.append("TTS-speaking threshold must exceed default_threshold for echo protection.")
    return errors
