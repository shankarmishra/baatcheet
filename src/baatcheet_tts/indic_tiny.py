"""Fast private ONNX wrapper for Indic Tiny TTS Hindi & Indian English (CC-BY-4.0).

Uses sulabhkatiyar/indic-tiny-tts-{hindi,english} (22.5M params each, ~91 MB ONNX,
zero external copyleft libraries) paired with Baatcheet's own T1 normalizer for
Hindi/Hinglish so everyday Roman words ('fir', 'din', 'garma-garam') speak cleanly.
"""

from __future__ import annotations

import io
from pathlib import Path
import sys
import threading
import wave
from typing import Any

import numpy as np

from baatcheet_tts.t1_normalizer import normalize_for_tts

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_HI_DIR = REPO_ROOT / "models" / "tts" / "indic_tiny_tts_hindi"
DEFAULT_EN_DIR = REPO_ROOT / "models" / "tts" / "indic_tiny_tts_english"

INDIC_VOICE_MAP: dict[str, tuple[str, str]] = {
    "indic_hi_female": ("hi", "female"),
    "indic_hi_male": ("hi", "male"),
    "indic_en_female": ("en", "female"),
    "indic_en_male": ("en", "male"),
}


def _pcm_to_wav_bytes(samples: np.ndarray, sample_rate: int = 24000) -> bytes:
    y = np.asarray(samples, dtype=np.float32).reshape(-1)
    peak = float(np.max(np.abs(y))) if y.size > 0 else 0.0
    if peak > 0.90:
        y = y * (0.90 / peak)
    pcm = (np.clip(y, -1.0, 1.0) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


class IndicTinyTTSEngine:
    """Lazy thread-safe wrapper over local Indic Tiny TTS Hindi & English ONNX models."""

    def __init__(self, hi_dir: Path | None = None, en_dir: Path | None = None) -> None:
        self.dirs = {
            "hi": Path(hi_dir or DEFAULT_HI_DIR),
            "en": Path(en_dir or DEFAULT_EN_DIR),
        }
        self._lock = threading.Lock()
        self._models: dict[str, Any] = {}

    def _has_dir(self, lang: str) -> bool:
        d = self.dirs.get(lang)
        return bool(d and (d / "config.json").is_file() and (d / "onnx" / "onnx_manifest.json").is_file())

    def available_voices(self) -> list[str]:
        out: list[str] = []
        for voice_id, (lang, _) in INDIC_VOICE_MAP.items():
            if self._has_dir(lang):
                out.append(voice_id)
        return out

    def is_available(self) -> bool:
        return bool(self.available_voices())

    def _ensure_loaded(self, lang: str) -> Any:
        if lang in self._models:
            return self._models[lang]
        with self._lock:
            if lang in self._models:
                return self._models[lang]
            folder = self.dirs[lang]
            if not self._has_dir(lang):
                raise FileNotFoundError(f"Indic Tiny TTS ({lang}) not found in {folder}")
            pkg_parent = str(folder)
            if pkg_parent not in sys.path:
                sys.path.insert(0, pkg_parent)
            from indic_tiny_tts import TinyTTSOnnx

            model = TinyTTSOnnx(folder, threads=4)
            self._models[lang] = model
            return model

    def synthesize_wav(
        self,
        text: str,
        voice: str = "indic_hi_female",
        speed: float = 1.0,
        normalize: bool = True,
    ) -> dict[str, Any]:
        """Synthesize 24 kHz mono WAV bytes via Indic Tiny TTS ONNX."""
        clean = (text or "").strip()
        if not clean:
            raise ValueError("Empty text")
        if voice not in INDIC_VOICE_MAP:
            raise ValueError(f"Unknown Indic Tiny voice: {voice}")
        lang, spk = INDIC_VOICE_MAP[voice]
        model = self._ensure_loaded(lang)
        norm_text = clean
        if normalize and lang == "hi":
            norm_text = normalize_for_tts(clean).normalized_text
        speed_val = float(np.clip(speed, 0.7, 1.35))
        wav = model.synthesize(norm_text, voice=spk, speed=speed_val)
        sr = int(getattr(model, "sample_rate", 24000))
        wav_bytes = _pcm_to_wav_bytes(wav, sample_rate=sr)
        return {
            "wav_bytes": wav_bytes,
            "normalized_text": norm_text,
            "voice": voice,
            "sample_rate": sr,
            "duration_sec": round(len(wav) / float(sr), 3),
            "engine": f"indic-tiny-tts-{lang}-onnx",
            "license": "CC-BY-4.0 (zero copyleft runtime)",
        }


_DEFAULT_INDIC_TTS: IndicTinyTTSEngine | None = None


def get_indic_tiny_tts() -> IndicTinyTTSEngine:
    global _DEFAULT_INDIC_TTS
    if _DEFAULT_INDIC_TTS is None:
        _DEFAULT_INDIC_TTS = IndicTinyTTSEngine()
    return _DEFAULT_INDIC_TTS
