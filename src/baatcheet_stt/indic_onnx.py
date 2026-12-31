"""Private local on-device STT wrapper for IndicConformer 120M int8 ONNX (MIT).

Combines OpenVoiceOS-Model-Exports/ai4bharat-indicconformer-hi-onnx (137.7 MB,
non-gated, MIT) with Baatcheet's clean-room silence-aware chunker (`long_audio.py`)
so long continuous Hindi recordings transcribe accurately without dropped clauses.
"""

from __future__ import annotations

import io
from pathlib import Path
import re
import threading
import time
from typing import Any
import unicodedata

import numpy as np
import soundfile as sf

from baatcheet_stt.long_audio import split_on_silence_windows

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INDIC_ONNX_DIR = REPO_ROOT / "models" / "stt" / "indicconformer_hi_onnx"
DEFAULT_INDIC_MAI_ONNX_DIR = REPO_ROOT / "models" / "stt" / "indicconformer_mai_onnx"
TARGET_SR = 16000
_DUP_DEVANAGARI_MATRA_RE = re.compile(r"([\u093e-\u094c\u0962\u0963])\1+")
_BAD_MATRA_PAIR_RE = re.compile(r"([\u093f\u0940])[\u093f\u0940]+|([\u0941\u0942])[\u0941\u0942]+")


def clean_indic_ctc_text(text: str) -> str:
    """Apply Unicode NFC normalization and collapse impossible Devanagari vowel matra repeats."""
    norm = unicodedata.normalize("NFC", str(text or "")).strip()
    if not norm:
        return ""
    norm = _DUP_DEVANAGARI_MATRA_RE.sub(r"\1", norm)
    return _BAD_MATRA_PAIR_RE.sub(lambda m: m.group(1) or m.group(2), norm)


def resample_linear(audio: np.ndarray, src_sr: int, dst_sr: int = TARGET_SR) -> np.ndarray:
    """Resample mono float32 waveform to dst_sr using clean linear interpolation."""
    y = np.asarray(audio, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=1)
    y = y.reshape(-1)
    if y.size == 0 or src_sr <= 0 or src_sr == dst_sr:
        return y
    out_len = max(1, int(round(y.size * (dst_sr / float(src_sr)))))
    src_idx = np.linspace(0.0, float(y.size - 1), out_len, dtype=np.float64)
    return np.interp(src_idx, np.arange(y.size, dtype=np.float64), y).astype(np.float32)


def decode_audio_bytes(raw: bytes) -> tuple[np.ndarray, int]:
    """Decode WAV/FLAC/OGG bytes into mono float32 samples + sample rate."""
    data, sr = sf.read(io.BytesIO(raw), dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    return np.asarray(data, dtype=np.float32).reshape(-1), int(sr)


class IndicConformerOnnxSTT:
    """Lazy thread-safe wrapper for IndicConformer 120M int8 ONNX (HI or MAI)."""

    def __init__(self, model_dir: Path | None = None, lang: str = "hi") -> None:
        self.lang = (lang or "hi").strip().lower()
        default_dir = DEFAULT_INDIC_MAI_ONNX_DIR if self.lang in ("mai", "maithili") else DEFAULT_INDIC_ONNX_DIR
        self.model_dir = Path(model_dir or default_dir)
        self._lock = threading.Lock()
        self._model = None
        self._model_tag = (
            "indicconformer-mai-120m-int8-onnx" if self.lang in ("mai", "maithili") else "indicconformer-120m-int8-onnx"
        )

    def is_available(self) -> bool:
        return (self.model_dir / "model.int8.onnx").is_file() and (self.model_dir / "vocab.txt").is_file()

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            if not self.is_available():
                raise FileNotFoundError(f"IndicConformer int8 ONNX not found in {self.model_dir}")
            import onnx_asr

            self._model = onnx_asr.load_model(
                "nemo-conformer-ctc",
                str(self.model_dir),
                quantization="int8",
            )

    def transcribe_waveform(
        self,
        audio: np.ndarray,
        sample_rate: int = TARGET_SR,
        max_chunk_s: float = 22.0,
    ) -> dict[str, Any]:
        """Transcribe arbitrary-length mono/stereo audio using silence-aware chunking."""
        self._ensure_loaded()
        y16 = resample_linear(audio, sample_rate, TARGET_SR)
        audio_s = round(y16.size / float(TARGET_SR), 3)
        if y16.size == 0:
            return {
                "text": "",
                "audio_seconds": 0.0,
                "infer_seconds": 0.0,
                "rtf": 0.0,
                "chunks": [],
                "model": self._model_tag,
                "lang": self.lang,
                "license": "MIT",
            }

        chunks = split_on_silence_windows(y16, sample_rate=TARGET_SR, max_chunk_s=max_chunk_s)
        t0 = time.perf_counter()
        parts: list[str] = []
        chunk_meta: list[dict[str, Any]] = []
        for idx, ch in enumerate(chunks):
            raw_txt = str(self._model.recognize(ch.audio, sample_rate=TARGET_SR) or "").strip()
            txt = clean_indic_ctc_text(raw_txt)
            if txt:
                parts.append(txt)
            chunk_meta.append(
                {
                    "index": idx,
                    "start_s": round(ch.start_sample / float(TARGET_SR), 2),
                    "end_s": round(ch.end_sample / float(TARGET_SR), 2),
                    "duration_s": round(ch.duration_s, 2),
                    "text": txt,
                }
            )
        dt = time.perf_counter() - t0
        full_text = " ".join(parts)
        if self.lang == "mai" and full_text:
            from .mai_postprocess import normalize_maithili_ctc

            full_text = normalize_maithili_ctc(full_text)
        return {
            "text": full_text,
            "audio_seconds": audio_s,
            "infer_seconds": round(dt, 3),
            "rtf": round(dt / max(audio_s, 1e-6), 4),
            "chunks": chunk_meta,
            "model": self._model_tag,
            "lang": self.lang,
            "license": "MIT",
        }

    def transcribe_bytes(self, raw: bytes, max_chunk_s: float = 20.0) -> dict[str, Any]:
        """Decode audio bytes and transcribe with silence-aware chunking."""
        y, sr = decode_audio_bytes(raw)
        return self.transcribe_waveform(y, sample_rate=sr, max_chunk_s=max_chunk_s)

    def transcribe_file(self, path: str | Path, max_chunk_s: float = 20.0) -> dict[str, Any]:
        """Read an audio file from disk and transcribe it."""
        data, sr = sf.read(str(path), dtype="float32")
        return self.transcribe_waveform(data, sample_rate=int(sr), max_chunk_s=max_chunk_s)


_STT_CACHE: dict[str, IndicConformerOnnxSTT] = {}


def get_indic_stt(lang: str = "hi") -> IndicConformerOnnxSTT:
    key = "mai" if (lang or "hi").strip().lower() in ("mai", "maithili") else "hi"
    if key not in _STT_CACHE:
        _STT_CACHE[key] = IndicConformerOnnxSTT(lang=key)
    return _STT_CACHE[key]
