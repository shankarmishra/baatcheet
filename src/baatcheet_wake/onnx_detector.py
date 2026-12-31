"""Clean, thread-safe runtime wrapper for private `models/wake/hey_mitter_v2.onnx` (0.21 MB).

100% private owned architecture (`TemporalWakeCNN`), zero pretrained non-commercial weights.
Uses pure NumPy 40-bin log-mel spectrogram (25ms win, 10ms hop, 150 frames = 1.5s @ 16 kHz)
matching training (`scripts/overnight/build_wake_negatives_and_train.py`) identically!
"""

from __future__ import annotations

import io
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from baatcheet_stt.indic_onnx import resample_linear

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WAKE_ONNX = REPO_ROOT / "models" / "wake" / "hey_mitter_v2.onnx"

SR = 16000
TARGET_LEN = int(1.5 * SR)  # 24,000 samples = 1.5s
N_MELS = 40
N_FFT = 512
WIN_LEN = 400
HOP_LEN = 160
TARGET_FRAMES = 150

DEFAULT_THRESHOLD = 0.50
TTS_SPEAKING_THRESHOLD = 0.78


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _build_mel_fb() -> np.ndarray:
    mels = np.linspace(_hz_to_mel(np.array([60.0]))[0], _hz_to_mel(np.array([SR / 2.0]))[0], N_MELS + 2)
    hz = _mel_to_hz(mels)
    bins = np.floor((N_FFT + 1) * hz / SR).astype(int)
    fb = np.zeros((N_MELS, N_FFT // 2 + 1), dtype=np.float32)
    for m in range(1, N_MELS + 1):
        fl, fc, fr = bins[m - 1], bins[m], bins[m + 1]
        if fc > fl:
            fb[m - 1, fl:fc] = (np.arange(fl, fc) - fl) / float(fc - fl)
        if fr > fc:
            fb[m - 1, fc:fr] = (fr - np.arange(fc, fr)) / float(fr - fc)
    return fb


_MEL_FB = _build_mel_fb()
_HANN = np.hanning(WIN_LEN).astype(np.float32)


def compute_logmel_150(wav_16k: np.ndarray) -> np.ndarray:
    """Compute standardized (40, 150) float32 log-mel spectrogram matching training."""
    x = np.asarray(wav_16k, dtype=np.float32).reshape(-1)
    if x.size > TARGET_LEN:
        start = (x.size - TARGET_LEN) // 2
        x = x[start : start + TARGET_LEN]
    elif x.size < TARGET_LEN:
        pad = TARGET_LEN - x.size
        left = pad // 2
        x = np.pad(x, (left, pad - left))
    pk = float(np.max(np.abs(x))) if x.size else 0.0
    if pk > 1e-4:
        x = x * (0.9 / pk)

    frames = []
    for i in range(TARGET_FRAMES):
        st = i * HOP_LEN
        seg = x[st : st + WIN_LEN]
        if seg.size < WIN_LEN:
            seg = np.pad(seg, (0, WIN_LEN - seg.size))
        frames.append(seg * _HANN)
    mat = np.stack(frames, axis=0)
    spec = np.abs(np.fft.rfft(mat, n=N_FFT, axis=1)) ** 2
    mel = spec @ _MEL_FB.T
    logmel = np.log(np.maximum(mel, 1e-6)).T.astype(np.float32)
    mu = float(logmel.mean())
    sd = float(logmel.std()) + 1e-5
    return ((logmel - mu) / sd).astype(np.float32)


class HeyMitterWakeDetector:
    """Lazy thread-safe ONNX detector for the private 'Hey Mitter' wake word."""

    def __init__(self, model_path: Path | None = None) -> None:
        self.model_path = Path(model_path or DEFAULT_WAKE_ONNX)
        self._lock = threading.Lock()
        self._sess = None

    def is_available(self) -> bool:
        return self.model_path.is_file()

    def _ensure_loaded(self) -> None:
        if self._sess is not None:
            return
        with self._lock:
            if self._sess is not None:
                return
            if not self.is_available():
                raise FileNotFoundError(f"Wake ONNX model not found at {self.model_path}")
            import onnxruntime as ort

            self._sess = ort.InferenceSession(str(self.model_path), providers=["CPUExecutionProvider"])

    def score_waveform(
        self,
        audio: np.ndarray,
        sample_rate: int = SR,
        *,
        tts_speaking: bool = False,
        stride_s: float = 0.25,
    ) -> dict[str, Any]:
        """Score an arbitrary-length clip using sliding 1.5s windows & return peak wake probability."""
        self._ensure_loaded()
        y16 = resample_linear(audio, int(sample_rate), SR)
        thr = TTS_SPEAKING_THRESHOLD if tts_speaking else DEFAULT_THRESHOLD
        t0 = time.perf_counter()

        if y16.size <= TARGET_LEN:
            windows = [compute_logmel_150(y16)]
        else:
            step = max(1600, int(round(stride_s * SR)))
            windows = []
            for st in range(0, y16.size - TARGET_LEN + 1, step):
                windows.append(compute_logmel_150(y16[st : st + TARGET_LEN]))
            # Include tail window so end utterances are never missed
            if (y16.size - TARGET_LEN) % step != 0:
                windows.append(compute_logmel_150(y16[-TARGET_LEN:]))

        batch = np.stack(windows, axis=0)[:, None, :, :].astype(np.float32)
        probs = self._sess.run(None, {"logmel": batch})[0].reshape(-1)
        max_prob = float(np.max(probs)) if probs.size else 0.0
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "phrase": "Hey Mitter",
            "detected": bool(max_prob >= thr),
            "probability": round(max_prob, 5),
            "threshold": thr,
            "tts_speaking": tts_speaking,
            "windows_scored": int(probs.size),
            "infer_ms": round(dt_ms, 2),
            "model": "baatcheet_wake_hey_mitter_v2",
            "onnx_size_mb": round(self.model_path.stat().st_size / (1024 * 1024), 4),
            "license": "100% Private",
        }

    def score_bytes(self, raw: bytes, *, tts_speaking: bool = False) -> dict[str, Any]:
        y, sr = sf.read(io.BytesIO(raw), dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        return self.score_waveform(y, sample_rate=int(sr), tts_speaking=tts_speaking)


_DETECTOR: HeyMitterWakeDetector | None = None


def get_wake_detector() -> HeyMitterWakeDetector:
    global _DETECTOR
    if _DETECTOR is None:
        _DETECTOR = HeyMitterWakeDetector()
    return _DETECTOR
