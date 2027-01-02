"""Telegram TinyASR v0.3.0 INT4 wrapper (Apache-2.0, 41.8x realtime CPU).

Supports active Baatcheet scope (Hindi + Hinglish + Indian English):
  - `models/stt/tinyasr/hi-mr-ur.tzf.gz`     (30.37 MB — Hindi/Hinglish with digits, punctuation & Latin!)
  - `models/stt/tinyasr/en-es-it-pt.tzf.gz`  (30.71 MB — English with punctuation & capitalization!)
"""

from __future__ import annotations

from pathlib import Path
import tempfile
import threading
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TINYASR_DIR = REPO_ROOT / "models" / "stt" / "tinyasr"

_PACK_MAP = {
    "hi": ("hi-mr-ur.tzf.gz", "hi"),
    "hi-en": ("hi-mr-ur.tzf.gz", "hi"),
    "hinglish": ("hi-mr-ur.tzf.gz", "hi"),
    "en": ("en-es-it-pt.tzf.gz", "en"),
    "en-in": ("en-es-it-pt.tzf.gz", "en"),
}


class TinyAsrEngine:
    """Lazy thread-safe wrapper for Telegram TinyASR INT4 Zipformer models."""

    def __init__(self, model_dir: Path | None = None, *, threads: int = 4) -> None:
        self.model_dir = Path(model_dir or DEFAULT_TINYASR_DIR)
        self.threads = threads
        self._lock = threading.Lock()
        self._models: dict[str, Any] = {}

    def _pack_path(self, lang: str) -> tuple[Path, str]:
        fname, code = _PACK_MAP.get((lang or "hi").strip().lower(), _PACK_MAP["hi"])
        return self.model_dir / fname, code

    def is_available(self, lang: str = "hi") -> bool:
        try:
            import tinyasr  # noqa: F401
        except ImportError:
            return False
        p, _ = self._pack_path(lang)
        return p.is_file()

    def _ensure_model(self, lang: str) -> tuple[Any, str]:
        path, code = self._pack_path(lang)
        if not path.is_file():
            raise FileNotFoundError(f"TinyASR pack not found: {path}")
        if code in self._models:
            return self._models[code], code
        with self._lock:
            if code in self._models:
                return self._models[code], code
            import tinyasr

            # Note: vad=None avoids dropping short single-word commands like "ten", "six".
            model = tinyasr.Model(path, vad=None, threads=self.threads)
            self._models[code] = model
            return model, code

    def _pad_and_normalize_wav(self, audio_bytes: bytes, pad_s: float = 0.35) -> bytes | None:
        """Peak-normalize quiet audio and add leading/trailing silence (rescued 62/189 empties!)."""
        import io
        import wave
        import numpy as np

        try:
            with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
                if wf.getsampwidth() != 2 or wf.getnchannels() != 1:
                    return None
                sr = wf.getframerate()
                raw = wf.readframes(wf.getnframes())
            x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            if len(x) == 0:
                return None
            pk = float(np.max(np.abs(x)))
            if pk > 1e-4:
                x = x * (0.90 / pk)
            pad = np.zeros(int(sr * pad_s), dtype=np.float32)
            xp = np.concatenate([pad, x, pad])
            pcm = np.clip(xp * 32767.0, -32768, 32767).astype(np.int16)
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(pcm.tobytes())
            return buf.getvalue()
        except Exception:
            return None

    def transcribe_bytes(self, audio_bytes: bytes, *, lang: str = "hi", enable_pad_retry: bool = True) -> dict[str, Any]:
        if not audio_bytes:
            raise ValueError("Empty audio bytes")
        model, code = self._ensure_model(lang)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            tf.write(audio_bytes)
            tmp_path = Path(tf.name)
        try:
            t0 = time.perf_counter()
            res = model.transcribe(tmp_path, language=code)
            text = str(getattr(res, "text", "") or "").strip()
            pad_retried = False
            if not text and enable_pad_retry:
                padded = self._pad_and_normalize_wav(audio_bytes)
                if padded is not None:
                    tmp_path.write_bytes(padded)
                    res2 = model.transcribe(tmp_path, language=code)
                    t2 = str(getattr(res2, "text", "") or "").strip()
                    if t2:
                        text = t2
                        pad_retried = True
            infer_s = time.perf_counter() - t0
            return {
                "text": text,
                "infer_seconds": round(infer_s, 4),
                "model": f"telegram-tinyasr-int4-{code}",
                "lang": code,
                "license": "Apache-2.0",
                "pad_retry_rescued": pad_retried,
            }
        finally:
            tmp_path.unlink(missing_ok=True)


_DEFAULT_TINYASR: TinyAsrEngine | None = None


def get_tinyasr_stt() -> TinyAsrEngine:
    global _DEFAULT_TINYASR
    if _DEFAULT_TINYASR is None:
        _DEFAULT_TINYASR = TinyAsrEngine()
    return _DEFAULT_TINYASR
