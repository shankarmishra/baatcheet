"""Unit tests for the local IndicConformer 120M int8 ONNX wrapper."""

from __future__ import annotations

import io
import wave

import numpy as np

from baatcheet_stt.indic_onnx import clean_indic_ctc_text, decode_audio_bytes, get_indic_stt, resample_linear


def _make_wav_bytes(samples: np.ndarray, sr: int = 24000) -> bytes:
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def test_resample_linear_downsamples_24k_to_16k() -> None:
    y = np.sin(np.linspace(0, 20 * np.pi, 24000, dtype=np.float32))
    out = resample_linear(y, 24000, 16000)
    assert out.dtype == np.float32
    assert abs(out.size - 16000) <= 1


def test_resample_linear_handles_stereo_and_empty() -> None:
    stereo = np.ones((400, 2), dtype=np.float32) * 0.5
    mono = resample_linear(stereo, 16000, 16000)
    assert mono.ndim == 1
    assert mono.size == 400
    assert np.allclose(mono, 0.5)
    assert resample_linear(np.zeros(0, dtype=np.float32), 16000, 16000).size == 0


def test_decode_audio_bytes_roundtrip() -> None:
    raw = _make_wav_bytes(np.zeros(1600, dtype=np.float32), sr=16000)
    y, sr = decode_audio_bytes(raw)
    assert sr == 16000
    assert y.size == 1600


def test_indic_stt_availability_and_singleton() -> None:
    a = get_indic_stt("hi")
    b = get_indic_stt("hi")
    m = get_indic_stt("mai")
    assert a is b
    assert m is not a
    assert isinstance(a.is_available(), bool)
    assert isinstance(m.is_available(), bool)


def test_clean_indic_ctc_text_normalizes_and_dedups_matras() -> None:
    assert clean_indic_ctc_text("  दानाावला नहिी प्रधानमन्त्रीीक  ") == "दानावला नहि प्रधानमन्त्रीक"
    assert clean_indic_ctc_text("ब\u0922\u093cैत") == "बढ़ैत"
    assert clean_indic_ctc_text("") == ""
