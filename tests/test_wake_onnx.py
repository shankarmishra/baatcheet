"""Unit + real-ONNX smoke tests for private Baatcheet-Wake v2 detector."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from baatcheet_wake.onnx_detector import (
    DEFAULT_THRESHOLD,
    DEFAULT_WAKE_ONNX,
    TTS_SPEAKING_THRESHOLD,
    compute_logmel_150,
    get_wake_detector,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_compute_logmel_shape_and_norm() -> None:
    y = np.sin(np.linspace(0, 200 * np.pi, 16000, dtype=np.float32))
    feat = compute_logmel_150(y)
    assert feat.shape == (40, 150)
    assert feat.dtype == np.float32
    assert np.isfinite(feat).all()
    assert abs(float(feat.mean())) < 0.05


def test_wake_detector_singleton_and_thresholds() -> None:
    a = get_wake_detector()
    b = get_wake_detector()
    assert a is b
    assert DEFAULT_THRESHOLD == 0.50
    assert TTS_SPEAKING_THRESHOLD == 0.78


@pytest.mark.skipif(not DEFAULT_WAKE_ONNX.is_file(), reason="Wake ONNX not present")
def test_wake_detector_scores_real_pos_and_neg_wavs() -> None:
    det = get_wake_detector()
    pos_m = REPO_ROOT / "data" / "manifests" / "wake_hey_mitter_positives.jsonl"
    neg_m = REPO_ROOT / "data" / "manifests" / "wake_hey_mitter_negatives.jsonl"
    if not pos_m.is_file() or not neg_m.is_file():
        pytest.skip("Wake manifests missing")

    pos_path = REPO_ROOT / json.loads(pos_m.read_text(encoding="utf-8").splitlines()[-1])["path"].replace("\\", "/")
    neg_path = REPO_ROOT / json.loads(neg_m.read_text(encoding="utf-8").splitlines()[-1])["path"].replace("\\", "/")
    p_res = det.score_bytes(pos_path.read_bytes())
    n_res = det.score_bytes(neg_path.read_bytes())
    assert 0.0 <= p_res["probability"] <= 1.0
    assert 0.0 <= n_res["probability"] <= 1.0
    assert p_res["onnx_size_mb"] < 1.0
    assert p_res["probability"] > n_res["probability"]
