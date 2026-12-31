"""Unit tests for clean-room silence-aware long-audio STT chunker."""

from __future__ import annotations

import numpy as np

from baatcheet_stt.long_audio import split_on_silence_windows


def test_short_audio_stays_single_chunk() -> None:
    y = np.full(16000 * 10, 0.1, dtype=np.float32)
    chunks = split_on_silence_windows(y, sample_rate=16000, max_chunk_s=22.0)
    assert len(chunks) == 1
    assert chunks[0].start_sample == 0
    assert chunks[0].end_sample == len(y)


def test_splits_at_silence_and_covers_entire_waveform() -> None:
    sr = 16000
    speech1 = np.random.default_rng(1).normal(0, 0.15, sr * 12).astype(np.float32)
    gap = np.zeros(int(sr * 0.6), dtype=np.float32)
    speech2 = np.random.default_rng(2).normal(0, 0.15, sr * 14).astype(np.float32)
    speech3 = np.random.default_rng(3).normal(0, 0.15, sr * 10).astype(np.float32)
    y = np.concatenate([speech1, gap, speech2, gap, speech3])

    chunks = split_on_silence_windows(y, sample_rate=sr, min_chunk_s=5.0, max_chunk_s=20.0)
    assert len(chunks) >= 2
    assert chunks[0].start_sample == 0
    assert chunks[-1].end_sample == len(y)
    # Every sample must be covered with no dropped gap between consecutive chunks
    for a, b in zip(chunks, chunks[1:]):
        assert b.start_sample <= a.end_sample
    # First cut should fall inside the silence gap around 12.0s–12.6s (not mid-speech!)
    first_cut_s = chunks[0].end_sample / sr
    assert 11.9 <= first_cut_s <= 13.0


def test_empty_audio_returns_empty() -> None:
    assert split_on_silence_windows(np.array([], dtype=np.float32)) == []
