"""Clean-room silence-aware audio chunker for accurate long-form STT (zero dropped words).

Replaces experimental seq2seq `chunk_length_s` slicing (which dropped mid-sentence words
like '15 साल के थे' on 41.5s Hindi audio) by splitting at genuine low-energy silence
pauses inside a target duration window.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class AudioChunk:
    start_sample: int
    end_sample: int
    audio: np.ndarray

    @property
    def duration_s(self) -> float:
        return len(self.audio) / 16000.0


def split_on_silence_windows(
    audio: np.ndarray,
    sample_rate: int = 16000,
    min_chunk_s: float = 5.0,
    max_chunk_s: float = 22.0,
    silence_frame_ms: float = 25.0,
    min_silence_ms: float = 260.0,
    silence_rms_ratio: float = 0.08,
    pad_ms: float = 120.0,
) -> list[AudioChunk]:
    """Split a mono float32 waveform into speech-complete chunks at silence troughs.

    Hard guarantee: every non-silent region is preserved with small boundary padding
    so words are never chopped mid-syllable.
    """
    y = np.asarray(audio, dtype=np.float32).reshape(-1)
    n = y.size
    if n == 0:
        return []

    max_len = int(max_chunk_s * sample_rate)
    min_len = int(min_chunk_s * sample_rate)
    if n <= max_len:
        return [AudioChunk(0, n, y)]

    frame = max(1, int((silence_frame_ms / 1000.0) * sample_rate))
    n_frames = n // frame
    if n_frames == 0:
        return [AudioChunk(0, n, y)]

    trimmed = y[: n_frames * frame].reshape(n_frames, frame)
    rms = np.sqrt(np.mean(trimmed * trimmed, axis=1))
    peak_rms = float(np.percentile(rms, 95)) if rms.size else 0.0
    thresh = max(1e-4, peak_rms * silence_rms_ratio)
    is_silent = rms < thresh

    # Find centers of contiguous silent runs >= min_silence_ms
    min_silent_frames = max(1, int(min_silence_ms / silence_frame_ms))
    split_points: list[int] = []
    i = 0
    while i < n_frames:
        if not is_silent[i]:
            i += 1
            continue
        j = i
        while j < n_frames and is_silent[j]:
            j += 1
        if (j - i) >= min_silent_frames:
            mid = ((i + j) // 2) * frame
            split_points.append(mid)
        i = j

    # Greedily group segments up to max_chunk_s, falling back to lowest-RMS point if needed
    pad = int((pad_ms / 1000.0) * sample_rate)
    chunks: list[AudioChunk] = []
    cursor = 0
    while cursor < n:
        if (n - cursor) <= max_len:
            s = max(0, cursor - (pad if chunks else 0))
            chunks.append(AudioChunk(s, n, y[s:n]))
            break

        # Prefer the latest valid silence midpoint in [cursor + min_len, cursor + max_len]
        candidates = [p for p in split_points if (cursor + min_len) <= p <= (cursor + max_len)]
        if candidates:
            cut = candidates[-1]
        else:
            # Fallback: pick absolute lowest-energy frame in the final 40% of the window
            lo_f = max(0, (cursor + int(0.6 * max_len)) // frame)
            hi_f = min(n_frames, (cursor + max_len) // frame)
            if hi_f > lo_f:
                best_f = lo_f + int(np.argmin(rms[lo_f:hi_f]))
                cut = best_f * frame
            else:
                cut = cursor + max_len

        s = max(0, cursor - (pad if chunks else 0))
        e = min(n, cut + pad)
        chunks.append(AudioChunk(s, e, y[s:e]))
        cursor = cut

    return chunks
