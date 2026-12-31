"""Clean-room audio quality control, WAV inspection, chunking, and ffmpeg transcoding."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import struct
import subprocess
from typing import Any, Iterable
import wave

TARGET_SAMPLE_RATE = 16000
TARGET_CHANNELS = 1
TARGET_BIT_DEPTH = 16
MAX_CLIP_DURATION_SEC = 30.0
MIN_CLIP_DURATION_SEC = 0.3
CHUNK_TARGET_MAX_SEC = 25.0
CHUNK_TARGET_MIN_SEC = 10.0


@dataclass(frozen=True)
class WavMetrics:
    """Acoustic and format metrics computed purely with Python stdlib."""

    audio_filepath: str
    sample_rate: int
    channels: int
    bit_depth: int
    num_frames: int
    duration: float
    clipping_ratio: float
    speech_ratio: float
    snr_db: float
    audio_sha256: str


@dataclass(frozen=True)
class QcResult:
    """Result of applying Vol 1 §4 quality thresholds."""

    passed: bool
    reasons: tuple[str, ...]
    chars_per_sec: float
    tts_ready: bool
    metrics: WavMetrics


def compute_file_sha256(path: str | Path) -> str:
    """Compute hex SHA-256 of a file using bounded streaming reads."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(65536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def transcode_to_canonical_wav(
    input_path: str | Path,
    output_path: str | Path,
    *,
    ffmpeg_bin: str = "ffmpeg",
    timeout_sec: int = 180,
) -> Path:
    """Transcode any audio/media input to 16 kHz, mono, 16-bit signed PCM WAV via ffmpeg."""
    src = Path(input_path)
    dst = Path(output_path)
    if not src.exists():
        raise FileNotFoundError(f"Source audio file not found: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(src),
        "-vn",
        "-ar",
        str(TARGET_SAMPLE_RATE),
        "-ac",
        str(TARGET_CHANNELS),
        "-sample_fmt",
        "s16",
        "-f",
        "wav",
        str(dst),
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_sec,
        check=False,
    )
    if proc.returncode != 0 or not dst.exists():
        raise RuntimeError(f"ffmpeg transcode failed (exit={proc.returncode}): {proc.stderr.strip()}")
    return dst


def inspect_wav(path: str | Path) -> WavMetrics:
    """Inspect a PCM WAV file using stdlib wave/struct and compute QC metrics."""
    wav_path = Path(path)
    if not wav_path.is_file():
        raise FileNotFoundError(f"WAV file not found: {wav_path}")

    sha256 = compute_file_sha256(wav_path)
    with wave.open(str(wav_path), "rb") as wf:
        channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        sample_rate = wf.getframerate()
        num_frames = wf.getnframes()
        bit_depth = sample_width * 8
        duration = (num_frames / float(sample_rate)) if sample_rate > 0 else 0.0

        if sample_width != 2 or channels < 1 or sample_rate <= 0:
            return WavMetrics(
                audio_filepath=str(wav_path).replace("\\", "/"),
                sample_rate=sample_rate,
                channels=channels,
                bit_depth=bit_depth,
                num_frames=num_frames,
                duration=round(duration, 4),
                clipping_ratio=0.0,
                speech_ratio=0.0,
                snr_db=0.0,
                audio_sha256=sha256,
            )

        frame_samples_per_window = max(1, int(sample_rate * 0.02))  # 20 ms analysis frames
        read_chunk_frames = frame_samples_per_window * 250  # ~5s per read chunk

        total_samples = 0
        clipped_samples = 0
        frame_rms_values: list[float] = []

        while True:
            raw_bytes = wf.readframes(read_chunk_frames)
            if not raw_bytes:
                break
            sample_count = len(raw_bytes) // 2
            samples = struct.unpack(f"<{sample_count}h", raw_bytes)
            total_samples += sample_count

            for s in samples:
                if s >= 32767 or s <= -32768:
                    clipped_samples += 1

            # Downmix multi-channel frames to mono RMS per 20 ms window
            step = frame_samples_per_window * channels
            for offset in range(0, sample_count, step):
                window = samples[offset : offset + step]
                if not window:
                    continue
                if channels == 1:
                    sq_sum = sum(v * v for v in window)
                    rms = math.sqrt(sq_sum / len(window))
                else:
                    mono_count = len(window) // channels
                    if mono_count == 0:
                        continue
                    sq_sum = 0.0
                    for idx in range(0, mono_count * channels, channels):
                        mono_val = sum(window[idx : idx + channels]) / channels
                        sq_sum += mono_val * mono_val
                    rms = math.sqrt(sq_sum / mono_count)
                frame_rms_values.append(rms)

    clipping_ratio = (clipped_samples / total_samples) if total_samples > 0 else 0.0
    if not frame_rms_values:
        speech_ratio = 0.0
        snr_db = 0.0
    else:
        sorted_rms = sorted(frame_rms_values)
        p10_idx = min(len(sorted_rms) - 1, max(0, int(len(sorted_rms) * 0.10)))
        noise_floor = sorted_rms[p10_idx]
        # Absolute PCM speech threshold bounded against steady-tone p10 edge cases.
        speech_threshold = max(180.0, min(noise_floor * 2.0, 1200.0))
        speech_frames = [r for r in frame_rms_values if r >= speech_threshold]
        quiet_frames = [r for r in frame_rms_values if r < speech_threshold]
        speech_ratio = len(speech_frames) / len(frame_rms_values)

        if speech_frames:
            active_rms = sum(speech_frames) / len(speech_frames)
            if quiet_frames:
                quiet_sorted = sorted(quiet_frames)
                quiet_median = quiet_sorted[len(quiet_sorted) // 2]
                if quiet_median > 1.0 and active_rms > quiet_median:
                    snr_db = 20.0 * math.log10(active_rms / quiet_median)
                else:
                    snr_db = 25.0
            else:
                snr_db = 25.0
        else:
            snr_db = 0.0

    return WavMetrics(
        audio_filepath=str(wav_path).replace("\\", "/"),
        sample_rate=sample_rate,
        channels=channels,
        bit_depth=bit_depth,
        num_frames=num_frames,
        duration=round(duration, 4),
        clipping_ratio=round(clipping_ratio, 6),
        speech_ratio=round(speech_ratio, 4),
        snr_db=round(snr_db, 2),
        audio_sha256=sha256,
    )


def evaluate_audio_qc(
    metrics: WavMetrics,
    *,
    text: str = "",
    lang_mix: str = "hi-en",
    slices: Iterable[str] | None = None,
    verification_status: str = "pending",
    snr_db_override: float | None = None,
) -> QcResult:
    """Evaluate Vol 1 §4 STT QC thresholds and TTS-readiness."""
    reasons: list[str] = []
    if metrics.sample_rate != TARGET_SAMPLE_RATE:
        reasons.append(f"invalid_sample_rate:{metrics.sample_rate}")
    if metrics.channels != TARGET_CHANNELS:
        reasons.append(f"invalid_channels:{metrics.channels}")
    if metrics.bit_depth != TARGET_BIT_DEPTH:
        reasons.append(f"invalid_bit_depth:{metrics.bit_depth}")

    is_silence = lang_mix.strip().lower() == "silence"
    is_noise_or_silence = lang_mix.strip().lower() in {"silence", "noise"}

    if metrics.duration < MIN_CLIP_DURATION_SEC:
        reasons.append(f"duration_too_short:{metrics.duration}")
    if not is_silence and metrics.duration > MAX_CLIP_DURATION_SEC:
        reasons.append(f"duration_too_long:{metrics.duration}")

    if metrics.clipping_ratio > 0.001:
        reasons.append(f"clipping_ratio_exceeded:{metrics.clipping_ratio}")

    if not is_noise_or_silence and metrics.speech_ratio < 0.20:
        reasons.append(f"speech_ratio_too_low:{metrics.speech_ratio}")

    stripped_text = text.strip()
    chars_per_sec = (len(stripped_text) / metrics.duration) if (metrics.duration > 0 and stripped_text) else 0.0
    slice_tokens = {str(s).strip().lower() for s in (slices or ()) if str(s).strip()}
    min_chars_per_sec = 1.0 if (slice_tokens & {"digits", "short_command"}) else 4.0
    if stripped_text and not is_noise_or_silence:
        if chars_per_sec < min_chars_per_sec or chars_per_sec > 30.0:
            reasons.append(f"chars_per_sec_out_of_range:{chars_per_sec:.2f}")

    effective_snr = snr_db_override if snr_db_override is not None else metrics.snr_db
    tts_ready = (
        len(reasons) == 0
        and metrics.duration >= 1.0
        and metrics.clipping_ratio <= 0.0005
        and metrics.speech_ratio >= 0.35
        and effective_snr >= 15.0
        and bool(stripped_text)
        and verification_status in {"verified", "corrected"}
    )

    return QcResult(
        passed=(len(reasons) == 0),
        reasons=tuple(reasons),
        chars_per_sec=round(chars_per_sec, 4),
        tts_ready=tts_ready,
        metrics=metrics,
    )


def chunk_wav_if_needed(
    wav_path: str | Path,
    output_dir: str | Path,
    *,
    stem_prefix: str | None = None,
    max_chunk_sec: float = CHUNK_TARGET_MAX_SEC,
    min_chunk_sec: float = MIN_CLIP_DURATION_SEC,
) -> list[dict[str, Any]]:
    """Chunk a canonical 16kHz mono s16 WAV >30s into 0.3s-25.0s segments with lineage."""
    src = Path(wav_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = inspect_wav(src)
    prefix = stem_prefix or src.stem

    if metrics.duration <= MAX_CLIP_DURATION_SEC:
        return [
            {
                "audio_filepath": str(src).replace("\\", "/"),
                "duration": metrics.duration,
                "lineage": {
                    "parent_audio": str(src).replace("\\", "/"),
                    "chunk_index": 0,
                    "start_sec": 0.0,
                    "end_sec": metrics.duration,
                },
            }
        ]

    if metrics.sample_rate != TARGET_SAMPLE_RATE or metrics.channels != TARGET_CHANNELS or metrics.bit_depth != TARGET_BIT_DEPTH:
        raise ValueError(f"chunk_wav_if_needed expects canonical 16kHz mono 16-bit WAV: {src}")

    with wave.open(str(src), "rb") as wf:
        sample_rate = wf.getframerate()
        total_frames = wf.getnframes()
        raw_bytes = wf.readframes(total_frames)

    samples = struct.unpack(f"<{total_frames}h", raw_bytes)
    window_frames = int(sample_rate * 0.02)  # 20ms
    max_frames = int(max_chunk_sec * sample_rate)
    min_search_frames = int(min(CHUNK_TARGET_MIN_SEC, max_chunk_sec * 0.5) * sample_rate)
    min_tail_frames = int(min_chunk_sec * sample_rate)

    chunks: list[dict[str, Any]] = []
    start_frame = 0
    chunk_idx = 0

    while start_frame < total_frames:
        remaining = total_frames - start_frame
        if remaining <= max_frames:
            end_frame = total_frames
        else:
            search_start = start_frame + min_search_frames
            search_end = min(total_frames, start_frame + max_frames)
            best_frame = search_end
            best_rms = float("inf")
            for pos in range(search_start, search_end - window_frames + 1, window_frames):
                seg = samples[pos : pos + window_frames]
                rms = math.sqrt(sum(v * v for v in seg) / len(seg))
                if rms < best_rms:
                    best_rms = rms
                    best_frame = pos + window_frames // 2
            end_frame = best_frame
            # Prevent a tiny <0.3s trailing tail by backing up the split point slightly.
            if 0 < (total_frames - end_frame) < min_tail_frames and (end_frame - start_frame) > (2 * min_tail_frames):
                end_frame = total_frames - min_tail_frames

        seg_bytes = raw_bytes[start_frame * 2 : end_frame * 2]
        chunk_path = out_dir / f"{prefix}_chunk{chunk_idx:03d}.wav"
        with wave.open(str(chunk_path), "wb") as out_wf:
            out_wf.setnchannels(TARGET_CHANNELS)
            out_wf.setsampwidth(2)
            out_wf.setframerate(TARGET_SAMPLE_RATE)
            out_wf.writeframes(seg_bytes)

        start_sec = round(start_frame / sample_rate, 4)
        end_sec = round(end_frame / sample_rate, 4)
        chunks.append(
            {
                "audio_filepath": str(chunk_path).replace("\\", "/"),
                "duration": round((end_frame - start_frame) / sample_rate, 4),
                "lineage": {
                    "parent_audio": str(src).replace("\\", "/"),
                    "chunk_index": chunk_idx,
                    "start_sec": start_sec,
                    "end_sec": end_sec,
                },
            }
        )
        chunk_idx += 1
        start_frame = end_frame

    return chunks
