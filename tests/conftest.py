from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
from typing import Any

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return path


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records


def make_pcm_wav(
    path: Path,
    duration_sec: float = 2.0,
    sample_rate: int = 16000,
    channels: int = 1,
    bit_depth: int = 16,
    amplitude: float = 0.25,
    freq_hz: float = 440.0,
    silence: bool = False,
    clip_fraction: float = 0.0,
) -> Path:
    """Create a deterministic PCM WAV file using Python stdlib wave/struct."""
    path.parent.mkdir(parents=True, exist_ok=True)
    sampwidth = bit_depth // 8
    if sampwidth != 2:
        raise ValueError("Only 16-bit PCM WAV helper supported in test fixture")

    total_frames = max(1, int(round(duration_sec * sample_rate)))
    clip_count = int(total_frames * clip_fraction)
    frames = bytearray()
    max_val = 32767

    for i in range(total_frames):
        if silence:
            sample = 0
        elif i < clip_count:
            sample = 32767 if (i % 2 == 0) else -32768
        else:
            t = i / sample_rate
            # Speech-like modulated waveform (fundamental + harmonic)
            val = (
                0.7 * math.sin(2.0 * math.pi * freq_hz * t)
                + 0.3 * math.sin(2.0 * math.pi * (freq_hz * 1.5) * t)
            )
            sample = int(max(-32767, min(32767, round(val * amplitude * max_val))))
        packed = struct.pack("<h", sample)
        for _ in range(channels):
            frames.extend(packed)

    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sampwidth)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(frames))

    return path


def make_consent_json(
    consent_dir: Path,
    consent_id: str = "c_test_0001",
    commercial_ai_training: bool = True,
    withdrawal_supported: bool = True,
    voice_cloning_scope: str = "private_baatcheet_tts_only",
    retention_policy: str = "retain_until_withdrawal",
    filename: str = "consent.json",
    extra: dict[str, Any] | None = None,
) -> Path:
    consent_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "consent_id": consent_id,
        "license": "OWN-CONSENT-V3",
        "commercial_ai_training": commercial_ai_training,
        "voice_cloning_scope": voice_cloning_scope,
        "retention_policy": retention_policy,
        "withdrawal_supported": withdrawal_supported,
    }
    if extra:
        payload.update(extra)
    out = consent_dir / filename
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def make_manifest_record(
    tmp_path: Path,
    utt_id: str = "utt_000001",
    text: str = "मुझे meeting cancel करनी है",
    speaker: str = "spk_0001",
    session: str = "ses_0001",
    duration: float = 3.0,
    silence: bool = False,
    verification_status: str = "pending",
    variants: list[list[str]] | None = None,
    slices: list[str] | None = None,
    lang_mix: str = "hi-en",
    snr_db: float = 20.0,
    speech_ratio: float = 0.75,
    clipping_ratio: float = 0.0,
    split: str | None = None,
    license_name: str = "TEST-FIXTURE-ONLY",
    source_id: str = "test_fixture",
    consent_id: str | None = None,
    freq_hz: float = 440.0,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    wav_path = tmp_path / "audio" / f"{utt_id}.wav"
    make_pcm_wav(
        wav_path,
        duration_sec=duration,
        sample_rate=16000,
        channels=1,
        bit_depth=16,
        silence=silence,
        freq_hz=freq_hz,
        clip_fraction=clipping_ratio,
    )
    cps = round(len(text) / duration, 2) if (duration > 0 and text) else 0.0
    tts_ready = bool(
        not silence
        and text.strip()
        and duration >= 1.0
        and clipping_ratio <= 0.0005
        and speech_ratio >= 0.35
        and snr_db >= 15.0
        and verification_status in {"verified", "corrected"}
    )
    rec: dict[str, Any] = {
        "id": utt_id,
        "audio_filepath": str(wav_path),
        "duration": round(duration, 3),
        "sample_rate": 16000,
        "channels": 1,
        "bit_depth": 16,
        "audio_sha256": sha256_file(wav_path),
        "text": text,
        "text_deva": text,
        "text_verbatim": text,
        "variants": variants if variants is not None else [[tok] for tok in text.split()],
        "speaker": speaker,
        "session": session,
        "region": "Delhi-NCR",
        "age_band": "25-34",
        "device": "test_mic",
        "channel": "phone_mic",
        "snr_db": snr_db,
        "clipping_ratio": clipping_ratio,
        "speech_ratio": 0.0 if silence else speech_ratio,
        "chars_per_sec": cps,
        "lang_mix": "silence" if silence else lang_mix,
        "slices": slices if slices is not None else (["silence"] if silence else ["hinglish"]),
        "entities": [],
        "source_id": source_id,
        "license": license_name,
        "consent_id": consent_id,
        "tts_ready": tts_ready,
        "tts_source_sample_rate": 16000,
        "model_transcripts": {},
        "corrected_transcript": text if verification_status in {"verified", "corrected"} else None,
        "verification_status": verification_status,
    }
    if split is not None:
        rec["split"] = split
    if extra:
        rec.update(extra)
    return rec


def run_cli(
    target: str,
    args: list[str],
    cwd: Path | None = None,
    env_overrides: dict[str, str | None] | None = None,
    is_script: bool = False,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{SRC_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(SRC_ROOT)
    env["PYTHONUTF8"] = "1"
    if env_overrides:
        for k, v in env_overrides.items():
            if v is None:
                env.pop(k, None)
            else:
                env[k] = v

    cmd = [sys.executable, target, *args] if is_script else [sys.executable, "-m", target, *args]
    return subprocess.run(
        cmd,
        cwd=str(cwd or PROJECT_ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )


@pytest.fixture
def tmp_path() -> Path:
    """Windows-safe temporary directory avoiding locked pytest-of-<user> folder."""
    raw_dir = tempfile.mkdtemp(prefix="baatcheet_test_")
    path = Path(raw_dir)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


@pytest.fixture
def project_root() -> Path:
    return PROJECT_ROOT


@pytest.fixture
def wav_factory():
    return make_pcm_wav


@pytest.fixture
def record_factory():
    return make_manifest_record
