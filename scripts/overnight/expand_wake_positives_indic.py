"""Expand Baatcheet-Wake ('Hey Mitter') positives from 76 -> 300+ using Indic-Tiny-TTS + OpenSLR 28.

Permissive licenses only:
  - sulabhkatiyar/indic-tiny-tts-hindi (CC-BY-4.0)
  - sulabhkatiyar/indic-tiny-tts-english (CC-BY-4.0)
  - OpenSLR 28 RIRS_NOISES (Apache-2.0)
Zero GPL / copyleft. Strictly 16 kHz mono PCM WAVs for openWakeWord training.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
import random
import sys
import time
import wave

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from baatcheet_stt.indic_onnx import resample_linear
from baatcheet_tts.indic_tiny import get_indic_tiny_tts

OUT_DIR = REPO_ROOT / "data" / "audio" / "wake" / "hey_mitter_positives"
MANIFEST = REPO_ROOT / "data" / "manifests" / "wake_hey_mitter_positives.jsonl"
NOISE_ROOT = REPO_ROOT / "data" / "audio" / "noise"

HI_PHRASES = [
    "हे मित्र",
    "हे मित्र!",
    "हे मित्तर",
    "ऐ मित्र",
    "सुनो हे मित्र",
    "ओ हे मित्र",
]
EN_PHRASES = [
    "Hey Mitter",
    "Hey Mitter!",
    "Hey Mitar",
    "Hey Mitter listen",
]
SPEEDS = (0.85, 0.95, 1.05, 1.15)
SNR_LEVELS = (None, 8.0, 14.0, 20.0)


def _find_noise_wavs() -> list[Path]:
    cands = sorted(REPO_ROOT.rglob("*.wav"))
    noise = [
        p
        for p in cands
        if ("rirs" in str(p).lower() or "noise" in str(p).lower())
        and "hey_mitter" not in str(p).lower()
        and p.stat().st_size > 2000
    ]
    return noise[:200]


def _mix_noise(clean: np.ndarray, noise_path: Path, snr_db: float, rng: random.Random) -> np.ndarray:
    try:
        n, sr = sf.read(str(noise_path), dtype="float32")
    except Exception:
        return clean
    n16 = resample_linear(n, int(sr), 16000)
    if n16.size < 400:
        return clean
    if n16.size < clean.size:
        reps = int(np.ceil(clean.size / n16.size))
        n16 = np.tile(n16, reps)
    start = rng.randint(0, max(0, n16.size - clean.size))
    seg = n16[start : start + clean.size]
    sig_rms = float(np.sqrt(np.mean(clean * clean))) + 1e-8
    noi_rms = float(np.sqrt(np.mean(seg * seg))) + 1e-8
    gain = sig_rms / (noi_rms * (10.0 ** (snr_db / 20.0)))
    mixed = clean + seg * gain
    pk = float(np.max(np.abs(mixed))) or 1.0
    if pk > 0.92:
        mixed = mixed * (0.92 / pk)
    return mixed.astype(np.float32)


def _write_wav16(path: Path, y: np.ndarray) -> None:
    pcm = (np.clip(y, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(pcm.tobytes())


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    existing: list[dict] = []
    seen_paths: set[str] = set()
    if MANIFEST.is_file():
        for ln in MANIFEST.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            existing.append(r)
            seen_paths.add(str(r.get("path") or "").replace("\\", "/"))

    noise_wavs = _find_noise_wavs()
    print(f"Existing positives: {len(existing)} | Noise WAVs found: {len(noise_wavs)}")

    tts = get_indic_tiny_tts()
    rng = random.Random(20261231)
    t0 = time.perf_counter()
    added = 0

    configs = [
        ("indic_hi_female", HI_PHRASES),
        ("indic_hi_male", HI_PHRASES),
        ("indic_en_female", EN_PHRASES),
        ("indic_en_male", EN_PHRASES),
    ]

    for voice_id, phrases in configs:
        for pi, phrase in enumerate(phrases):
            for spd in SPEEDS:
                res = tts.synthesize_wav(phrase, voice=voice_id, speed=spd, normalize=False)
                y24, sr = sf.read(io.BytesIO(res["wav_bytes"]), dtype="float32")
                y16 = resample_linear(y24, int(sr), 16000)
                if y16.size < 3200:
                    continue
                pk = float(np.max(np.abs(y16))) or 1.0
                y16 = (y16 * (0.85 / pk)).astype(np.float32)

                # Clean + 2 augmented SNR variants per synth
                aug_choices = [None, rng.choice([8.0, 14.0, 20.0])]
                if len(noise_wavs) >= 2:
                    aug_choices.append(rng.choice([8.0, 14.0]))

                for snr in aug_choices:
                    if snr is not None and not noise_wavs:
                        continue
                    tag = "clean" if snr is None else f"snr{int(snr)}"
                    fname = f"{voice_id}_p{pi}_s{int(round(spd * 100))}_{tag}_{added:04d}.wav"
                    rel_path = f"data/audio/wake/hey_mitter_positives/{fname}"
                    if rel_path in seen_paths:
                        continue
                    out_y = y16 if snr is None else _mix_noise(y16, rng.choice(noise_wavs), snr, rng)
                    _write_wav16(OUT_DIR / fname, out_y)
                    existing.append(
                        {
                            "phrase": phrase,
                            "speaker": voice_id,
                            "speed": spd,
                            "license": "CC-BY-4.0",
                            "source": "indic-tiny-tts-onnx",
                            "path": rel_path.replace("/", "\\"),
                            "aug": "clean" if snr is None else f"openslr28_snr_{int(snr)}db",
                            "duration_s": round(out_y.size / 16000.0, 3),
                        }
                    )
                    seen_paths.add(rel_path)
                    added += 1

    MANIFEST.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in existing) + "\n", encoding="utf-8")
    dt = time.perf_counter() - t0
    print(f"DONE in {dt:.1f}s | added={added} | total_positives={len(existing)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
