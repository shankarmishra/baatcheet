"""Expand Baatcheet-Wake ('Hey Mitter') positives from ~316 -> 1,000+ using ALL clean local engines:
  - Kokoro-82M (hf_alpha, hf_beta, hm_omega, hm_psi) [Apache-2.0]
  - Indic-Tiny-TTS (indic_hi_female, indic_hi_male, indic_en_female, indic_en_male) [CC-BY-4.0]
  - SYSPIN Maithili 30hr (syspin_mai_female, syspin_mai_male) [CC-BY-4.0]
  - OpenSLR 28 RIRS_NOISES augmentation (SNR 5/10/15/20 dB) + subtle pitch/speed/gain jitter [Apache-2.0]

Strictly 16 kHz mono PCM WAVs for openWakeWord training. Zero GPL / copyleft.
"""

from __future__ import annotations

import io
import json
import random
import sys
import time
import wave
from pathlib import Path

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from baatcheet_stt.indic_onnx import resample_linear
from baatcheet_tts.indic_tiny import get_indic_tiny_tts
from baatcheet_tts.kokoro_ipa import get_kokoro_tts
from baatcheet_tts.syspin_maithili import get_syspin_maithili_tts

OUT_DIR = REPO_ROOT / "data" / "audio" / "wake" / "hey_mitter_positives"
MANIFEST = REPO_ROOT / "data" / "manifests" / "wake_hey_mitter_positives.jsonl"
TARGET_TOTAL = 1050


def _find_noise_wavs() -> list[Path]:
    cands = sorted(REPO_ROOT.rglob("*.wav"))
    return [
        p
        for p in cands
        if ("rirs" in str(p).lower() or "noise" in str(p).lower())
        and "hey_mitter" not in str(p).lower()
        and p.stat().st_size > 2000
    ][:250]


def _mix_noise(clean: np.ndarray, noise_path: Path, snr_db: float, rng: random.Random) -> np.ndarray:
    try:
        n, sr = sf.read(str(noise_path), dtype="float32")
    except Exception:
        return clean
    n16 = resample_linear(n, int(sr), 16000)
    if n16.size < 400:
        return clean
    if n16.size < clean.size:
        n16 = np.tile(n16, int(np.ceil(clean.size / n16.size)))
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


def _pad_or_gain(y: np.ndarray, rng: random.Random) -> np.ndarray:
    # Subtle leading/trailing silence (50-220ms) + gain jitter (0.55-0.95) for real mic robustness
    lead = np.zeros(int(rng.uniform(0.05, 0.22) * 16000), dtype=np.float32)
    trail = np.zeros(int(rng.uniform(0.05, 0.22) * 16000), dtype=np.float32)
    out = np.concatenate([lead, y, trail])
    pk = float(np.max(np.abs(out))) or 1.0
    return (out * (rng.uniform(0.55, 0.95) / pk)).astype(np.float32)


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
    seen: set[str] = set()
    if MANIFEST.is_file():
        for ln in MANIFEST.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            existing.append(r)
            seen.add(str(r.get("path") or "").replace("\\", "/"))

    if len(existing) >= TARGET_TOTAL:
        print(f"Already at {len(existing)} >= {TARGET_TOTAL}!")
        return 0

    noise_wavs = _find_noise_wavs()
    print(f"Starting from {len(existing)} positives | target={TARGET_TOTAL} | noise={len(noise_wavs)}", flush=True)

    rng = random.Random(2026123102)
    t0 = time.perf_counter()
    added = 0

    kokoro = get_kokoro_tts()
    indic = get_indic_tiny_tts()
    syspin = get_syspin_maithili_tts()

    # 1) Generate clean base clips across Kokoro (4 voices) + SYSPIN Maithili (2 voices) + Indic-Tiny (4 voices)
    base_clips: list[tuple[str, str, str, str, np.ndarray]] = []  # (voice, phrase, license, source, wav16)

    if kokoro.is_available():
        k_phrases = ["हे मित्र", "हे मित्र!", "हे मित्तर", "सुनो हे मित्र", "अरे हे मित्र", "हैलो हे मित्र", "हे मित्र सुनो", "हे मित्र बताओ"]
        for v in ("hf_alpha", "hf_beta", "hm_omega", "hm_psi"):
            for p in k_phrases:
                for spd in (0.90, 1.05):
                    try:
                        res = kokoro.synthesize_wav(p, voice=v, speed=spd)
                        y, sr = sf.read(io.BytesIO(res["wav_bytes"]), dtype="float32")
                        y16 = resample_linear(y, int(sr), 16000)
                        if y16.size >= 3200:
                            base_clips.append((v, p, "Apache-2.0", "kokoro-82m-onnx", y16))
                    except Exception as e:
                        print(f"  kokoro skip {v} {p}: {e}", flush=True)
        print(f"  Kokoro base clips: {len(base_clips)}", flush=True)

    if syspin.is_available():
        m_phrases = ["हे मित्र", "हे मित्र!", "सुनू हे मित्र", "अरे हे मित्र", "हे मित्तर", "प्रणाम हे मित्र"]
        before_m = len(base_clips)
        for v in ("syspin_mai_female", "syspin_mai_male"):
            for p in m_phrases:
                try:
                    res = syspin.synthesize_wav(p, voice=v)
                    y, sr = sf.read(io.BytesIO(res["wav_bytes"]), dtype="float32")
                    y16 = resample_linear(y, int(sr), 16000)
                    if y16.size >= 3200:
                        base_clips.append((v, p, "CC-BY-4.0", "syspin-maithili-30hr", y16))
                except Exception as e:
                    print(f"  syspin skip {v} {p}: {e}", flush=True)
        print(f"  SYSPIN Maithili base clips: {len(base_clips) - before_m}", flush=True)

    if indic.is_available():
        before_i = len(base_clips)
        i_hi = ["हे मित्र", "हे मित्तर", "अरे हे मित्र", "सुनो हे मित्र", "भाई हे मित्र", "हे मित्र सुनो", "हे मित्र क्या हाल है"]
        i_en = ["Hey Mitter", "Hey Mitar", "Hi Hey Mitter", "Yo Hey Mitter", "Hello Hey Mitter", "Hey Mitter listen"]
        for v, plist in (("indic_hi_female", i_hi), ("indic_hi_male", i_hi), ("indic_en_female", i_en), ("indic_en_male", i_en)):
            for p in plist:
                for spd in (0.88, 1.0, 1.12):
                    try:
                        res = indic.synthesize_wav(p, voice=v, speed=spd, normalize=False)
                        y, sr = sf.read(io.BytesIO(res["wav_bytes"]), dtype="float32")
                        y16 = resample_linear(y, int(sr), 16000)
                        if y16.size >= 3200:
                            base_clips.append((v, p, "CC-BY-4.0", "indic-tiny-tts-onnx", y16))
                    except Exception:
                        pass
        print(f"  Indic-Tiny base clips: {len(base_clips) - before_i}", flush=True)

    if not base_clips:
        print("ERROR: No base clips generated!")
        return 1

    # 2) Write clean + multi-SNR + silence-jitter variants until TARGET_TOTAL
    rng.shuffle(base_clips)
    snr_pool = [5.0, 8.0, 10.0, 12.0, 15.0, 18.0, 22.0]
    pass_idx = 0
    while len(existing) < TARGET_TOTAL:
        for v, p, lic, src, y16 in base_clips:
            if len(existing) >= TARGET_TOTAL:
                break
            aug_y = _pad_or_gain(y16, rng)
            if pass_idx == 0 and rng.random() < 0.35:
                aug_tag = "clean_jitter"
                out_y = aug_y
            elif noise_wavs:
                snr = rng.choice(snr_pool)
                aug_tag = f"openslr28_snr_{int(snr)}db"
                out_y = _mix_noise(aug_y, rng.choice(noise_wavs), snr, rng)
            else:
                aug_tag = "clean_jitter"
                out_y = aug_y

            fname = f"v2_{v}_p{pass_idx}_{added:04d}.wav"
            rel_path = f"data/audio/wake/hey_mitter_positives/{fname}"
            if rel_path in seen:
                continue
            _write_wav16(OUT_DIR / fname, out_y)
            existing.append(
                {
                    "phrase": p,
                    "speaker": v,
                    "license": lic,
                    "source": src,
                    "path": rel_path.replace("/", "\\"),
                    "aug": aug_tag,
                    "duration_s": round(out_y.size / 16000.0, 3),
                }
            )
            seen.add(rel_path)
            added += 1
        pass_idx += 1
        if pass_idx > 20:
            break

    MANIFEST.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in existing) + "\n", encoding="utf-8")
    print(
        f"DONE WAKE V2 in {time.perf_counter() - t0:.1f}s | base={len(base_clips)} | added={added} | total={len(existing)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
