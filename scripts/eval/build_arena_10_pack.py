"""Build the 10-clip multi-language STT->TTS Arena pack:
  - 3 Hindi (CC-BY-4.0, FLEURS hi-IN, exact ref)
  - 3 English (CC-BY-4.0, FLEURS en-US, exact ref)
  - 2 Hinglish (Apache-2.0, addyo07/noisy-hinglish-asr hinglish_clean, exact ref)
  - 2 Extra:
      * 1 Indian English spoken digit (CC0-1.0, exact ref)
      * 1 Real 2-person phone call Speaker A (L) 15s segment (CC-BY-4.0, ear-check / no ref)

All generated audio stays under gitignored `data/audio/arena_10/`.
Manifest saved to `reports/arena_10_manifest.json`.
"""

from __future__ import annotations

import io
import json
import pathlib
import sys
import wave
from datetime import datetime, timezone

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "data" / "audio" / "arena_10"
MANIFEST_OUT = REPO_ROOT / "reports" / "arena_10_manifest.json"
BENCH_PATH = REPO_ROOT / "data" / "manifests" / "benchmark.jsonl"

HI_IDS = [
    ("fleurs_hi_in_train_14505163145074034352", "Hindi #1 — Time & UTC"),
    ("fleurs_hi_in_train_2532693893952286859", "Hindi #2 — Weather & 83 km/h"),
    ("fleurs_hi_in_train_15699926525953600994", "Hindi #3 — Nuanced + Number"),
]
EN_IDS = [
    ("fleurs_en_us_dev_1517", "English #1 — AI & Tech"),
    ("fleurs_en_us_dev_1521", "English #2 — Phone/Satellite Call"),
    ("fleurs_en_us_dev_1570", "English #3 — Tax Laws"),
]
EXTRA_DIGIT_ID = ("sd_en_in_00068", "Extra #1 — Indian EN Digit ('ten')")


def _wav_duration_s(p: pathlib.Path) -> float:
    with wave.open(str(p), "rb") as wf:
        return round(wf.getnframes() / float(wf.getframerate() or 16000), 2)


def _save_pcm16_wav(out_path: pathlib.Path, samples: np.ndarray, sr: int = 16000) -> float:
    x = np.asarray(samples, dtype=np.float32).reshape(-1)
    pk = float(np.max(np.abs(x))) if len(x) else 0.0
    if pk > 0.99:
        x = x * (0.90 / pk)
    pcm = np.clip(x * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return round(len(pcm) / float(sr), 2)


def _extract_hinglish_pair() -> list[dict]:
    pq_path = hf_hub_download(
        repo_id="addyo07/noisy-hinglish-asr",
        filename="data/golden/v1/splits/hinglish_clean.parquet",
        repo_type="dataset",
    )
    table = pq.read_table(pq_path)
    cols = table.column_names
    print(f"hinglish_clean.parquet cols: {cols} rows={table.num_rows}", flush=True)

    # Find text & audio columns dynamically
    text_col = next((c for c in ("transcription", "text", "transcript", "reference", "sentence") if c in cols), None)
    audio_col = next((c for c in ("audio", "audio_bytes", "wav") if c in cols), None)
    id_col = next((c for c in ("unit_id", "id", "utt_id", "sample_id", "key") if c in cols), None)
    if not text_col or not audio_col:
        raise RuntimeError(f"Unexpected parquet schema: {cols}")

    import soundfile as sf

    picked: list[dict] = []
    # Prefer crisp 4.0-11.0s clips containing BOTH Latin ASCII words AND Devanagari (or clear code-switch)
    candidates_mixed: list[tuple] = []
    candidates_any: list[tuple] = []

    limit = min(table.num_rows, 400)
    texts = table[text_col].slice(0, limit).to_pylist()
    audios = table[audio_col].slice(0, limit).to_pylist()
    ids = table[id_col].slice(0, limit).to_pylist() if id_col else [f"hl_{i}" for i in range(limit)]

    for idx, (uid, txt, aud) in enumerate(zip(ids, texts, audios)):
        txt_s = str(txt or "").strip()
        if len(txt_s.split()) < 4 or len(txt_s.split()) > 28:
            continue
        raw_bytes = None
        if isinstance(aud, dict):
            raw_bytes = aud.get("bytes")
        elif isinstance(aud, (bytes, bytearray)):
            raw_bytes = bytes(aud)
        if not raw_bytes:
            continue
        try:
            data, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
        except Exception:
            continue
        if data.ndim > 1:
            data = data.mean(axis=1)
        dur = len(data) / float(sr)
        if not (3.5 <= dur <= 12.0):
            continue
        has_deva = any("\u0900" <= ch <= "\u097f" for ch in txt_s)
        has_lat = any("a" <= ch.lower() <= "z" for ch in txt_s)
        item = (str(uid), txt_s, data, sr, round(dur, 2), has_deva and has_lat)
        if has_deva and has_lat:
            candidates_mixed.append(item)
        else:
            candidates_any.append(item)
        if len(candidates_mixed) >= 6:
            break

    pool = (candidates_mixed + candidates_any)[:2]
    print(f"Found mixed Deva+Latin={len(candidates_mixed)}, fallback={len(candidates_any)}", flush=True)
    for n, (uid, txt_s, data, sr, dur, is_mixed) in enumerate(pool, start=1):
        # Resample to 16k if needed using av or linear interp
        if sr != 16000:
            import av
            pcm_in = np.clip(data * 32767.0, -32768, 32767).astype(np.int16)
            resampler = av.AudioResampler(format="flt", layout="mono", rate=16000)
            frame = av.AudioFrame.from_ndarray(pcm_in[None, :], format="s16", layout="mono")
            frame.sample_rate = sr
            outs = [rf.to_ndarray().reshape(-1) for rf in resampler.resample(frame)]
            data = np.concatenate(outs) if outs else data
            sr = 16000
        out_p = OUT_DIR / f"hinglish_{n:02d}.wav"
        saved_dur = _save_pcm16_wav(out_p, data, sr=16000)
        picked.append(
            {
                "id": f"hinglish_{n:02d}",
                "category": "hinglish",
                "lang_hint": "hi",
                "label": f"Hinglish #{n} — Real Code-Switch ({'Deva+EN' if is_mixed else 'Roman/Mixed'})",
                "audio_rel": f"data/audio/arena_10/hinglish_{n:02d}.wav",
                "duration_s": saved_dur,
                "ref_text": txt_s,
                "source": "addyo07/noisy-hinglish-asr (hinglish_clean)",
                "license": "Apache-2.0",
                "orig_id": uid,
            }
        )
    return picked


def _extract_phone_call_15s() -> dict | None:
    src = REPO_ROOT / "data" / "audio" / "ccby_conversations_10" / "hi_000003_first45s_L.wav"
    if not src.is_file():
        return None
    out_p = OUT_DIR / "extra_phone_call_15s.wav"
    with wave.open(str(src), "rb") as wf:
        sr = wf.getframerate()
        sw = wf.getsampwidth()
        nch = wf.getnchannels()
        # Take 0s..18s where Speaker A (L) speaks clearly
        frames = wf.readframes(int(sr * 18.0))
    with wave.open(str(out_p), "wb") as wf:
        wf.setnchannels(nch)
        wf.setsampwidth(sw)
        wf.setframerate(sr)
        wf.writeframes(frames)
    return {
        "id": "extra_phone_call_15s",
        "category": "extra",
        "lang_hint": "hi",
        "label": "Extra #2 — Real Phone Call (Spk A, 18s)",
        "audio_rel": "data/audio/arena_10/extra_phone_call_15s.wav",
        "duration_s": _wav_duration_s(out_p),
        "ref_text": "",
        "source": "datahiveai/hindi-conversations-sample (hi_000003 L-ch)",
        "license": "CC-BY-4.0",
        "note": "Real unscripted phone call (no ground-truth ref — judge by ear + model agreement).",
    }


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bench_rows = {
        json.loads(l)["id"]: json.loads(l)
        for l in BENCH_PATH.read_text(encoding="utf-8").splitlines()
        if l.strip()
    }

    clips: list[dict] = []

    for cid, label in HI_IDS:
        r = bench_rows[cid]
        src = REPO_ROOT / r["audio_filepath"]
        clips.append(
            {
                "id": cid,
                "category": "hi",
                "lang_hint": "hi",
                "label": label,
                "audio_rel": r["audio_filepath"].replace("\\", "/"),
                "duration_s": round(float(r.get("duration") or _wav_duration_s(src)), 2),
                "ref_text": str(r.get("text") or "").strip(),
                "source": "google/fleurs (hi_in)",
                "license": str(r.get("license") or "CC-BY-4.0"),
            }
        )

    for cid, label in EN_IDS:
        r = bench_rows[cid]
        src = REPO_ROOT / r["audio_filepath"]
        clips.append(
            {
                "id": cid,
                "category": "en",
                "lang_hint": "en",
                "label": label,
                "audio_rel": r["audio_filepath"].replace("\\", "/"),
                "duration_s": round(float(r.get("duration") or _wav_duration_s(src)), 2),
                "ref_text": str(r.get("text") or "").strip(),
                "source": "google/fleurs (en_us)",
                "license": str(r.get("license") or "CC-BY-4.0"),
            }
        )

    clips.extend(_extract_hinglish_pair())

    # Extra #1: Indian EN spoken digit
    dr = bench_rows[EXTRA_DIGIT_ID[0]]
    clips.append(
        {
            "id": EXTRA_DIGIT_ID[0],
            "category": "extra",
            "lang_hint": "en",
            "label": EXTRA_DIGIT_ID[1],
            "audio_rel": dr["audio_filepath"].replace("\\", "/"),
            "duration_s": round(float(dr.get("duration") or 1.66), 2),
            "ref_text": str(dr.get("text") or "").strip(),
            "source": "spoken_digits_en_in",
            "license": str(dr.get("license") or "CC0-1.0"),
        }
    )

    # Extra #2: Real phone call Speaker A
    pc = _extract_phone_call_15s()
    if pc:
        clips.append(pc)

    payload = {
        "schema": "baatcheet.arena_10_manifest.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "counts": {
            "total": len(clips),
            "hi": sum(1 for c in clips if c["category"] == "hi"),
            "en": sum(1 for c in clips if c["category"] == "en"),
            "hinglish": sum(1 for c in clips if c["category"] == "hinglish"),
            "extra": sum(1 for c in clips if c["category"] == "extra"),
        },
        "clips": clips,
    }
    MANIFEST_OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {len(clips)} arena clips -> {MANIFEST_OUT}", flush=True)
    for c in clips:
        print(f"  [{c['category']:8s}] {c['id']} | {c['duration_s']}s | {c['license']} | ref={c['ref_text'][:65]!r}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
