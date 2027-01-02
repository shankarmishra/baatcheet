"""Download and extract 1,000+ legal Apache-2.0 Hindi + Code-Mixed (HI-EN) audio clips
from `addyo07/noisy-hinglish-asr` AND merge with existing legal `train.jsonl` (CC-BY-4.0 / CC0-1.0).

Strictly excludes every audio SHA-256 present in `benchmark.jsonl` (206) and `sealed.jsonl` (211)
plus any arena held-out clips so evaluation remains 100% leak-free.

Outputs:
  - WAVs (gitignored): `data/audio/ft_hindi_hinglish/`
  - Combined manifest: `data/manifests/ft_pool_1000plus.jsonl`
  - Audit summary:     `reports/ft_pool_1000plus_audit.json`
"""

from __future__ import annotations

import hashlib
import io
import json
import pathlib
import sys
import wave
from datetime import datetime, timezone

import av
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import hf_hub_download

REPO = pathlib.Path(__file__).resolve().parents[2]
OUT_WAV_DIR = REPO / "data" / "audio" / "ft_hindi_hinglish"
OUT_MANIFEST = REPO / "data" / "manifests" / "ft_pool_1000plus.jsonl"
OUT_AUDIT = REPO / "reports" / "ft_pool_1000plus_audit.json"

SPLITS = [
    ("data/golden/v1/splits/hinglish_clean.parquet", "hinglish_clean", "hi-en"),
    ("data/golden/v1/splits/hinglish_noisy.parquet", "hinglish_noisy", "hi-en"),
    ("data/golden/v1/splits/hi_conv_clean.parquet", "hi_conv_clean", "hi"),
    ("data/golden/v1/splits/hi_conv_noisy.parquet", "hi_conv_noisy", "hi"),
    ("data/golden/v1/splits/read_hi.parquet", "read_hi", "hi"),
]


def _sha256_file(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _load_locked_shas() -> set[str]:
    locked: set[str] = set()
    for name in ("benchmark.jsonl", "sealed.jsonl"):
        p = REPO / "data" / "manifests" / name
        if not p.is_file():
            continue
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("audio_sha256"):
                locked.add(r["audio_sha256"])
    # Also lock the 2 Arena HI-EN clips so Arena eval stays honest
    arena_p = REPO / "reports" / "arena_10_manifest.json"
    if arena_p.is_file():
        for c in json.loads(arena_p.read_text(encoding="utf-8")).get("clips", []):
            ap = REPO / c["audio_rel"]
            if ap.is_file():
                locked.add(_sha256_file(ap))
    return locked


def _to_16k_mono_pcm16(raw_bytes: bytes) -> tuple[bytes, float, str]:
    data, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != 16000:
        pcm_in = np.clip(data * 32767.0, -32768, 32767).astype(np.int16)
        resampler = av.AudioResampler(format="flt", layout="mono", rate=16000)
        frame = av.AudioFrame.from_ndarray(pcm_in[None, :], format="s16", layout="mono")
        frame.sample_rate = sr
        outs = [rf.to_ndarray().reshape(-1) for rf in resampler.resample(frame)]
        data = np.concatenate(outs) if outs else data
    pk = float(np.max(np.abs(data))) if len(data) else 0.0
    if pk > 0.99:
        data = data * (0.90 / pk)
    pcm = np.clip(data * 32767.0, -32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(pcm.tobytes())
    wb = buf.getvalue()
    return wb, round(len(pcm) / 16000.0, 2), hashlib.sha256(wb).hexdigest()


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    OUT_WAV_DIR.mkdir(parents=True, exist_ok=True)
    locked_shas = _load_locked_shas()
    seen_shas = set(locked_shas)
    print(f"Loaded {len(locked_shas)} locked SHA-256 hashes (benchmark + sealed + arena).", flush=True)

    rows_out: list[dict] = []
    skipped_locked = 0
    skipped_dur = 0
    skipped_text = 0
    counts_by_source: dict[str, int] = {}

    # 1. Existing clean local train.jsonl (CC-BY-4.0 / CC0-1.0)
    train_p = REPO / "data" / "manifests" / "train.jsonl"
    for ln in train_p.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        rel = r["audio_filepath"]
        ap = REPO / rel
        if not ap.is_file():
            continue
        sha = r.get("audio_sha256") or _sha256_file(ap)
        if sha in seen_shas:
            skipped_locked += 1
            continue
        txt = str(r.get("text") or "").strip()
        if not txt:
            skipped_text += 1
            continue
        seen_shas.add(sha)
        src = str(r.get("source_id") or "local_train")
        counts_by_source[src] = counts_by_source.get(src, 0) + 1
        rows_out.append(
            {
                "id": r["id"],
                "audio_rel": rel.replace("\\", "/"),
                "duration_s": round(float(r.get("duration") or 0), 2),
                "text": txt,
                "lang": str(r.get("lang_mix") or "hi"),
                "source": src,
                "license": str(r.get("license") or "CC-BY-4.0"),
                "speaker": str(r.get("speaker") or "unknown"),
                "audio_sha256": sha,
                "split_origin": "local_train",
            }
        )
    print(f"Added {len(rows_out)} existing local train clips.", flush=True)

    # 2. Download & extract all 5 Apache-2.0 Hindi + Hinglish splits from addyo07/noisy-hinglish-asr
    for repo_file, split_name, lang_tag in SPLITS:
        pq_path = hf_hub_download("addyo07/noisy-hinglish-asr", repo_file, repo_type="dataset")
        table = pq.read_table(pq_path, columns=["unit_id", "transcription", "audio", "speaker_id", "duration_s"])
        added = 0
        sp_dir = OUT_WAV_DIR / split_name
        sp_dir.mkdir(parents=True, exist_ok=True)
        for i in range(table.num_rows):
            uid = str(table["unit_id"][i].as_py() or f"{split_name}_{i}")
            txt = str(table["transcription"][i].as_py() or "").strip()
            if not txt:
                skipped_text += 1
                continue
            aud = table["audio"][i].as_py()
            raw_b = aud.get("bytes") if isinstance(aud, dict) else (bytes(aud) if aud else None)
            if not raw_b:
                continue
            try:
                wav_b, dur_s, sha = _to_16k_mono_pcm16(raw_b)
            except Exception:
                continue
            if dur_s < 0.6 or dur_s > 22.0:
                skipped_dur += 1
                continue
            if sha in seen_shas:
                skipped_locked += 1
                continue
            seen_shas.add(sha)
            safe_uid = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in uid)[:64]
            out_wav = sp_dir / f"{safe_uid}_{i}.wav"
            out_wav.write_bytes(wav_b)
            rows_out.append(
                {
                    "id": f"nh_{split_name}_{i}_{safe_uid[:20]}",
                    "audio_rel": f"data/audio/ft_hindi_hinglish/{split_name}/{out_wav.name}",
                    "duration_s": dur_s,
                    "text": txt,
                    "lang": lang_tag,
                    "source": f"noisy_hinglish_{split_name}",
                    "license": "Apache-2.0",
                    "speaker": str(table["speaker_id"][i].as_py() or "unknown"),
                    "audio_sha256": sha,
                    "split_origin": split_name,
                }
            )
            added += 1
        counts_by_source[f"noisy_hinglish_{split_name}"] = added
        print(f"  {split_name:18s}: +{added:4d} clean unique clips (from {table.num_rows} rows)", flush=True)

    # Save manifest
    OUT_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with OUT_MANIFEST.open("w", encoding="utf-8") as fh:
        for r in rows_out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    total_hrs = round(sum(r["duration_s"] for r in rows_out) / 3600.0, 2)
    by_lang: dict[str, int] = {}
    for r in rows_out:
        by_lang[r["lang"]] = by_lang.get(r["lang"], 0) + 1
    audit = {
        "schema": "baatcheet.ft_pool_1000plus_audit.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_clips": len(rows_out),
        "total_hours": total_hrs,
        "by_lang": by_lang,
        "by_source": counts_by_source,
        "locked_hashes_checked": len(locked_shas),
        "skipped_locked_or_dup": skipped_locked,
        "skipped_duration": skipped_dur,
        "skipped_empty_text": skipped_text,
    }
    OUT_AUDIT.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== DONE ===", flush=True)
    print(json.dumps(audit, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
