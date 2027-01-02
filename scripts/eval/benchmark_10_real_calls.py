"""Download & benchmark 10 REAL 2-person Hindi/Hinglish phone conversations (CC-BY-4.0).

Source: `datahiveai/hindi-conversations-sample` (ungated, CC-BY-4.0 — 100% legal alternative
to scraping YouTube per `docs/DATA_RIGHTS_REGISTER.md`!).
Compares:
  - Telegram TinyASR v0.3.0 INT4 (`hi-mr-ur.tzf.gz`, 30.37 MB, Apache-2.0) — FULL call!
  - IndicConformer-HI 120M int8 ONNX (131.30 MB, MIT) — first 45s chunk of each call!
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import time
from datetime import datetime, timezone

from huggingface_hub import hf_hub_download

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from baatcheet_stt.indic_onnx import get_indic_stt

DATASET_ID = "datahiveai/hindi-conversations-sample"
OUT_DIR = REPO_ROOT / "data" / "audio" / "ccby_conversations_10"
TINY_MODEL = REPO_ROOT / "models" / "stt" / "tinyasr" / "hi-mr-ur.tzf.gz"
REPORT_OUT = REPO_ROOT / "reports" / "real_10_calls_comparison.json"


def _mp3_duration_s(path: pathlib.Path) -> float:
    import av

    with av.open(str(path)) as container:
        if container.duration:
            return round(float(container.duration) / 1_000_000.0, 1)
        return 0.0


def _first_n_sec_wav(mp3_path: pathlib.Path, out_wav: pathlib.Path, max_s: float = 45.0) -> bool:
    """Decode first `max_s` seconds to 16 kHz mono PCM16 WAV using PyAV (no external ffmpeg needed)."""
    import av
    import numpy as np
    import wave

    resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
    chunks: list[bytes] = []
    target_samples = int(16000 * max_s)
    got_samples = 0
    with av.open(str(mp3_path)) as container:
        for frame in container.decode(audio=0):
            for rf in resampler.resample(frame):
                arr = rf.to_ndarray()
                raw = arr.tobytes()
                chunks.append(raw)
                got_samples += len(raw) // 2
                if got_samples >= target_samples:
                    break
            if got_samples >= target_samples:
                break
    if got_samples == 0:
        return False
    pcm = b"".join(chunks)[: target_samples * 2]
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(pcm)
    return True


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    import tinyasr

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # 1. Check dataset README for exact license confirmation
    readme_p = hf_hub_download(repo_id=DATASET_ID, filename="README.md", repo_type="dataset")
    readme_txt = pathlib.Path(readme_p).read_text(encoding="utf-8", errors="replace")
    print("=== DATASET README PREVIEW ===", flush=True)
    print(readme_txt[:700], flush=True)
    print("==============================\n", flush=True)

    t_hi = tinyasr.Model(TINY_MODEL, vad=None, threads=4)
    i_hi = get_indic_stt("hi")

    rows = []
    total_dur_s = 0.0
    total_tiny_s = 0.0
    total_indic_s = 0.0

    for idx in range(1, 11):
        rel = f"preview/hi_{idx:06d}.mp3"
        local_mp3 = OUT_DIR / f"hi_{idx:06d}.mp3"
        if not local_mp3.is_file():
            dl = hf_hub_download(repo_id=DATASET_ID, filename=rel, repo_type="dataset", local_dir=str(OUT_DIR / "_hf"))
            local_mp3.write_bytes(pathlib.Path(dl).read_bytes())

        dur_s = _mp3_duration_s(local_mp3)
        total_dur_s += dur_s
        size_mb = round(local_mp3.stat().st_size / (1024 * 1024), 2)

        # Transcribe FULL 2-person call with Telegram TinyASR (fast 41.8× RT!)
        t0 = time.perf_counter()
        tiny_full = (t_hi.transcribe(local_mp3, language="hi").text or "").strip()
        tiny_s = round(time.perf_counter() - t0, 2)
        total_tiny_s += tiny_s

        # Decode first 45s -> 16 kHz mono WAV for fair apples-to-apples side-by-side compare
        wav45 = OUT_DIR / f"hi_{idx:06d}_first45s.wav"
        _first_n_sec_wav(local_mp3, wav45, max_s=45.0)
        t1 = time.perf_counter()
        tiny_45 = (t_hi.transcribe(wav45, language="hi").text or "").strip()
        tiny45_s = round(time.perf_counter() - t1, 3)

        t2 = time.perf_counter()
        ind_res = i_hi.transcribe_bytes(wav45.read_bytes(), max_chunk_s=20.0)
        indic_45 = (ind_res.get("text") or "").strip()
        indic45_s = round(time.perf_counter() - t2, 2)
        total_indic_s += indic45_s

        # Count English/Latin tokens & digits preserved (real Hinglish quality signal!)
        import re
        tiny_en_words = len(re.findall(r"\b[A-Za-z]{2,}\b", tiny_45))
        ind_en_words = len(re.findall(r"\b[A-Za-z]{2,}\b", indic_45))

        rows.append(
            {
                "id": f"hi_{idx:06d}",
                "audio_rel": f"data/audio/ccby_conversations_10/hi_{idx:06d}_first45s.wav",
                "duration_s": dur_s,
                "duration_min": round(dur_s / 60.0, 2),
                "size_mb": size_mb,
                "full_call_tinyasr_s": tiny_s,
                "full_call_rtf": round(tiny_s / max(dur_s, 1.0), 4),
                "full_call_words": len(tiny_full.split()),
                "full_call_preview": tiny_full[:350],
                "first45s_tinyasr_s": tiny45_s,
                "first45s_tinyasr_text": tiny_45,
                "first45s_tinyasr_en_tokens": tiny_en_words,
                "first45s_indic_s": indic45_s,
                "first45s_indic_text": indic_45,
                "first45s_indic_en_tokens": ind_en_words,
            }
        )
        print(
            f"[{idx:02d}/10] hi_{idx:06d} | {dur_s/60:.1f} min | TinyFull={tiny_s:.2f}s ({len(tiny_full.split())} words) "
            f"| 45s Tiny={tiny45_s:.2f}s (EN={tiny_en_words}) vs Indic={indic45_s:.2f}s (EN={ind_en_words})",
            flush=True,
        )

    summary = {
        "schema": "baatcheet.real_10_calls_comparison.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_dataset": DATASET_ID,
        "license": "CC-BY-4.0",
        "calls_count": len(rows),
        "total_audio_min": round(total_dur_s / 60.0, 2),
        "total_tinyasr_full_s": round(total_tiny_s, 2),
        "avg_tinyasr_realtime_x": round(total_dur_s / max(total_tiny_s, 0.1), 1),
        "avg_first45s_tinyasr_s": round(sum(r["first45s_tinyasr_s"] for r in rows) / max(1, len(rows)), 2),
        "avg_first45s_indic_s": round(sum(r["first45s_indic_s"] for r in rows) / max(1, len(rows)), 2),
        "total_en_tokens_tinyasr_45s": sum(r["first45s_tinyasr_en_tokens"] for r in rows),
        "total_en_tokens_indic_45s": sum(r["first45s_indic_en_tokens"] for r in rows),
        "calls": rows,
    }
    REPORT_OUT.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== DONE ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "calls"}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
