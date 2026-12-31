"""Download a clean native Maithili CC-BY-4.0 benchmark from Firoj112/maithili_syspin_female_tts_22050
and benchmark IndicConformer-Mai 120M int8 ONNX (MIT) on real studio Maithili speech!

Strictly permissive licenses only:
  - Dataset: Firoj112/maithili_syspin_female_tts_22050 (CC-BY-4.0)
  - Model: ai4bharat/indic-conformer-600m-multilingual (exported IndicConformer-Mai 120M int8 ONNX, MIT)
Zero GPL / zero NC / zero fabricated numbers.
"""

from __future__ import annotations

import io
import json
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from baatcheet_stt.indic_onnx import get_indic_stt, resample_linear
from baatcheet_stt.scoring.metrics import cer, wer

PARQUET_URL = (
    "https://huggingface.co/datasets/Firoj112/maithili_syspin_female_tts_22050"
    "/resolve/main/data/train-00000-of-00019.parquet"
)
TMP_PARQUET = REPO_ROOT / "data" / "tmp_maithili_shard0.parquet"
OUT_WAV_DIR = REPO_ROOT / "data" / "audio" / "maithili_bench"
OUT_MANIFEST = REPO_ROOT / "data" / "manifests" / "maithili_benchmark.jsonl"
OUT_REPORT = REPO_ROOT / "reports" / "maithili_stt_benchmark.json"


def _download_parquet(url: str, dest: Path) -> None:
    if dest.is_file() and dest.stat().st_size > 400_000_000:
        print(f"Using cached parquet: {dest} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url} -> {dest} ...", flush=True)
    t0 = time.perf_counter()
    req = urllib.request.Request(url, headers={"User-Agent": "Baatcheet-Research/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, open(dest, "wb") as f:
        total = int(resp.headers.get("Content-Length") or 0)
        got = 0
        last_pct = -10
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
            got += len(chunk)
            if total > 0:
                pct = int(got * 100 / total)
                if pct >= last_pct + 20:
                    last_pct = pct
                    print(f"  {pct}% ({got / 1e6:.1f}/{total / 1e6:.1f} MB)", flush=True)
    print(f"Downloaded in {time.perf_counter() - t0:.1f}s", flush=True)


def _extract_audio_bytes(val) -> tuple[bytes | None, str | None]:
    if isinstance(val, dict):
        return val.get("bytes"), val.get("path")
    if isinstance(val, (bytes, bytearray)):
        return bytes(val), None
    return None, None


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    max_clips = 60
    stt = get_indic_stt("mai")
    if not stt.is_available():
        print("ERROR: IndicConformer-Mai ONNX not found!", flush=True)
        return 1

    # Check pyarrow / pandas availability
    try:
        import pyarrow.parquet as pq
    except ImportError:
        print("ERROR: pyarrow not installed!", flush=True)
        return 1

    _download_parquet(PARQUET_URL, TMP_PARQUET)

    table = pq.read_table(TMP_PARQUET)
    cols = table.column_names
    print(f"Parquet rows={table.num_rows} cols={cols}", flush=True)

    # Identify audio & text columns dynamically
    audio_col = next((c for c in cols if "audio" in c.lower()), None)
    text_col = next((c for c in cols if c.lower() in ("text", "transcript", "sentence", "transcription")), None)
    if not audio_col or not text_col:
        print(f"ERROR: Could not locate audio/text columns in {cols}", flush=True)
        return 1

    # Sample evenly across shard for diversity
    n = table.num_rows
    step = max(1, n // (max_clips + 10))
    OUT_WAV_DIR.mkdir(parents=True, exist_ok=True)

    records = []
    wers, cers = [], []
    total_audio_s = 0.0
    total_infer_s = 0.0
    t_all = time.perf_counter()

    audio_arr = table[audio_col]
    text_arr = table[text_col]

    for idx in range(0, n, step):
        if len(records) >= max_clips:
            break
        raw_text = text_arr[idx].as_py()
        ref = str(raw_text or "").strip()
        if len(ref) < 8:
            continue
        raw_audio = audio_arr[idx].as_py()
        ab, apath = _extract_audio_bytes(raw_audio)
        if ab is None:
            continue
        try:
            wav, sr = sf.read(io.BytesIO(ab), dtype="float32")
        except Exception:
            continue
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        dur_s = len(wav) / float(sr)
        if dur_s < 1.2 or dur_s > 18.0:
            continue

        wav16 = resample_linear(wav, int(sr), 16000)
        clip_name = f"mai_syspin_f_{len(records):03d}.wav"
        clip_path = OUT_WAV_DIR / clip_name
        sf.write(str(clip_path), wav16, 16000, subtype="PCM_16")

        res = stt.transcribe_bytes(clip_path.read_bytes())
        hyp = str(res.get("text") or "").strip()
        infer_s = float(res.get("infer_seconds") or 0.0)
        w = wer(ref, hyp)
        c = cer(ref, hyp)

        wers.append(w)
        cers.append(c)
        total_audio_s += dur_s
        total_infer_s += infer_s

        rec = {
            "id": clip_name.replace(".wav", ""),
            "audio_filepath": f"data/audio/maithili_bench/{clip_name}",
            "lang": "mai",
            "source": "Firoj112/maithili_syspin_female_tts_22050",
            "license": "CC-BY-4.0",
            "duration_s": round(dur_s, 3),
            "ref": ref,
            "hyp": hyp,
            "wer": round(w, 4),
            "cer": round(c, 4),
            "infer_s": round(infer_s, 4),
        }
        records.append(rec)
        if len(records) % 10 == 0:
            cur_wa = max(0.0, (1.0 - sum(wers) / len(wers)) * 100.0)
            cur_ca = max(0.0, (1.0 - sum(cers) / len(cers)) * 100.0)
            print(f"  [{len(records)}/{max_clips}] WordAcc={cur_wa:.2f}% CharAcc={cur_ca:.2f}%", flush=True)

    if not records:
        print("ERROR: Zero benchmark clips extracted!", flush=True)
        return 1

    avg_wer = sum(wers) / len(wers)
    avg_cer = sum(cers) / len(cers)
    word_acc = round(max(0.0, (1.0 - avg_wer) * 100.0), 2)
    char_acc = round(max(0.0, (1.0 - avg_cer) * 100.0), 2)
    rtf = round(total_infer_s / max(total_audio_s, 1e-6), 4)

    OUT_MANIFEST.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
        encoding="utf-8",
    )
    report = {
        "model": "IndicConformer-Mai 120M int8 ONNX (MIT)",
        "dataset": "Firoj112/maithili_syspin_female_tts_22050 (shard 0)",
        "license": "CC-BY-4.0",
        "clips": len(records),
        "total_audio_s": round(total_audio_s, 2),
        "total_infer_s": round(total_infer_s, 2),
        "rtf": rtf,
        "wer": round(avg_wer, 4),
        "cer": round(avg_cer, 4),
        "word_accuracy_pct": word_acc,
        "char_accuracy_pct": char_acc,
        "wall_s": round(time.perf_counter() - t_all, 2),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "sample_pairs": [
            {"id": r["id"], "ref": r["ref"], "hyp": r["hyp"], "wer": r["wer"], "cer": r["cer"]}
            for r in records[:5]
        ],
        "worst_pairs": sorted(
            [{"id": r["id"], "ref": r["ref"], "hyp": r["hyp"], "wer": r["wer"], "cer": r["cer"]} for r in records],
            key=lambda x: x["wer"],
            reverse=True,
        )[:5],
    }
    OUT_REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Clean up large temp parquet to keep disk tidy
    try:
        TMP_PARQUET.unlink(missing_ok=True)
        print("Cleaned temp parquet shard.", flush=True)
    except Exception:
        pass

    print(
        f"DONE MAITHILI BENCH: clips={len(records)} WordAcc={word_acc}% CharAcc={char_acc}% "
        f"WER={avg_wer:.4f} CER={avg_cer:.4f} RTF={rtf}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
