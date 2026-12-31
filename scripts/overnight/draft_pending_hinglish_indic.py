"""Run IndicConformer-HI 120M int8 ONNX (MIT) across all 130 local YouTube CC-BY Hinglish clips.

Populates `model_transcripts.indicconformer` honestly (does NOT auto-mark as verified without
a second independent STT consensus check!) and writes `reports/hinglish_130_indic_drafts.json`.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from baatcheet_stt.indic_onnx import get_indic_stt

QUEUE_PATH = REPO_ROOT / "data" / "manifests" / "pending_hinglish_queue.jsonl"
REPORT_PATH = REPO_ROOT / "reports" / "hinglish_130_indic_drafts.json"


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    stt = get_indic_stt("hi")
    if not stt.is_available():
        print("ERROR: IndicConformer-HI ONNX missing!", flush=True)
        return 1

    rows = [json.loads(l) for l in QUEUE_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    t0 = time.perf_counter()
    done = 0
    total_audio_s = 0.0
    total_infer_s = 0.0
    non_empty = 0

    for i, rec in enumerate(rows, 1):
        ap = REPO_ROOT / str(rec.get("audio_filepath") or "")
        if not ap.is_file():
            continue
        res = stt.transcribe_file(ap)
        txt = str(res.get("text") or "").strip()
        rec.setdefault("model_transcripts", {})
        rec["model_transcripts"]["indicconformer"] = txt
        if txt:
            non_empty += 1
        rec["verification_status"] = "draft_indic_awaiting_consensus" if txt else "empty_audio"
        total_audio_s += float(res.get("audio_seconds") or 0.0)
        total_infer_s += float(res.get("infer_seconds") or 0.0)
        done += 1
        if i % 20 == 0 or i == len(rows):
            print(
                f"  [{i}/{len(rows)}] non_empty={non_empty} audio={total_audio_s:.0f}s infer={total_infer_s:.1f}s RTF={total_infer_s/max(total_audio_s,1e-6):.3f}",
                flush=True,
            )

    QUEUE_PATH.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    report = {
        "model": "IndicConformer-HI 120M int8 ONNX (MIT) + clean_indic_ctc_text",
        "clips_processed": done,
        "non_empty": non_empty,
        "total_audio_s": round(total_audio_s, 2),
        "total_infer_s": round(total_infer_s, 2),
        "rtf": round(total_infer_s / max(total_audio_s, 1e-6), 4),
        "wall_s": round(time.perf_counter() - t0, 2),
        "sample_drafts": [
            {"id": r["id"], "duration": r.get("duration"), "indic": (r.get("model_transcripts") or {}).get("indicconformer")}
            for r in rows[:5]
        ],
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"DONE HINGLISH 130 DRAFTS: {done} clips, non_empty={non_empty}, RTF={report['rtf']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
