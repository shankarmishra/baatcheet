"""Reusable TTS -> STT round-trip pronunciation accuracy benchmark.

Scores live TTS voices using local IndicConformer-HI / IndicConformer-Mai int8 ONNX
against T1-normalized reference text, writing reports/tts_roundtrip_accuracy.json.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import tempfile
import time
import urllib.parse
import urllib.request

from baatcheet_stt.indic_onnx import get_indic_stt
from baatcheet_stt.scoring.metrics import wer

REPO_ROOT = Path(__file__).resolve().parents[2]
BASE = "http://127.0.0.1:8787"
OUT_JSON = REPO_ROOT / "reports" / "tts_roundtrip_accuracy.json"

TESTS = [
    ("indic_hi_female", "hi", "आज का दिन बहुत अच्छा है दोस्त, उम्मीद है आपका भी बढ़िया जाएगा।"),
    ("indic_hi_female", "hi", "₹1,25,000 का पेमेंट कल 10:30 बजे Dr. Sharma को भेजा।"),
    ("indic_hi_male", "hi", "आज का दिन बहुत अच्छा है दोस्त, उम्मीद है आपका भी बढ़िया जाएगा।"),
    ("indic_hi_male", "hi", "₹1,25,000 का पेमेंट कल 10:30 बजे Dr. Sharma को भेजा।"),
    ("hf_alpha", "hi", "आज का दिन बहुत अच्छा है दोस्त, उम्मीद है आपका भी बढ़िया जाएगा।"),
    ("hf_alpha", "hi", "₹1,25,000 का पेमेंट कल 10:30 बजे Dr. Sharma को भेजा।"),
    ("syspin_mai_female", "mai", "अहाँ केना छी? हम बहुत नीक छी, मिथिला में सब कुशल अछि।"),
    ("syspin_mai_male", "mai", "अहाँ केना छी? हम बहुत नीक छी, मिथिला में सब कुशल अछि।"),
]


def _clean_words(s: str) -> str:
    return " ".join(re.sub(r"[।,?!.:;₹]+", " ", s or "").split())


def main() -> int:
    stt_hi = get_indic_stt("hi")
    stt_mai = get_indic_stt("mai")
    rows = []
    with tempfile.TemporaryDirectory(prefix="bc_rt_") as td:
        tmp = Path(td)
        for idx, (voice, lang, text) in enumerate(TESTS):
            t0 = time.perf_counter()
            req = urllib.request.Request(
                f"{BASE}/api/tts/speak",
                data=json.dumps({"text": text, "voice": voice, "lang": lang}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=40) as r:
                wav = r.read()
                engine = r.headers.get("X-Baatcheet-TTS-Engine", "")
                norm = urllib.parse.unquote(r.headers.get("X-Baatcheet-Normalized-Text", "")) or text
                dur = r.headers.get("X-Baatcheet-TTS-Duration", "")
            tts_s = round(time.perf_counter() - t0, 3)
            wp = tmp / f"{idx}_{voice}.wav"
            wp.write_bytes(wav)
            stt = stt_mai if lang == "mai" else stt_hi
            res = stt.transcribe_file(str(wp))
            hyp = res.get("text", "") if isinstance(res, dict) else str(res)
            w_err = wer(_clean_words(norm), _clean_words(hyp))
            word_acc = round(max(0.0, (1.0 - w_err) * 100.0), 1)
            row = {
                "voice": voice,
                "engine": engine,
                "lang": lang,
                "tts_s": tts_s,
                "duration_s": dur,
                "word_acc_pct": word_acc,
                "input_text": text,
                "normalized_text": norm,
                "stt_heard": hyp,
            }
            rows.append(row)
            print(f"{voice:18s} | {lang:3s} | {tts_s:5.2f}s | WordAcc={word_acc:5.1f}% | {engine}", flush=True)
            print(f"  NORM: {norm}", flush=True)
            print(f"  HEAR: {hyp}", flush=True)
    report = {
        "schema": "baatcheet.tts_roundtrip_accuracy.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "scorer": "IndicConformer-HI/Mai 120M int8 ONNX",
        "results": rows,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
