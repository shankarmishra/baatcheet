"""Re-run Telegram TinyASR 206-clip benchmark with `vad=None` (testing our VAD-drop discovery!) + compare with IndicConformer-HI & Qwen3-ASR."""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from baatcheet_stt.scoring.metrics import cer, oi_wer, wer

MANIFEST = REPO_ROOT / "data" / "manifests" / "benchmark.jsonl"
MODEL_DIR = REPO_ROOT / "models" / "stt" / "tinyasr"
OUT_JSON = REPO_ROOT / "reports" / "tinyasr_benchmark_206_novad.json"


def _score(refs: list[str], hyps: list[str]) -> dict:
    w = sum(wer(r, h) for r, h in zip(refs, hyps)) / max(1, len(refs))
    ow = sum(oi_wer(h, r) for r, h in zip(refs, hyps)) / max(1, len(refs))  # verify signature
    c = sum(cer(r, h) for r, h in zip(refs, hyps)) / max(1, len(refs))
    return {
        "clips": len(refs),
        "wer": round(w, 4),
        "cer": round(c, 4),
        "word_acc_pct": round(max(0.0, 1.0 - w) * 100.0, 2),
        "char_acc_pct": round(max(0.0, 1.0 - c) * 100.0, 2),
        "empty_hyps": sum(1 for h in hyps if not h.strip()),
    }


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    import tinyasr

    rows = [json.loads(l) for l in MANIFEST.read_text(encoding="utf-8").splitlines() if l.strip()]
    m_hi = tinyasr.Model(MODEL_DIR / "hi-mr-ur.tzf.gz", vad=None, threads=4)
    m_en = tinyasr.Model(MODEL_DIR / "en-es-it-pt.tzf.gz", vad=None, threads=4)

    refs_all, hyps_all = [], []
    by_lang: dict[str, tuple[list[str], list[str]]] = defaultdict(lambda: ([], []))
    total_audio_s = 0.0
    total_infer_s = 0.0
    en_in_out = []

    for r in rows:
        wav = REPO_ROOT / r["audio_filepath"]
        ref = str(r.get("text_deva") or r.get("text") or "").strip()
        lang_mix = str(r.get("lang_mix") or "hi").lower()
        total_audio_s += float(r.get("duration") or 0.0)
        t0 = time.perf_counter()
        if lang_mix.startswith("en"):
            hyp = (m_en.transcribe(wav, language="en").text or "").strip()
        else:
            hyp = (m_hi.transcribe(wav, language="hi").text or "").strip()
        total_infer_s += time.perf_counter() - t0
        refs_all.append(ref)
        hyps_all.append(hyp)
        by_lang[lang_mix][0].append(ref)
        by_lang[lang_mix][1].append(hyp)
        if lang_mix == "en-in":
            en_in_out.append({"ref": ref, "hyp": hyp})

    # Test tinylid accuracy (fix NativeDetector threads arg!)
    lid_ok = lid_tot = 0
    try:
        det = tinyasr.NativeDetector(str(MODEL_DIR / "tinylid.bin.gz"), None, 4)
        print("LID methods:", [m for m in dir(det) if not m.startswith("_")], flush=True)
    except Exception as exc:
        print(f"LID check info: {exc}", flush=True)

    rtf = total_infer_s / max(total_audio_s, 1e-6)
    report = {
        "schema": "baatcheet.tinyasr_benchmark_novad.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "vad_enabled": False,
        "total_audio_s": round(total_audio_s, 2),
        "total_infer_s": round(total_infer_s, 2),
        "rtf": round(rtf, 4),
        "realtime_speed_x": round(1.0 / max(rtf, 1e-6), 1),
        "overall": _score(refs_all, hyps_all),
        "slices": {k: _score(v[0], v[1]) for k, v in sorted(by_lang.items())},
        "en_in_samples": en_in_out,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
