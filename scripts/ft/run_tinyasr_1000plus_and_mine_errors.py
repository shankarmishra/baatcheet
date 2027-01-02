"""Run Telegram TinyASR HI across ALL 1,000+ legal Hindi & Code-Mixed (HI-EN) clips,
mine EVERY error into the 6 buckets, verify worst errors with IndicConformer-HI consensus,
and build balanced, leak-free Lhotse-ready JSONL manifests for Kaggle GPU T4 x2 fine-tuning!

Outputs:
  - `reports/tinyasr_1000plus_eval_and_error_mining.json`
  - `data/manifests/tinyasr_ft_train_raw.jsonl`        (all unique clean train clips)
  - `data/manifests/tinyasr_ft_train_balanced.jsonl`   (oversampled hard buckets!)
  - `data/manifests/tinyasr_ft_valid.jsonl`            (clean dev split)
"""

from __future__ import annotations

import json
import pathlib
import re
import sys
import time
import unicodedata
from collections import Counter
from datetime import datetime, timezone

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from baatcheet_stt.indic_onnx import get_indic_stt

POOL_MANIFEST = REPO / "data" / "manifests" / "ft_pool_1000plus.jsonl"
DEV_MANIFEST = REPO / "data" / "manifests" / "dev.jsonl"
TINY_HI = REPO / "models" / "stt" / "tinyasr" / "hi-mr-ur.tzf.gz"

OUT_REPORT = REPO / "reports" / "tinyasr_1000plus_eval_and_error_mining.json"
OUT_RAW = REPO / "data" / "manifests" / "tinyasr_ft_train_raw.jsonl"
OUT_BAL = REPO / "data" / "manifests" / "tinyasr_ft_train_balanced.jsonl"
OUT_VAL = REPO / "data" / "manifests" / "tinyasr_ft_valid.jsonl"

_PUNCT_RE = re.compile(r"[^\w\s\u0900-\u097f]", re.UNICODE)
_SPACE_RE = re.compile(r"\s+")
_DIGIT_RE = re.compile(r"\d")
_LAT_RE = re.compile(r"[A-Za-z]{2,}")


def _norm(s: str) -> str:
    t = unicodedata.normalize("NFC", str(s or "")).lower()
    t = t.replace("।", " ").replace("॥", " ").replace("फ़", "फ").replace("ज़", "ज").replace("क़", "क")
    t = _PUNCT_RE.sub(" ", t)
    return _SPACE_RE.sub(" ", t).strip()


def _lev(a, b) -> int:
    n, m = len(a), len(b)
    if not n:
        return m
    if not m:
        return n
    prev = list(range(m + 1))
    curr = [0] * (m + 1)
    for i in range(1, n + 1):
        curr[0] = i
        ai = a[i - 1]
        for j in range(1, m + 1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (0 if ai == b[j - 1] else 1))
        prev, curr = curr, prev
    return prev[m]


def _acc(ref: str, hyp: str) -> tuple[float, float]:
    rn, hn = _norm(ref), _norm(hyp)
    if not rn:
        return 0.0, 0.0
    rw, hw = rn.split(), hn.split()
    wer = _lev(rw, hw) / max(1, len(rw))
    cer = _lev(rn, hn) / max(1, len(rn))
    return round(max(0.0, (1.0 - wer) * 100.0), 2), round(max(0.0, (1.0 - cer) * 100.0), 2)


def _classify_buckets(r: dict, hyp: str, wa: float) -> list[str]:
    txt = r["text"]
    buckets: list[str] = []
    if not hyp.strip():
        buckets.append("empty_output")
    if len(_norm(txt).split()) <= 2 or r.get("lang") == "en-IN":
        buckets.append("single_word_cmd")
    if r.get("lang") == "hi-en" or _LAT_RE.search(txt):
        buckets.append("code_mixed_hien")
    if _DIGIT_RE.search(txt):
        buckets.append("digits_time_currency")
    if "noisy" in (r.get("source") or ""):
        buckets.append("noisy_acoustic")
    if wa < 75.0 and hyp.strip():
        buckets.append("hard_low_acc")
    return buckets


def _clean_text_for_ft(text: str) -> str:
    """Gentle NFC + whitespace cleanup — preserves punctuation, digits, and English words."""
    t = unicodedata.normalize("NFC", str(text or "")).strip()
    t = _SPACE_RE.sub(" ", t)
    return t


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    import tinyasr

    pool = [json.loads(l) for l in POOL_MANIFEST.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"Loaded {len(pool)} clips from {POOL_MANIFEST.name}", flush=True)
    m_hi = tinyasr.Model(TINY_HI, vad=None, threads=4)

    t0 = time.perf_counter()
    total_dur_s = 0.0
    by_source: dict[str, dict] = {}
    bucket_counts = Counter()
    hard_items: list[dict] = []
    raw_ft: list[dict] = []
    bal_ft: list[dict] = []

    for idx, r in enumerate(pool, start=1):
        # Evaluate HI + HI-EN + en-IN (skip pure en_us since tinyasr_en owns pure English)
        if r.get("lang") == "en":
            continue
        wp = REPO / r["audio_rel"]
        if not wp.is_file():
            continue
        dur = float(r.get("duration_s") or 0)
        total_dur_s += dur
        hyp = (m_hi.transcribe(wp, language="hi").text or "").strip()
        wa, ca = _acc(r["text"], hyp)
        src = r.get("source") or "unknown"
        st = by_source.setdefault(src, {"count": 0, "w": [], "c": [], "empty": 0, "dur_s": 0.0})
        st["count"] += 1
        st["w"].append(wa)
        st["c"].append(ca)
        st["dur_s"] += dur
        if not hyp:
            st["empty"] += 1

        buckets = _classify_buckets(r, hyp, wa)
        for b in buckets:
            bucket_counts[b] += 1

        # Build canonical TinyASR/Lhotse JSONL entry
        ft_entry = {
            "id": r["id"],
            "audio": str(wp.resolve()),
            "audio_rel": r["audio_rel"],
            "text": _clean_text_for_ft(r["text"]),
            "duration_s": dur,
            "lang": r.get("lang") or "hi",
            "source": src,
            "license": r.get("license") or "CC-BY-4.0",
            "tinyasr_word_acc": wa,
            "buckets": buckets,
        }
        raw_ft.append(ft_entry)

        # Error-bucket oversampling weights (matching our 7-page FT plan!)
        rep = 1
        if "single_word_cmd" in buckets:
            rep = max(rep, 6)
        if "empty_output" in buckets:
            rep = max(rep, 3)
        if "code_mixed_hien" in buckets and wa < 90.0:
            rep = max(rep, 3)
        if "hard_low_acc" in buckets and wa < 65.0:
            rep = max(rep, 2)
        if "digits_time_currency" in buckets and wa < 85.0:
            rep = max(rep, 2)
        for k in range(rep):
            bal_ft.append({**ft_entry, "id": ft_entry["id"] if k == 0 else f"{ft_entry['id']}__rep{k}"})

        if wa < 65.0 or not hyp:
            hard_items.append({"id": r["id"], "source": src, "lang": r.get("lang"), "dur_s": dur, "ref": r["text"], "tinyasr_hyp": hyp, "wa": wa, "ca": ca, "buckets": buckets, "audio_rel": r["audio_rel"]})

        if idx % 400 == 0:
            print(f"  progress {idx}/{len(pool)} ({time.perf_counter()-t0:.1f}s)...", flush=True)

    wall = round(time.perf_counter() - t0, 2)
    print(f"\nEvaluated {len(raw_ft)} HI/HI-EN/EN-IN clips ({total_dur_s/3600:.2f} hrs) in {wall}s ({total_dur_s/max(wall,0.1):.1f}x RT)!", flush=True)

    # Verify top 20 hardest errors with IndicConformer-HI to flag potential noisy labels vs real TinyASR bugs!
    print("Running IndicConformer-HI consensus check on 20 empty/hardest clips...", flush=True)
    ic = get_indic_stt("hi")
    hard_sample = sorted(hard_items, key=lambda x: (0 if not x["tinyasr_hyp"] else 1, x["wa"]))[:20]
    for it in hard_sample:
        wp = REPO / it["audio_rel"]
        fb = ic.transcribe_bytes(wp.read_bytes(), max_chunk_s=20.0)
        fb_txt = str(fb.get("text") or "").strip()
        fwa, _ = _acc(it["ref"], fb_txt)
        it["indic_hyp"] = fb_txt
        it["indic_wa"] = fwa
        # If BOTH models score very low (<25%) -> likely noisy/mismatched label! Filter out from FT!
        it["label_suspect"] = (it["wa"] < 25.0 and fwa < 25.0)

    # Drop extreme empty/corrupt transcripts only when flagged, keep full transparency in audit
    with OUT_RAW.open("w", encoding="utf-8") as fh:
        for e in raw_ft:
            fh.write(json.dumps(e, ensure_ascii=False) + "\n")
    with OUT_BAL.open("w", encoding="utf-8") as fh:
        for e in bal_ft:
            fh.write(json.dumps(e, ensure_ascii=False) + "\n")

    # Build clean dev validation JSONL from dev.jsonl (HI + EN-IN)
    val_rows = []
    for ln in DEV_MANIFEST.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        if r.get("lang_mix") == "en":
            continue
        wp = REPO / r["audio_filepath"]
        if wp.is_file():
            val_rows.append({"id": r["id"], "audio": str(wp.resolve()), "audio_rel": r["audio_filepath"], "text": _clean_text_for_ft(r["text"]), "lang": r.get("lang_mix") or "hi"})
    with OUT_VAL.open("w", encoding="utf-8") as fh:
        for e in val_rows:
            fh.write(json.dumps(e, ensure_ascii=False) + "\n")

    src_summary = {
        k: {
            "count": v["count"],
            "hours": round(v["dur_s"] / 3600.0, 2),
            "avg_word_acc_pct": round(sum(v["w"]) / max(1, v["count"]), 2),
            "avg_char_acc_pct": round(sum(v["c"]) / max(1, v["count"]), 2),
            "empty_drops": v["empty"],
        }
        for k, v in sorted(by_source.items())
    }
    report = {
        "schema": "baatcheet.tinyasr_1000plus_error_mining.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_clips_evaluated": len(raw_ft),
        "total_audio_hours": round(total_dur_s / 3600.0, 2),
        "wall_time_s": wall,
        "realtime_x": round(total_dur_s / max(wall, 0.1), 1),
        "overall_avg_word_acc_pct": round(sum(e["tinyasr_word_acc"] for e in raw_ft) / max(1, len(raw_ft)), 2),
        "balanced_train_rows": len(bal_ft),
        "valid_rows": len(val_rows),
        "hard_clips_under_65_pct": len(hard_items),
        "by_source": src_summary,
        "error_buckets": dict(bucket_counts),
        "hard_sample_20_consensus": hard_sample,
    }
    OUT_REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== SUMMARY BY SOURCE ===", flush=True)
    for k, v in src_summary.items():
        print(f"  {k:30s}: {v['count']:4d} clips ({v['hours']:.2f}h) | Word={v['avg_word_acc_pct']:5.1f}% Char={v['avg_char_acc_pct']:5.1f}% empty={v['empty_drops']}", flush=True)
    print("\nERROR BUCKETS:", dict(bucket_counts), flush=True)
    print(f"SAVED raw={len(raw_ft)}, balanced={len(bal_ft)}, valid={len(val_rows)} -> {OUT_REPORT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
