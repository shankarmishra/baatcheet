"""Synthesize (TTS) what EACH of the 4 STT models actually wrote on the real Hindi call,
compute an honest multi-metric accuracy/quality report across ALL 3 saved Hindi calls
(`hi_01_call`, `hi_02_call`, `hi_03_call`), save playable WAVs under `data/audio/tts_compare/`,
and save a clean report to `reports/hindi_3calls_stt_tts_report.json` + `.md`.

Pass `--play` to play each model's spoken output sequentially on the Windows PC speaker
with a spoken label ("Model 1, Telegram TinyASR Hindi", etc.).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import time
import unicodedata
import urllib.request
from datetime import datetime, timezone

REPO = pathlib.Path(__file__).resolve().parents[2]
RUNS_PATH = REPO / "data" / "long_arena_runs.json"
OUT_AUDIO = REPO / "data" / "audio" / "tts_compare"
OUT_JSON = REPO / "reports" / "hindi_3calls_stt_tts_report.json"
OUT_MD = REPO / "reports" / "hindi_3calls_stt_tts_report.md"
BASE_URL = "http://127.0.0.1:8787"

MODEL_LABELS = {
    "tinyasr_hi": ("1_tinyasr_hi", "Telegram TinyASR HI", "indic_hi_male", "hi"),
    "indicconformer_hi": ("2_indicconformer_hi", "AI4Bharat IndicConformer HI", "indic_hi_male", "hi"),
    "whisper_small": ("3_whisper_small", "OpenAI Whisper Small", "indic_hi_male", "hi"),
    "tinyasr_en": ("4_tinyasr_en", "Telegram TinyASR EN", "indic_en_male", "en"),
}


def _strip_spk_tags(text: str) -> str:
    """Take clean Speaker A (L) snippet for fair side-by-side listening."""
    t = str(text or "").strip()
    m = re.search(r"\[Spk A \(L\)\]\s*(.+?)(?=\n\[Spk B|$)", t, flags=re.S)
    if m:
        t = m.group(1).strip()
    else:
        t = re.sub(r"^\[Spk [AB] \([LR]\)\]\s*", "", t, flags=re.M).strip()
    return t[:210].strip()


def _script_metrics(text: str) -> dict:
    """Measure script purity, foreign-script leaks (Arabic/Tamil/etc.), punctuation & digits."""
    clean = re.sub(r"\[Spk [AB] \([LR]\)\]", "", str(text or ""))
    letters = [ch for ch in clean if ch.isalpha()]
    if not letters:
        return {"deva_pct": 0.0, "latin_pct": 0.0, "foreign_leak_chars": 0, "punct_count": 0, "digit_count": 0}
    deva = sum(1 for ch in letters if "\u0900" <= ch <= "\u097f")
    latin = sum(1 for ch in letters if ("a" <= ch.lower() <= "z"))
    foreign = len(letters) - deva - latin
    punct = sum(1 for ch in clean if ch in ".,?!।;:")
    digits = sum(1 for ch in clean if ch.isdigit())
    return {
        "deva_pct": round(deva / len(letters) * 100.0, 1),
        "latin_pct": round(latin / len(letters) * 100.0, 1),
        "foreign_leak_chars": foreign,
        "punct_count": punct,
        "digit_count": digits,
    }


def _synth_tts(text: str, voice: str, lang: str) -> bytes:
    payload = json.dumps({"text": text, "voice": voice, "lang": lang, "speed": 0.96}).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE_URL}/api/tts/speak",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def _lev(a: list[str], b: list[str]) -> int:
    n, m = len(a), len(b)
    if not n:
        return m
    if not m:
        return n
    prev = list(range(m + 1))
    curr = [0] * (m + 1)
    for i in range(1, n + 1):
        curr[0] = i
        for j in range(1, m + 1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (0 if a[i - 1] == b[j - 1] else 1))
        prev, curr = curr, prev
    return prev[m]


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFC", str(s or "")).lower()
    s = re.sub(r"[^\w\s\u0900-\u097f]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _roundtrip_score(wav_bytes: bytes, orig_text: str, lang: str) -> float:
    """Send TTS WAV back into TinyASR to verify how clearly a human/model hears the text."""
    sys.path.insert(0, str(REPO / "src"))
    from baatcheet_stt.tinyasr_engine import get_tinyasr_stt

    tiny = get_tinyasr_stt()
    res = tiny.transcribe_bytes(wav_bytes, lang=lang)
    ref = _norm(orig_text).split()
    hyp = _norm(res.get("text") or "").split()
    if not ref:
        return 0.0
    wer = _lev(ref, hyp) / len(ref)
    return round(max(0.0, (1.0 - wer) * 100.0), 1)


def _play_wav_windows(wav_path: pathlib.Path) -> None:
    import winsound

    winsound.PlaySound(str(wav_path), winsound.SND_FILENAME)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser()
    ap.add_argument("--play", action="store_true", help="Play all 4 model outputs out loud on Windows speakers")
    args = ap.parse_args()

    OUT_AUDIO.mkdir(parents=True, exist_ok=True)
    runs = json.loads(RUNS_PATH.read_text(encoding="utf-8"))

    # Use all 3 distinct 1-min Hindi calls for apples-to-apples aggregate stats!
    hi_1m = [r for r in runs if r.get("category") == "hi" and abs(float(r.get("duration_min") or 0) - 1.0) < 0.05]
    # Showcase TTS on hi_01_call 2.0m (latest run) if present, else hi_01_call 1.0m
    showcase = next((r for r in reversed(runs) if r.get("clip_id") == "hi_01_call"), hi_1m[0] if hi_1m else runs[-1])

    # Aggregate 3-call Hindi metrics
    agg: dict[str, dict] = {}
    for run in hi_1m:
        for m in run.get("results") or []:
            mid = m["id"]
            sm = _script_metrics(m.get("text_preview") or "")
            d = agg.setdefault(
                mid,
                {
                    "id": mid,
                    "name": m.get("name", mid),
                    "calls": 0,
                    "sec_per_min": [],
                    "rt_x": [],
                    "words": [],
                    "agree": [],
                    "deva_pct": [],
                    "foreign_chars": 0,
                    "punct": 0,
                    "digits": 0,
                },
            )
            d["calls"] += 1
            d["sec_per_min"].append(float(m.get("sec_per_min_audio") or 0))
            if m.get("realtime_x") is not None:
                d["rt_x"].append(float(m["realtime_x"]))
            d["words"].append(int(m.get("words") or 0))
            if m.get("agreement_pct") is not None:
                d["agree"].append(float(m["agreement_pct"]))
            d["deva_pct"].append(sm["deva_pct"])
            d["foreign_chars"] += sm["foreign_leak_chars"]
            d["punct"] += sm["punct_count"]
            d["digits"] += sm["digit_count"]

    summary_rows = []
    for mid, d in agg.items():
        summary_rows.append(
            {
                "id": mid,
                "name": d["name"],
                "calls": d["calls"],
                "avg_sec_per_min": round(sum(d["sec_per_min"]) / d["calls"], 2),
                "avg_rt_x": round(sum(d["rt_x"]) / len(d["rt_x"]), 1) if d["rt_x"] else None,
                "avg_words": round(sum(d["words"]) / d["calls"], 1),
                "avg_agreement_pct": round(sum(d["agree"]) / len(d["agree"]), 1) if d["agree"] else None,
                "avg_deva_purity_pct": round(sum(d["deva_pct"]) / d["calls"], 1),
                "foreign_script_leaks": d["foreign_chars"],
                "punct_marks_seen": d["punct"],
                "digits_seen": d["digits"],
            }
        )

    # Synthesize TTS for EACH of the 4 models on showcase call (`hi_01_call`)
    tts_items = []
    ordered_ids = ["tinyasr_hi", "indicconformer_hi", "whisper_small", "tinyasr_en"]
    res_map = {m["id"]: m for m in showcase.get("results") or []}
    print(f"=== GENERATING TTS FOR ALL 4 MODELS ({showcase['clip_id']} · {showcase['duration_min']}m) ===", flush=True)
    for idx, mid in enumerate(ordered_ids, start=1):
        m = res_map.get(mid)
        if not m:
            continue
        slug, label, voice, lang = MODEL_LABELS[mid]
        snippet = _strip_spk_tags(m.get("text_preview") or "")
        if not snippet:
            continue
        intro_txt = f"Model {idx}. {label}."
        intro_wav = _synth_tts(intro_txt, "indic_en_male", "en")
        out_wav = _synth_tts(snippet, voice, lang)
        out_path = OUT_AUDIO / f"{slug}_stt_tts.wav"
        intro_path = OUT_AUDIO / f"{slug}_intro.wav"
        out_path.write_bytes(out_wav)
        intro_path.write_bytes(intro_wav)
        rt_pct = _roundtrip_score(out_wav, snippet, lang)
        sm = _script_metrics(snippet)
        tts_items.append(
            {
                "order": idx,
                "model_id": mid,
                "label": label,
                "voice": voice,
                "lang": lang,
                "wav_path": str(out_path),
                "wav_rel": f"data/audio/tts_compare/{slug}_stt_tts.wav",
                "intro_path": str(intro_path),
                "stt_snippet": snippet,
                "stt_latency_s": m.get("latency_s"),
                "stt_words": m.get("words"),
                "agreement_pct": m.get("agreement_pct"),
                "tts_roundtrip_word_acc_pct": rt_pct,
                **sm,
            }
        )
        print(
            f"  [{idx}] {label:28s} | voice={voice:14s} | rt_acc={rt_pct:5.1f}% | "
            f"foreign={sm['foreign_leak_chars']} | saved={out_path.name}",
            flush=True,
        )

    report = {
        "schema": "baatcheet.hindi_3calls_stt_tts_report.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "calls_aggregated": [r["clip_id"] for r in hi_1m],
        "showcase_call": {"clip_id": showcase["clip_id"], "duration_min": showcase["duration_min"]},
        "aggregate_3calls": summary_rows,
        "tts_playback_items": tts_items,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Save clean readable Markdown report
    md_lines = [
        "# Baatcheet — 3 Hindi Real Calls STT Accuracy & TTS Playback Report",
        "",
        f"- **Generated:** `{report['generated_at']}`",
        f"- **Calls Aggregated (1 min stereo L/R each):** {', '.join(report['calls_aggregated'])}",
        f"- **Honesty Note:** Real unscripted `CC-BY-4.0` phone calls have NO ground-truth transcript — so we report **Cross-Model Agreement % (no ref)**, **Script Purity %**, **Foreign-Script Garbage Leaks**, **Punctuation/Digits**, **Speed (`s/min`, `× RT`)**, and **TTS Round-Trip Readability %** (never fabricated WER!).",
        "",
        "## 1. Aggregate Quality Across 3 Real Hindi Calls",
        "",
        "| Model | Avg `s/min` | Speed (`× RT`) | Avg Words | Agreement % (no ref) | Devanagari Purity % | Foreign Leaks | Punctuation | Digits |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in summary_rows:
        md_lines.append(
            f"| **{r['name']}** | `{r['avg_sec_per_min']}s` | `{r['avg_rt_x']}×` | `{r['avg_words']}` | "
            f"`{r['avg_agreement_pct']}%` | `{r['avg_deva_purity_pct']}%` | `{r['foreign_script_leaks']}` | "
            f"`{r['punct_marks_seen']}` | `{r['digits_seen']}` |"
        )
    md_lines += [
        "",
        f"## 2. TTS Spoken Back (`{showcase['clip_id']}`, `{showcase['duration_min']} min`)",
        "",
    ]
    for it in tts_items:
        md_lines.append(
            f"### {it['order']}. {it['label']} (`{it['voice']}`, round-trip readability **`{it['tts_roundtrip_word_acc_pct']}%`**)\n"
            f"- **Audio:** `{it['wav_rel']}`\n"
            f"- **Exact STT Text Spoken:** {it['stt_snippet']}\n"
        )
    OUT_MD.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"\nSAVED {OUT_JSON} and {OUT_MD}", flush=True)

    if args.play:
        print("\n=== PLAYING ALL 4 MODEL OUTPUTS ON PC SPEAKER ===", flush=True)
        for it in tts_items:
            print(f"🔊 Playing {it['order']}: {it['label']} -> {it['stt_snippet'][:80]}", flush=True)
            _play_wav_windows(pathlib.Path(it["intro_path"]))
            time.sleep(0.25)
            _play_wav_windows(pathlib.Path(it["wav_path"]))
            time.sleep(0.6)
        print("=== PLAYBACK COMPLETE ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
