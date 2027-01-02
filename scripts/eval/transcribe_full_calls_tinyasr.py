"""Run 100% FULL-LENGTH dual-channel stereo L/R STT using Telegram TinyASR (our #1 winner)
across ALL 10 downloaded CC-BY-4.0 phone calls (`157.3 min` total):
  - 3 Hindi (`hi_01..03`, 31.28 min)          -> tinyasr_hi
  - 2 Hinglish (`hinglish_01..02`, 24.48 min) -> tinyasr_hi
  - 3 English (`en_01..03`, 40.13 min)        -> tinyasr_en
  - 1 Italian (`other_it_01`, 54.72 min)      -> tinyasr_en (en-es-it-pt pack!)
  - 1 Russian (`other_ru_01`, 6.68 min)       -> tinyasr_en (honest unsupported-lang test)

Saves full untruncated `[Spk A (L)]` + `[Spk B (R)]` transcripts to `reports/full_transcripts/`
and summary JSON to `reports/full_10_calls_tinyasr_summary.json`.
"""

from __future__ import annotations

import json
import pathlib
import re
import sys
import time
from datetime import datetime, timezone

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from baatcheet_lab.arena_api import _float_to_pcm16_wav_bytes, decode_audio_channels_16k
from baatcheet_stt.tinyasr_engine import get_tinyasr_stt

MANIFEST = REPO / "reports" / "long_10_multilang_manifest.json"
OUT_DIR = REPO / "reports" / "full_transcripts"
SUMMARY_OUT = REPO / "reports" / "full_10_calls_tinyasr_summary.json"
LATIN_RE = re.compile(r"\b[A-Za-z]{2,}\b")


def _script_stats(txt: str) -> dict:
    letters = [ch for ch in txt if ch.isalpha()]
    if not letters:
        return {"deva_pct": 0.0, "latin_pct": 0.0, "punct": 0, "digits": 0, "en_tokens": 0}
    deva = sum(1 for ch in letters if "\u0900" <= ch <= "\u097f")
    lat = sum(1 for ch in letters if ("a" <= ch.lower() <= "z"))
    return {
        "deva_pct": round(deva / len(letters) * 100.0, 1),
        "latin_pct": round(lat / len(letters) * 100.0, 1),
        "punct": sum(1 for ch in txt if ch in ".,?!।;:"),
        "digits": sum(1 for ch in txt if ch.isdigit()),
        "en_tokens": len(LATIN_RE.findall(txt)),
    }


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    clips = json.loads(MANIFEST.read_text(encoding="utf-8"))["clips"]
    tiny = get_tinyasr_stt()

    rows = []
    t_grand = time.perf_counter()
    for idx, c in enumerate(clips, start=1):
        cid = c["id"]
        cat = c["category"]
        use_lang = "hi" if cat in ("hi", "hinglish") else "en"
        model_label = f"tinyasr_{use_lang}"
        mp3_path = REPO / c["audio_rel"]

        t0 = time.perf_counter()
        dec = decode_audio_channels_16k(mp3_path.read_bytes(), suffix=".mp3", max_seconds=None)
        dur_s = dec["used_duration_s"]
        is_dual = dec["is_dual_stereo"]

        ch_texts = []
        ch_words = {}
        for ch_name, arr in dec["channels"]:
            wav_b = _float_to_pcm16_wav_bytes(arr, 16000)
            res = tiny.transcribe_bytes(wav_b, lang=use_lang)
            t = (res.get("text") or "").strip()
            ch_words[ch_name] = len(t.split())
            ch_texts.append(f"=== {ch_name} ({len(t.split())} words) ===\n{t}\n")
        dt = round(time.perf_counter() - t0, 2)

        raw_joined = "\n\n".join(ch_texts)
        header = (
            f"# {c['label']} ({cid})\n"
            f"# Category: {cat} | Duration: {dur_s/60:.2f} min ({dur_s:.1f}s) | "
            f"Stereo L/R: {is_dual} (corr={dec['lr_corr']}) | Model: {model_label} | Time: {dt:.2f}s ({dur_s/max(dt,0.01):.1f}x RT)\n"
            f"# License: {c['license']} | Source: {c['source']}\n\n"
        )
        out_txt = OUT_DIR / f"{cid}_FULL_{model_label}.txt"
        out_txt.write_text(header + raw_joined, encoding="utf-8")

        all_words_text = " ".join(re.sub(r"===.*?===", "", s) for s in ch_texts)
        total_words = sum(ch_words.values())
        st = _script_stats(all_words_text)
        rows.append(
            {
                "id": cid,
                "label": c["label"],
                "category": cat,
                "model": model_label,
                "duration_min": round(dur_s / 60.0, 2),
                "duration_s": dur_s,
                "is_dual_stereo": is_dual,
                "lr_corr": dec["lr_corr"],
                "elapsed_s": dt,
                "realtime_x": round(dur_s / max(dt, 0.01), 1),
                "total_words": total_words,
                "channel_words": ch_words,
                "transcript_rel": f"reports/full_transcripts/{out_txt.name}",
                "preview": all_words_text.strip()[:260],
                **st,
            }
        )
        print(
            f"[{idx:02d}/{len(clips)}] {cid:16s} | {dur_s/60:5.2f}m | {model_label:10s} | "
            f"{dt:5.2f}s ({dur_s/max(dt,0.01):4.1f}x RT) | {total_words:5d}w {ch_words} | "
            f"EN={st['en_tokens']} punct={st['punct']} digits={st['digits']}",
            flush=True,
        )

    total_wall = round(time.perf_counter() - t_grand, 2)
    total_min = round(sum(r["duration_s"] for r in rows) / 60.0, 2)
    total_words = sum(r["total_words"] for r in rows)
    summary = {
        "schema": "baatcheet.full_10_calls_tinyasr_summary.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "calls_count": len(rows),
        "total_audio_min": total_min,
        "total_wall_s": total_wall,
        "overall_realtime_x": round((total_min * 60.0) / max(total_wall, 0.1), 1),
        "total_words_transcribed": total_words,
        "calls": rows,
    }
    SUMMARY_OUT.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== ALL {len(rows)} FULL CALLS DONE: {total_min} min in {total_wall}s ({summary['overall_realtime_x']}x RT) | {total_words} total words ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
