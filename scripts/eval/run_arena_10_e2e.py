"""Live E2E benchmark of ALL 10 Arena clips (3 HI + 3 EN + 2 Hinglish + 2 Extra)
against the live Voice Lab server (`http://127.0.0.1:8787/api/arena/*`).
Also tests full 8-voice TTS round-trip on the winning Hindi & English STT outputs!
"""

from __future__ import annotations

import json
import pathlib
import sys
import time
import urllib.request

BASE = "http://127.0.0.1:8787"
OUT = pathlib.Path(__file__).resolve().parents[2] / "reports" / "arena_10_results.json"


def _post(path: str, payload: dict, timeout: int = 180) -> dict:
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    with urllib.request.urlopen(BASE + "/api/arena/clips", timeout=10) as r:
        clips = json.loads(r.read().decode("utf-8"))
    print("CLIPS:", clips["counts"], flush=True)
    assert clips["counts"]["total"] == 10

    summary = []
    for c in clips["clips"]:
        t0 = time.perf_counter()
        res = _post("/api/arena/stt", {"clip_id": c["id"]}, timeout=180)
        dt = round(time.perf_counter() - t0, 1)
        row = {
            "id": c["id"],
            "label": c["label"],
            "cat": c["category"],
            "dur": c["duration_s"],
            "ref": c["ref_text"],
            "winner": res["winner_id"],
            "winner_basis": res["winner_basis"],
            "models": [],
        }
        print(f"\n=== [{c['category']}] {c['label']} ({c['duration_s']}s, wall={dt}s) ===", flush=True)
        if c["ref_text"]:
            print("  REF:", c["ref_text"], flush=True)
        for r in res["results"]:
            mark = " [BEST]" if r.get("is_winner") else ""
            if not r.get("available"):
                print(f"  {r['id']:18s} | UNAVAILABLE: {r.get('error')}", flush=True)
            else:
                acc = (
                    f"Word={r['word_acc_pct']}% Char={r['char_acc_pct']}%"
                    if r["word_acc_pct"] is not None
                    else "no-ref"
                )
                print(f"  {r['id']:18s} | {r['latency_ms']:7.1f}ms | {acc:28s}{mark} | {r['text'][:95]}", flush=True)
            row["models"].append(
                {
                    "id": r["id"],
                    "available": r.get("available", False),
                    "word_acc_pct": r.get("word_acc_pct"),
                    "char_acc_pct": r.get("char_acc_pct"),
                    "latency_ms": r.get("latency_ms"),
                    "text": r.get("text", ""),
                    "is_winner": r.get("is_winner", False),
                }
            )
        summary.append(row)

    # Full 8-voice TTS round-trip test on winning HI, EN, and Hinglish outputs
    for cat, lh in [("hi", "hi"), ("en", "en"), ("hinglish", "hi")]:
        hit = next((m["text"] for s in summary if s["cat"] == cat for m in s["models"] if m["is_winner"] and m["text"]), "")
        if not hit:
            continue
        tres = _post("/api/arena/tts", {"text": hit, "lang_hint": lh, "scope": "all8"}, timeout=120)
        ok_n = sum(1 for v in tres["results"] if v.get("audio_b64_wav"))
        print(f"\nTTS {cat.upper()} round-trip ({hit[:60]!r}): {ok_n}/{len(tres['results'])} voices OK!", flush=True)
        for v in tres["results"]:
            status = f"{v['latency_ms']}ms ({v.get('duration_s')}s)" if v.get("audio_b64_wav") else f"ERR: {v.get('error')}"
            print(f"  {v['id']:18s} -> {status}", flush=True)

    # Compute per-category model averages
    cats = ["hi", "en", "hinglish", "extra"]
    print("\n=== CATEGORY AVERAGES (WORD ACC %) ===", flush=True)
    for cat in cats:
        rows_c = [s for s in summary if s["cat"] == cat and s["ref"]]
        if not rows_c:
            continue
        mids = [m["id"] for m in rows_c[0]["models"]]
        parts = []
        for mid in mids:
            vals = [m["word_acc_pct"] for s in rows_c for m in s["models"] if m["id"] == mid and m["word_acc_pct"] is not None]
            lats = [m["latency_ms"] for s in rows_c for m in s["models"] if m["id"] == mid and m["available"]]
            if vals:
                parts.append(f"{mid}={sum(vals)/len(vals):.1f}% ({sum(lats)/len(lats):.0f}ms)")
        print(f"  {cat:8s} ({len(rows_c)} ref clips): " + " | ".join(parts), flush=True)

    OUT.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSAVED {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
