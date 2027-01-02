"""Run ALL 10 long CC-BY-4.0 stereo phone calls one-by-one through `/api/arena/stt`
(3 Hindi + 3 English + 2 Hinglish + 2 Other: Italian & Russian).

Uses `max_seconds=120` (first 2 min of each call, split L/R = 4 min speech/call -> 40 min
effective channel audio!) so ALL 4 models (TinyASR HI, TinyASR EN, IndicConformer-HI,
chunked Whisper-Small) finish cleanly and populate the live Leaderboard on `:8787/arena`.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.request

BASE = "http://127.0.0.1:8787"
MAX_SEC = 60


def _post(path: str, payload: dict, timeout: int = 360) -> dict:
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
        clips = json.loads(r.read().decode("utf-8"))["clips"]
    print(f"Testing {len(clips)} long calls (first {MAX_SEC}s each, stereo L/R auto-split)...", flush=True)

    for idx, c in enumerate(clips, start=1):
        t0 = time.perf_counter()
        res = _post(
            "/api/arena/stt",
            {"clip_id": c["id"], "max_seconds": MAX_SEC, "include_whisper": True, "save_run": True},
            timeout=360,
        )
        wall = round(time.perf_counter() - t0, 1)
        print(
            f"\n[{idx:02d}/{len(clips)}] [{c['category']}] {c['id']} "
            f"(tested {res['duration_min']}m of {c['duration_min']}m, stereo={res['is_dual_stereo']}, wall={wall}s)",
            flush=True,
        )
        for m in res["results"]:
            ag = f"Agree={m['agreement_pct']}%" if m.get("agreement_pct") is not None else "Agree=—"
            lp = " LOOP!" if m.get("is_loop") else ""
            print(
                f"  #{m['rank']} {m['id']:18s} | {m['latency_s']:6.2f}s ({m['sec_per_min_audio']:5.2f}s/m) | "
                f"{m['words']:4d}w (EN={m['en_tokens']:3d}) | {ag:12s}{lp}",
                flush=True,
            )

    with urllib.request.urlopen(BASE + "/api/arena/rankings", timeout=10) as r:
        lb = json.loads(r.read().decode("utf-8"))["leaderboard"]
    print("\n=== OVERALL PER-LANGUAGE LEADERBOARD ===", flush=True)
    for cat, info in lb.items():
        print(f"\n--- {cat.upper()} ({info['calls_tested']} calls, {info['total_audio_min']} min) ---", flush=True)
        for m in info["models"]:
            print(
                f"  #{m['overall_rank']} {m['id']:18s} | wins={m['wins']} avg_rank={m['avg_rank']} | "
                f"{m['avg_sec_per_min']}s/min ({m['avg_rt_x']}x RT) | avg_words={m['avg_words']} | "
                f"agree={m['avg_agreement_pct']}% | loops={m['loops']}",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
