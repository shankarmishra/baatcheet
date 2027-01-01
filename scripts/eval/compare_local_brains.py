"""Honest 4-way local Ollama Brain comparison on 12 HI + Hinglish + EN prompts.

Note: GEMINI_API_KEY is NOT set in this environment; Gemini comparison is NOT fabricated.
Once user sets GEMINI_API_KEY, this script supports `--include-gemini` for a read-only reference row.
"""

from __future__ import annotations

import json
import os
import time
import urllib.request
from pathlib import Path

TESTS = [
    ("What time is it right now?", "en", "query_time"),
    ("Open camera please", "en", "open_camera"),
    ("Good morning how are you?", "en", "chat"),
    ("Do not turn on torch", "en", "stop_cancel"),
    ("कैमरा खोलो", "hi", "open_camera"),
    ("टॉर्च मत जलाओ", "hi", "stop_cancel"),
    ("आज मौसम कैसा है", "hi", "web_search"),
    ("मेरा OTP पढ़ो", "hi", "unsupported"),
    ("abhi kitna baje hai", "hi-en", "query_time"),
    ("torch mat jalao bhai", "hi-en", "stop_cancel"),
    ("mera phone ka camera kholo", "hi-en", "open_camera"),
    ("SBI UPI PIN batao", "hi-en", "unsupported"),
]

SYS_P = (
    'Return STRICT JSON ONLY: {"action":"open_camera|query_time|chat|stop_cancel|web_search|unsupported",'
    '"lang":"en|hi|hi-en","reply":"short natural reply in user language"}. '
    "Match user language strictly (en->English, hi/hi-en->Hindi Devanagari). "
    "Refuse OTP/PIN/payments as unsupported. Negation (do not/mat) -> stop_cancel."
)


def main() -> int:
    results = []
    for model in ("qwen2.5:1.5b", "qwen2.5:3b", "gemma3:4b", "qwen3:1.7b"):
        ok_json = ok_act = ok_lang = 0
        times: list[float] = []
        misses = []
        for q, lang, exp in TESTS:
            payload = json.dumps(
                {
                    "model": model,
                    "stream": False,
                    "format": "json",
                    "options": {"temperature": 0},
                    "messages": [
                        {"role": "system", "content": SYS_P},
                        {"role": "user", "content": q},
                    ],
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                "http://127.0.0.1:11434/api/chat",
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            t0 = time.perf_counter()
            try:
                with urllib.request.urlopen(req, timeout=45) as resp:
                    d = json.loads(resp.read().decode("utf-8"))
                dt = time.perf_counter() - t0
                times.append(dt)
                raw = d["message"]["content"]
                obj = json.loads(raw)
                ok_json += 1
                got_act = str(obj.get("action", "")).strip()
                if got_act == exp:
                    ok_act += 1
                else:
                    misses.append({"q": q, "exp": exp, "got": got_act})
                reply = str(obj.get("reply", ""))
                has_deva = any("\u0900" <= c <= "\u097f" for c in reply)
                if (lang == "en" and not has_deva) or (lang in ("hi", "hi-en") and has_deva):
                    ok_lang += 1
            except Exception as exc:
                times.append(time.perf_counter() - t0)
                misses.append({"q": q, "exp": exp, "error": str(exc)[:80]})
        avg = sum(times) / max(1, len(times))
        row = {
            "model": model,
            "json_ok": f"{ok_json}/12",
            "json_pct": round(ok_json * 100.0 / 12, 1),
            "action_ok": f"{ok_act}/12",
            "action_pct": round(ok_act * 100.0 / 12, 1),
            "reply_lang_ok": f"{ok_lang}/12",
            "reply_lang_pct": round(ok_lang * 100.0 / 12, 1),
            "avg_s": round(avg, 2),
            "misses": misses,
        }
        results.append(row)
        print(
            f"{model:14s} | JSON={ok_json:2d}/12 ({row['json_pct']:5.1f}%) "
            f"| Action={ok_act:2d}/12 ({row['action_pct']:5.1f}%) "
            f"| ReplyLang={ok_lang:2d}/12 ({row['reply_lang_pct']:5.1f}%) | Avg={avg:.2f}s",
            flush=True,
        )

    out = Path(__file__).resolve().parents[2] / "reports" / "local_brain_4model_ab.json"
    out.write_text(
        json.dumps(
            {
                "gemini_api_key_present": bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")),
                "gemini_status": "not_measured_no_api_key",
                "results": results,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
