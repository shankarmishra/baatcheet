"""Head-to-head benchmark: qwen2.5:1.5b vs qwen2.5:3b (Apache-2.0) on 15 unseen prompts.

Scores language fidelity, absence of awkward foreign slang, conciseness, and latency.
Writes `reports/brain_model_benchmark.json` and recommends the winning local Brain.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
import time
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
from baatcheet_lab.voice_lab_server import detect_language  # noqa: E402

PROMPTS: list[tuple[str, str]] = [
    ("hi-en", "yaar aaj bahut thak gaya hoon kuch achha bolo"),
    ("hi-en", "kal interview hai thoda nervous feel ho raha hai"),
    ("hi-en", "chai peene ka mann ho raha hai baarish bhi ho rahi hai"),
    ("hi-en", "bhai phone slow chal raha hai kya karoon"),
    ("hi-en", "neend nahi aa rahi kuch halka idea do"),
    ("hi", "आज बहुत ज़्यादा काम था, थकान हो गई है।"),
    ("hi", "सुबह जल्दी उठने का एक अच्छा तरीका बताओ।"),
    ("hi", "क्या मुझे अभी थोड़ा पानी पी लेना चाहिए?"),
    ("hi", "मेरा मन पढ़ाई में नहीं लग रहा है।"),
    ("hi", "तुम कौन हो और मेरी क्या मदद कर सकते हो?"),
    ("en", "Give me one practical tip to stay calm before an exam."),
    ("en", "Summarize why sleep helps memory in one line."),
    ("en", "Suggest a quick 5-minute break idea at my desk."),
    ("en", "How do I stop procrastinating tonight?"),
    ("en", "Wish me good luck for tomorrow morning."),
]

_DEVA_RE = re.compile(r"[\u0900-\u097f]")
_HINGLISH_WORDS = {"yaar", "bhai", "arre", "arey", "hai", "hain", "kar", "karo", "lo", "thoda", "aaram", "chai", "paani", "sab", "theek", "ho", "jayega", "nahi", "mat", "bahut", "achha", "accha", "batao", "mann", "raha", "hoon", "ko", "ke", "ki", "ka", "se", "pe", "par", "mein"}
_BAD_SLANG = {"cuppa", "mate", "cheers", "bloke", "bloody"}


def _build_messages(msg: str, code: str) -> list[dict[str, str]]:
    if code == "hi":
        rule = "Reply ONLY in warm, natural Hindi (Devanagari script). Maximum 2 short spoken sentences."
    elif code == "hi-en":
        rule = "Reply ONLY in natural, warm Indian Roman Hinglish like a real friend. NEVER reply in pure English or British slang. Maximum 2 short spoken sentences."
    else:
        rule = "Reply warmly and concisely in natural English. Maximum 2 short spoken sentences."
    return [
        {"role": "system", "content": f"You are Baatcheet (wake word: Hey Mitter), a warm human-feeling assistant. {rule}"},
        {"role": "user", "content": "yaar mood off hai"},
        {"role": "assistant", "content": "Arre yaar, tension mat lo! Thoda break lo, paani piyo aur apna favourite gaana suno."},
        {"role": "user", "content": "मैं बहुत थक गया हूं"},
        {"role": "assistant", "content": "थोड़ा आराम कर लीजिए, पानी पीजिए और गहरी सांस लीजिए। सब ठीक हो जाएगा।"},
        {"role": "user", "content": "Quick focus tip please."},
        {"role": "assistant", "content": "Mute distractions for twenty minutes and finish just one small step first."},
        {"role": "user", "content": msg},
    ]


def _call_ollama(model: str, messages: list[dict[str, str]]) -> tuple[str, float]:
    t0 = time.monotonic()
    body = json.dumps({
        "model": model,
        "stream": False,
        "options": {"num_predict": 72, "temperature": 0.55},
        "messages": messages,
    }).encode("utf-8")
    req = urllib.request.Request("http://127.0.0.1:11434/api/chat", data=body, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=45) as r:
        data = json.loads(r.read().decode("utf-8"))
    return str((data.get("message") or {}).get("content") or "").strip(), round(time.monotonic() - t0, 2)


def _score_reply(expected_code: str, reply: str) -> dict[str, object]:
    words = [w.lower() for w in re.findall(r"[A-Za-z]+", reply)]
    has_deva = bool(_DEVA_RE.search(reply))
    hi_hits = sum(1 for w in words if w in _HINGLISH_WORDS)
    bad_hits = [w for w in words if w in _BAD_SLANG]
    lang_ok = (
        (expected_code == "hi" and has_deva)
        or (expected_code == "hi-en" and (hi_hits >= 2 or has_deva))
        or (expected_code == "en" and not has_deva and len(words) >= 4)
    )
    concise_ok = len(reply) <= 220
    score = (60 if lang_ok else 0) + (20 if concise_ok else 0) + (20 if not bad_hits else 0)
    return {"score": score, "lang_ok": lang_ok, "concise_ok": concise_ok, "bad_slang": bad_hits}


def run_benchmark(models: list[str]) -> dict[str, object]:
    summary: dict[str, object] = {}
    for m in models:
        rows = []
        tot_score = 0
        tot_lat = 0.0
        for exp_code, prompt in PROMPTS:
            try:
                reply, dt = _call_ollama(m, _build_messages(prompt, exp_code))
                sc = _score_reply(exp_code, reply)
            except Exception as exc:
                reply, dt = f"ERR:{exc}", 0.0
                sc = {"score": 0, "lang_ok": False, "concise_ok": False, "bad_slang": []}
            tot_score += int(sc["score"])  # type: ignore[arg-type]
            tot_lat += dt
            rows.append({"lang": exp_code, "prompt": prompt, "reply": reply, "latency_s": dt, **sc})
        avg_score = round(tot_score / len(PROMPTS), 1)
        avg_lat = round(tot_lat / len(PROMPTS), 2)
        summary[m] = {"avg_score": avg_score, "avg_latency_s": avg_lat, "lang_ok_count": sum(1 for r in rows if r["lang_ok"]), "rows": rows}
    winner = max(summary.keys(), key=lambda k: (summary[k]["avg_score"], -summary[k]["avg_latency_s"]))  # type: ignore[index]
    out = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "models": summary,
        "winner": winner,
    }
    p = REPO_ROOT / "reports" / "brain_model_benchmark.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def main() -> int:
    models = sys.argv[1:] or ["qwen2.5:1.5b", "qwen2.5:3b"]
    res = run_benchmark(models)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    compact = {m: {k: v for k, v in d.items() if k != "rows"} for m, d in res["models"].items()}  # type: ignore[union-attr]
    print(json.dumps({"winner": res["winner"], "summary": compact}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
