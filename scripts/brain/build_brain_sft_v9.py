"""Build Baatcheet-Brain SFT v9 dataset (STRICTLY Hindi + Hinglish + Indian English — ZERO Maithili!).

Upgrades from v8 (`1,951` rows -> v8 had `274` Maithili rows and weak `ocr_docgraph=24` -> 25% eval!):
  1. Drops all `mai` / `maithili_*` rows to match 2027-01-01 active product scope (`HI + Hinglish + EN`).
  2. Boosts `ocr_docgraph` from `24` -> `120+` diverse bill/receipt/KYC/GST/table/read-aloud prompts.
  3. Boosts `calling_dynamic` from `13` -> `55+` spoken-digit & contact dialing prompts.
  4. Keeps all `safety_refusals`, `negation_disambiguation` (`80%` on v8!), `screen_actions` (`87.5%` on v8!),
     `noisy_stt`, `device_live_cmds`, and `hostile` rows intact.
  5. Enforces strict deduplication (`overlap == 0`) & zero `risk_level` leaks.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import random

REPO_ROOT = Path(__file__).resolve().parents[2]
V8_PATH = REPO_ROOT / "data" / "manifests" / "brain_sft_v8.jsonl"
V9_PATH = REPO_ROOT / "data" / "manifests" / "brain_sft_v9.jsonl"
STATS_OUT = REPO_ROOT / "reports" / "brain_sft_v9_stats.json"

SYSTEM_PROMPT = (
    "You are Baatcheet-Brain (wake word: Hey Avi), a private, warm, human-feeling voice assistant "
    "for Hindi, Hinglish, and Indian English. Output valid JSON only with keys: action, args, "
    "reply, confidence. Use exact production actions: open_app, torch_on, torch_off, set_alarm, set_timer, "
    "set_volume, call, camera_read, screen_click, screen_scroll, screen_nav, screen_type, stop_cancel, "
    "chat, unsupported. Match the user's exact spoken language naturally in `reply`. Never output a risk level."
)

_OCR_TEMPLATES: list[tuple[str, str, str, str]] = [
    ("hi-en", "ye {doc} scan karo aur {ask}", "camera_read", "ठीक है, {doc} स्कैन करके पढ़ रहा हूँ।"),
    ("hi-en", "camera on karke {doc} padho", "camera_read", "कैमरा खोलकर {doc} पढ़ रहा हूँ।"),
    ("hi-en", "is {doc} mein {ask}", "camera_read", "इस {doc} से जानकारी निकाल रहा हूँ।"),
    ("hi", "इस {doc} को पढ़कर बताओ", "camera_read", "{doc} पढ़ रहा हूँ, अभी बताता हूँ।"),
    ("hi", "कैमरा खोलो और {doc} में {ask}", "camera_read", "कैमरा खोलकर {doc} देख रहा हूँ।"),
    ("en", "scan this {doc} and {ask}", "camera_read", "Scanning this {doc} now."),
    ("en", "read the {doc} and {ask}", "camera_read", "Reading the {doc} for you."),
    ("en", "open camera to read this {doc}", "camera_read", "Opening camera to read the {doc}."),
]

_OCR_DOCS = [
    ("bill", "bill"), ("receipt", "receipt"), ("GST invoice", "bill"),
    ("electricity bill", "bill"), ("medical prescription", "prescription"),
    ("KYC form", "form"), ("printed notice", "document"), ("medicine label", "label"),
    ("grocery parchi", "receipt"), ("bus ticket", "ticket"), ("parking slip", "receipt"),
    ("bank passbook page", "form"),
]
_OCR_ASKS = [
    ("total amount batao", "total amount"),
    ("GSTIN aur date check karo", "GSTIN and date"),
    ("total check karke batao", "verify total"),
    ("line items read karo", "read line items"),
    ("kya likha hai batao", "read text"),
    ("subtotal aur tax dikhao", "subtotal and tax"),
]


def _make_row(rid: str, bucket: str, lang: str, user: str, action: str, args: dict, reply: str) -> dict:
    return {
        "id": rid,
        "bucket": bucket,
        "lang": lang,
        "sub_tag": bucket,
        "source": "brain_sft_v9_hi_en_ocr_boost",
        "license": "Apache-2.0",
        "private_owner": "Baatcheet-Brain",
        "public_release": False,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
            {
                "role": "assistant",
                "content": json.dumps(
                    {"action": action, "args": args, "reply": reply, "confidence": "high"},
                    ensure_ascii=False,
                ),
            },
        ],
    }


def _norm(s: str) -> str:
    return " ".join((s or "").lower().split())


def main() -> int:
    rng = random.Random(20270102)
    kept: list[dict] = []
    seen_users: set[str] = set()
    dropped_mai = 0
    leaks = 0

    for line in V8_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        lang = str(obj.get("lang") or "").lower()
        bucket = str(obj.get("bucket") or "").lower()
        if lang == "mai" or bucket.startswith("maithili"):
            dropped_mai += 1
            continue
        msgs = obj.get("messages") or []
        if msgs and msgs[0].get("role") == "system":
            msgs[0]["content"] = SYSTEM_PROMPT
        user_txt = ""
        for m in msgs:
            if m.get("role") == "user":
                user_txt = str(m.get("content") or "")
                break
        key = _norm(user_txt)
        if not key or key in seen_users:
            continue
        if "risk_level" in json.dumps(msgs[-1] if msgs else {}):
            leaks += 1
            continue
        seen_users.add(key)
        kept.append(obj)

    # Boost ocr_docgraph (+100 unique rows across HI, Hinglish, EN)
    ocr_added = 0
    candidates = []
    for doc_label, doc_type in _OCR_DOCS:
        for ask_hi, ask_en in _OCR_ASKS:
            for lang, tpl, act, rep_tpl in _OCR_TEMPLATES:
                ask_txt = ask_en if lang == "en" else ask_hi
                u = tpl.format(doc=doc_label, ask=ask_txt)
                r = rep_tpl.format(doc=doc_label)
                candidates.append((lang, u, act, {"question": ask_txt, "doc_type": doc_type}, r))
    rng.shuffle(candidates)
    for lang, u, act, args, r in candidates:
        if ocr_added >= 100:
            break
        k = _norm(u)
        if k in seen_users:
            continue
        seen_users.add(k)
        ocr_added += 1
        kept.append(_make_row(f"v9_ocr_{ocr_added:03d}", "ocr_docgraph", lang, u, act, args, r))

    # Boost calling_dynamic (+44 unique HI/Hinglish/EN rows)
    call_seeds = [
        ("hi-en", "mummy ko call lagao", {"contact": "mummy"}, "मम्मी को कॉल लगा रहा हूँ।"),
        ("hi-en", "papa ko phone milao", {"contact": "papa"}, "पापा को कॉल लगा रहा हूँ।"),
        ("hi-en", "rahul bhai ko call karo", {"contact": "rahul"}, "राहुल भाई को कॉल लगा रहा हूँ।"),
        ("hi-en", "dialer khol ke 9876543210 dial karo", {"number": "9876543210"}, "9876543210 डायल कर रहा हूँ।"),
        ("hi-en", "number 9811223344 pe call lagao", {"number": "9811223344"}, "9811223344 पर कॉल लगा रहा हूँ।"),
        ("hi", "अमित को फोन लगाओ", {"contact": "amit"}, "अमित को कॉल लगा रहा हूँ।"),
        ("hi", "डॉक्टर शर्मा को कॉल करो", {"contact": "dr sharma"}, "डॉक्टर शर्मा को कॉल लगा रहा हूँ।"),
        ("hi", "ऑफिस में फोन मिलाओ", {"contact": "office"}, "ऑफिस को कॉल लगा रहा हूँ।"),
        ("en", "call mom on speaker", {"contact": "mom"}, "Calling Mom."),
        ("en", "dial 9123456780 now", {"number": "9123456780"}, "Dialing 9123456780."),
        ("en", "open dialer and call priya", {"contact": "priya"}, "Opening dialer for Priya."),
        ("en", "call emergency helpline 112", {"number": "112"}, "Dialing 112."),
    ]
    call_variants = [
        ("hi-en", "{name} ko abhi call lagao", "{name} को अभी कॉल लगा रहा हूँ।"),
        ("hi-en", "{name} ko phone karo jaldi", "{name} को फोन कर रहा हूँ।"),
        ("hi", "{name} को अभी फोन मिलाओ", "{name} को कॉल मिला रहा हूँ।"),
        ("en", "please call {name}", "Calling {name}."),
        ("en", "ring {name} right now", "Ringing {name}."),
    ]
    call_added = 0
    for lang, u, args, r in call_seeds:
        k = _norm(u)
        if k not in seen_users:
            seen_users.add(k)
            call_added += 1
            kept.append(_make_row(f"v9_call_{call_added:03d}", "calling_dynamic", lang, u, "call", args, r))
    for nm in ("rohit", "neha", "vikas", "ankit", "pooja", "didi", "suresh", "meera"):
        for lang, ut, rt in call_variants:
            if call_added >= 44:
                break
            u = ut.format(name=nm)
            k = _norm(u)
            if k not in seen_users:
                seen_users.add(k)
                call_added += 1
                kept.append(_make_row(f"v9_call_{call_added:03d}", "calling_dynamic", lang, u, "call", {"contact": nm}, rt.format(name=nm)))

    rng.shuffle(kept)
    V9_PATH.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in kept) + "\n", encoding="utf-8")

    lang_counts = dict(Counter(r.get("lang") for r in kept))
    bucket_counts = dict(Counter(r.get("bucket") for r in kept))
    stats = {
        "schema": "baatcheet.brain_sft_v9_stats.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "active_scope": "Hindi + Hinglish + Indian English ONLY (Maithili dropped)",
        "total_rows": len(kept),
        "dropped_maithili_rows": dropped_mai,
        "ocr_docgraph_added": ocr_added,
        "calling_dynamic_added": call_added,
        "risk_leaks": leaks,
        "langs": lang_counts,
        "buckets": bucket_counts,
    }
    STATS_OUT.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
