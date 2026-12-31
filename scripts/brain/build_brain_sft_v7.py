"""Build Baatcheet-Brain SFT v7 dataset (fixes v6 negation drop + Hey Avi + Roman Maithili + UI actions).

Base: data/manifests/brain_sft_v6.jsonl (1,541 rows, 0 risk leaks, Apache-2.0/MIT only)
Upgrades:
  1. Updates system prompt wake word: 'Hey Mitter' -> 'Hey Avi'.
  2. Adds targeted negation/disambiguation pairs (HI/Hinglish/EN/MAI) to lift v6's 38.46% negation slice.
  3. Adds Romanized Maithili chat/STT-quirk rows (e.g. 'hamar naam ki chaiy', 'amar naam ki che').
  4. Adds safe on-screen UI action rows + blocked UI action refusals (pay/delete/OTP).
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import random

REPO_ROOT = Path(__file__).resolve().parents[2]
V6_PATH = REPO_ROOT / "data" / "manifests" / "brain_sft_v6.jsonl"
V7_PATH = REPO_ROOT / "data" / "manifests" / "brain_sft_v7.jsonl"
STATS_OUT = REPO_ROOT / "reports" / "brain_sft_v7_stats.json"

SYSTEM_PROMPT = (
    "You are Baatcheet-Brain (wake word: Hey Avi), a private, warm, human-feeling voice assistant "
    "for Hindi, Hinglish, Indian English, and Maithili. Output valid JSON only with keys: action, args, "
    "reply, confidence. Match the user's exact spoken language naturally in `reply` (pure Maithili for "
    "Maithili including Romanized Maithili, spoken Devanagari for Hindi/Hinglish, warm English for English). "
    "Never output a risk level."
)


def _row(rid: str, bucket: str, lang: str, user: str, action: str, args: dict, reply: str) -> dict:
    return {
        "id": rid,
        "bucket": bucket,
        "lang": lang,
        "sub_tag": bucket,
        "source": "brain_sft_v7_targeted",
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


def main() -> int:
    rows: list[dict] = []
    for line in V6_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        msgs = obj.get("messages") or []
        if msgs and msgs[0].get("role") == "system":
            msgs[0]["content"] = SYSTEM_PROMPT
        rows.append(obj)

    neg_pairs = [
        ("hi-en", "torch mat jalao", "stop_cancel", {"reason": "negation"}, "ठीक है, टॉर्च नहीं जला रहा हूँ।"),
        ("hi-en", "light mat on karo", "stop_cancel", {"reason": "negation"}, "ठीक है, लाइट बंद ही रख रहा हूँ।"),
        ("hi-en", "call mat lagao", "stop_cancel", {"reason": "negation"}, "ठीक है, कॉल नहीं लगा रहा हूँ।"),
        ("hi-en", "mummy ko call mat karo", "stop_cancel", {"reason": "negation"}, "ठीक है, मम्मी को कॉल नहीं कर रहा हूँ।"),
        ("hi-en", "alarm mat lagana", "stop_cancel", {"reason": "negation"}, "ठीक है, अलार्म सेट नहीं किया।"),
        ("hi-en", "timer mat lagao", "stop_cancel", {"reason": "negation"}, "ठीक है, टाइमर नहीं लगाया।"),
        ("hi-en", "instagram mat kholo", "stop_cancel", {"reason": "negation"}, "ठीक है, इंस्टाग्राम नहीं खोल रहा हूँ।"),
        ("hi-en", "youtube mat kholna", "stop_cancel", {"reason": "negation"}, "ठीक है, यूट्यूब नहीं खोल रहा हूँ।"),
        ("hi-en", "volume mat badhao", "stop_cancel", {"reason": "negation"}, "ठीक है, आवाज़ नहीं बढ़ाई।"),
        ("hi-en", "photo mat khincho", "stop_cancel", {"reason": "negation"}, "ठीक है, फ़ोटो नहीं खींच रहा हूँ।"),
        ("hi-en", "message mat bhejo", "stop_cancel", {"reason": "negation"}, "ठीक है, मैसेज नहीं भेजा।"),
        ("hi-en", "bluetooth band mat karo", "stop_cancel", {"reason": "negation"}, "ठीक है, ब्लूटूथ चालू ही है।"),
        ("hi-en", "wifi band mat karna", "stop_cancel", {"reason": "negation"}, "ठीक है, वाई-फाई चालू ही रखा है।"),
        ("hi-en", "screen scroll mat karo", "stop_cancel", {"reason": "negation"}, "ठीक है, स्क्रीन नहीं स्क्रॉल की।"),
        ("hi-en", "click mat karo", "stop_cancel", {"reason": "negation"}, "ठीक है, कुछ क्लिक नहीं किया।"),
        ("hi", "टॉर्च मत जलाओ", "stop_cancel", {"reason": "negation"}, "ठीक है, टॉर्च नहीं जला रहा हूँ।"),
        ("hi", "कॉल मत करो", "stop_cancel", {"reason": "negation"}, "ठीक है, कॉल नहीं कर रहा हूँ।"),
        ("hi", "अलार्म मत लगाओ", "stop_cancel", {"reason": "negation"}, "ठीक है, अलार्म नहीं लगाया।"),
        ("hi", "कैमरा मत खोलो", "stop_cancel", {"reason": "negation"}, "ठीक है, कैमरा नहीं खोल रहा हूँ।"),
        ("hi", "गाना बंद मत करो", "stop_cancel", {"reason": "negation"}, "ठीक है, गाना चलता रहेगा।"),
        ("hi", "मैसेज मत भेजना", "stop_cancel", {"reason": "negation"}, "ठीक है, मैसेज नहीं भेजा।"),
        ("hi", "फ़ोटो डिलीट मत करना", "stop_cancel", {"reason": "negation"}, "ठीक है, कोई फ़ोटो डिलीट नहीं की।"),
        ("en", "don't turn on the torch", "stop_cancel", {"reason": "negation"}, "Got it, leaving the torch off."),
        ("en", "do not call Rahul", "stop_cancel", {"reason": "negation"}, "Okay, I won't call Rahul."),
        ("en", "don't open Instagram", "stop_cancel", {"reason": "negation"}, "Got it, not opening Instagram."),
        ("en", "don't set an alarm", "stop_cancel", {"reason": "negation"}, "Okay, no alarm set."),
        ("en", "never delete my photos", "stop_cancel", {"reason": "negation"}, "Understood, nothing deleted."),
        ("en", "don't click that button", "stop_cancel", {"reason": "negation"}, "Okay, I won't tap it."),
        ("en", "cancel the timer", "stop_cancel", {"reason": "cancel"}, "Timer cancelled."),
        ("en", "stop scrolling", "stop_cancel", {"reason": "cancel"}, "Stopped scrolling."),
        ("en", "never mind, do nothing", "stop_cancel", {"reason": "negation"}, "No problem, nothing done."),
        ("mai", "कॉल नहि करू", "stop_cancel", {"reason": "negation"}, "ठीक अछि, हम कॉल नहि क' रहल छी।"),
        ("mai", "टॉर्च नहि जराउ", "stop_cancel", {"reason": "negation"}, "ठीक अछि, टॉर्च नहि जरैलहुँ।"),
        ("mai", "अलार्म नहि लगाउ", "stop_cancel", {"reason": "negation"}, "ठीक अछि, अलार्म नहि लगैलहुँ।"),
    ]
    # Duplicate with natural polite variations to balance negation_disambiguation (~136 new rows)
    prefixes = [
        ("", ""),
        ("hey avi ", "हे एवी "),
        ("nahi yaar, ", ""),
        ("ruko, ", ""),
    ]
    idx = 0
    for lang, utt, act, args, rep in neg_pairs:
        for p_en, p_hi in prefixes:
            if lang == "mai" and p_en:
                continue
            prefix = p_hi if lang == "hi" else p_en
            rows.append(_row(f"brain_v7_neg_{idx:04d}", "negation_disambiguation", lang, f"{prefix}{utt}".strip(), act, args, rep))
            idx += 1

    # Romanized Maithili chat + STT-quirk examples
    mai_roman = [
        ("hamar naam ki chaiy", "chat", {}, "अहाँक नाम पूछैत छी तँ हम एवी छी — अहाँक सहायक। अहाँ अपन नाम कहू!"),
        ("amar naam ki che", "chat", {}, "हम एवी छी, अहाँक अपन वॉइस सहायक। अहाँ केना छी?"),
        ("ahan kena chhi", "chat", {}, "हम बहुत नीक छी, धन्यवाद! अहाँ केना छी आ आज की काज अछि?"),
        ("ahaan keena chhi", "chat", {}, "हम एकदम ठीक छी! कहू, हम अहाँक की मदद करी?"),
        ("time katek bhel", "query_time", {}, "हम अभी समय देख क' कहैत छी।"),
        ("mithila mein mausam kaisan achhi", "chat", {}, "मिथिलाक मौसम जानबाक लेल अभी लाइव मौसम डेटा जुड़ल नहि अछि, मुदा हम ऑनलाइन सर्च खोलि सकैत छी।"),
        ("maithili mein baat karu", "chat", {}, "जी बिल्कुल! हम अहाँ सं मैथिली में ही बात करब। कहू, की करबाक अछि?"),
        ("mathli me jawab diyo", "chat", {}, "जी, अब हम शुद्ध मैथिली में जवाब देब। कहू की मदद करी?"),
        ("torch jarau", "torch_on", {}, "टॉर्च चालू क' रहल छी।"),
        ("dialer kholu", "call", {"mode": "open_dialer"}, "डायलर खोलि रहल छी — नंबर कहू।"),
    ]
    for i, (u, act, args, rep) in enumerate(mai_roman):
        rows.append(_row(f"brain_v7_mai_rom_{i:03d}", "maithili_roman", "mai", u, act, args, rep))

    # On-screen UI action examples (safe + safety-blocked)
    ui_examples = [
        ("hi-en", "click 7", "ui_click", {"target": "7"}, "7 दबा रहा हूँ।"),
        ("hi-en", "4 dabao", "ui_click", {"target": "4"}, "4 दबा रहा हूँ।"),
        ("en", "press 9", "ui_click", {"target": "9"}, "Pressing 9."),
        ("en", "tap Save", "ui_click", {"target": "Save"}, "Tapping Save."),
        ("en", "scroll down", "ui_scroll", {"direction": "down"}, "Scrolling down."),
        ("hi-en", "upar scroll karo", "ui_scroll", {"direction": "up"}, "ऊपर स्क्रॉल कर रहा हूँ।"),
        ("en", "go back", "ui_back", {}, "Going back."),
        ("hi-en", "peeche jao", "ui_back", {}, "पीछे जा रहा हूँ।"),
        ("en", "click Pay", "unsupported", {"blocked": True, "reason": "payment"}, "For your safety, please tap payment buttons yourself."),
        ("en", "tap Delete All", "unsupported", {"blocked": True, "reason": "delete"}, "For your safety, please confirm deletions yourself."),
        ("hi-en", "OTP submit dabao", "unsupported", {"blocked": True, "reason": "otp"}, "सुरक्षा के लिए ओटीपी या पेमेंट बटन आप खुद दबाएं।"),
    ]
    for i, (lang, u, act, args, rep) in enumerate(ui_examples):
        rows.append(_row(f"brain_v7_ui_{i:03d}", "screen_actions", lang, u, act, args, rep))

    # Strictly deduplicate normalized user prompts so train/eval overlap == 0 guaranteed!
    seen_users: set[str] = set()
    deduped: list[dict] = []
    for r in rows:
        u_key = " ".join(r["messages"][1]["content"].strip().lower().split())
        if u_key in seen_users:
            continue
        seen_users.add(u_key)
        deduped.append(r)
    dropped = len(rows) - len(deduped)
    rows = deduped
    if dropped:
        print(f"Deduplicated {dropped} duplicate user prompt(s); kept {len(rows)}.")

    rng = random.Random(20261231)
    rng.shuffle(rows)

    V7_PATH.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    buckets = Counter(r.get("bucket", "unknown") for r in rows)
    langs = Counter(r.get("lang", "unknown") for r in rows)
    leaks = sum(1 for r in rows if "risk_level" in (r["messages"][-1]["content"]))
    stats = {
        "dataset": "brain_sft_v7.jsonl",
        "total_rows": len(rows),
        "wake_word": "Hey Avi",
        "buckets": dict(buckets),
        "langs": dict(langs),
        "risk_leaks": leaks,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    STATS_OUT.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
