"""Automated Hinglish TTS T1 leak hunter (120+ real-world sentences).

Tests everyday conversational Hindi, Hinglish, and Indian English sentences through
`baatcheet_tts.normalize_for_tts`, measures the exact % free of untransliterated Roman
leaks, ranks missing tokens by frequency, and writes `reports/tts_leak_report.json`.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from baatcheet_tts import normalize_for_tts  # noqa: E402

CORPUS_SENTENCES: list[str] = [
    # Finance & UPI
    "₹1,25,000 ka UPI payment kal 10:30 baje Dr. Sharma ko bheja",
    "mera balance ₹500.50 bacha hai",
    "aaj ₹99 ka recharge karwana hai",
    "bhai ₹2,000 udhaar de de kal wapas kar dunga",
    "GST bill PDF mein bhej dena please",
    "bank se salary aa gayi hai check karo",
    "EMIs cut ho gayi subah 9 baje",
    "₹450 ka Swiggy order cancel karna hai",
    "Rs. 1,500 ka electricity bill pending hai",
    "meri SIP kal debit hogi ₹5,000 ki",
    # Time, Alarm, Calendar
    "yaar subah 6:15 baje alarm laga de",
    "bhai 2:45 pm pe meeting hai Zoom par",
    "kal raat 11:00 baje ghar pahuncha",
    "aadhe ghante baad mujhe yaad dilana",
    "15 min ka timer laga do chai ke liye",
    "parso 3/12/2026 ko Rahul ka birthday hai",
    "subah 7 baje uthana zaroori hai train hai",
    "har roz raat 10 baje medicine ka reminder lagao",
    "abhi kya time hua hai batao",
    "kal se gym start kar raha hoon pakka",
    # Phone Control
    "torch jala de andhera ho raha hai",
    "torch band kar do aankh mein lag rahi hai",
    "volume thoda kam kar do please",
    "awaaz full kar de gaana sunna hai",
    "brightness bahut zyada hai kam karo",
    "wifi off kar do aur silent mode laga do",
    "bluetooth connect nahi ho raha check karo",
    "mobile data on hai ya band hai",
    "battery 50% bachi hai jaldi charge pe lagao",
    "mera phone bahut slow chal raha hai",
    # Contacts, Calls, Messages
    "9876543210 pe Mummy ko call karo",
    "Papa ko bolna main 20 min mein aa raha hoon",
    "bhai WhatsApp pe photo bhej diya dekh lena",
    "Mr. Verma ne ₹2,500 ka bill bheja tha",
    "Rohit ko SMS likho ki traffic mein phansa hoon",
    "Didi se baat karni hai phone milao",
    "miss call kisne maari thi dikhao",
    "office group pe message bhejna mat bhulna",
    "OTP 458921 kisi ko mat batana",
    "naam galat suna kya dubara bolun",
    # Daily Human Conversation & Emotions
    "aaj mausam mast hai chal chai peete hain",
    "kya scene hai bhai aaj milte hain kya",
    "mujhe neend aa rahi hai good night",
    "thak gaya hoon yaar aaj bahut kaam tha",
    "bahut badhiya kaam kiya tune thanks",
    "tension mat le sab theek ho jayega",
    "bhookh lagi hai kuch achha mangwate hain",
    "aaj mood off hai bas gaana sunna hai",
    "subah se barish ho rahi hai bahar",
    "weekend pe kahin ghumne chalte hain",
    # Media, Apps & Search
    "youtube pe Arijit Singh ka naya gaana chalao",
    "agla gaana lagao yeh boring hai",
    "music pause kar de phone aa raha hai",
    "Maps pe office ka rasta dikhao",
    "nearest petrol pump kahan hai search karo",
    "aaj ka cricket score kya chal raha hai",
    "Google pe paneer tikka recipe dhoondho",
    "camera khol selfie leni hai",
    "calculator khol ke hisaab lagana hai",
    "Spotify chalu kar do chill playlist",
    # Work, Tech & Files
    "bhai PDF download karke desktop pe rakh de",
    "mera internet speed bahut slow hai",
    "laptop restart karna padega update aaya hai",
    "Wi-Fi password bhool gaya hoon",
    "screenshot le lo aur save kar do",
    "notification band kar do meeting chal rahi hai",
    "email check karo koi urgent mail aayi kya",
    "zoom link calendar mein save hai kya",
    "server band ho gaya dubara start karo",
    "code test karke report bhej do",
    # Travel & Directions
    "station jaane mein kitna time lagega",
    "Delhi se Mumbai ki flight kitne baje hai",
    "auto book karna hai metro tak",
    "train 25 min late chal rahi hai",
    "ghar ja raha hoon 20 min mein pahunch jaunga",
    "raaste mein jaam laga hua hai",
    "ticket confirm hui ya waiting mein hai",
    "hotel check-in 12 baje se hai",
    "airport ke liye 4 baje nikalna padega",
    "location share mat karna abhi",
    # Food, Shopping & Health
    "ghar mein doodh aur bread khatam ho gaya",
    "kal subah doctor appointment 11:30 baje hai",
    "pani peene ka reminder lagao har ghante",
    "garam chai pila de sardiyon ka mausam hai",
    "1.5 lakh ka phone liya aaj EMI pe",
    "amazon delivery aaj shaam tak aayegi",
    "dawai time pe lena mat bhulna",
    "pet dard ho raha hai aaram karna hai",
    "khana banana hai ya bahar se mangwayein",
    "bill split kar dete hain sab mein",
    # Wake Word, Safety & Edge Cases
    "Hey Mitter torch on karo",
    "Hey Mitter kal subah utha dena",
    "suno bhai ek help chahiye",
    "stop karo sab band karo",
    "wapas karo galti se bol diya",
    "UPI PIN kisi ko kabhi nahi dena chahiye",
    "order mat karna sirf price check karo",
    "torch mat jalao aankhon mein lagti hai",
    "yeh kya bol rahe ho samajh nahi aaya",
    "meri awaaz clear aa rahi hai kya",
    # Extra Mixed Casual Hinglish
    "kal college jaana hai assignment submit karna hai",
    "padhai karne ka mann nahi kar raha aaj",
    "dost ke saath movie dekhne ja rahe hain",
    "bhai tera phone silent pe tha kya",
    "shaam ko park mein walk pe chalenge",
    "nayi shirt liya hoon kaisi lag rahi hai",
    "ghar pahunch ke call kar dunga",
    "aaj office se jaldi nikalne wala hoon",
    "barish ki wajah se signal weak hai",
    "thodi der baad baat karte hain bye",
    "subah uth ke sabse pehle paani peena chahiye",
    "mera charger kahan rakh diya tune",
    "battery saver mode on kar do",
    "ek photo kheench de yaar",
    "bazaar se sabzi laani hai shaam ko",
    "khidki band kar de hawa tez hai",
    "pankha dheere kar do thand lag rahi hai",
    "ac 24 degree pe set kar do",
    "fridge ka darwaza khula reh gaya",
    "subah se light gayi hui hai",
]

# Short proper acronyms/tokens that legitimately stay latin only if missed; we want ALL Roman leaks caught.
_LATIN_RE = re.compile(r"[A-Za-z]+")


def run_audit() -> dict[str, object]:
    leak_counter: Counter[str] = Counter()
    clean_count = 0
    leaked_rows: list[dict[str, object]] = []
    for s in CORPUS_SENTENCES:
        out = normalize_for_tts(s).normalized_text
        latins = _LATIN_RE.findall(out)
        if not latins:
            clean_count += 1
        else:
            for tok in latins:
                leak_counter[tok.lower()] += 1
            leaked_rows.append({"input": s, "output": out, "leaks": latins})

    total = len(CORPUS_SENTENCES)
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_sentences": total,
        "clean_sentences": clean_count,
        "clean_pct": round((clean_count / total) * 100.0, 2) if total else 0.0,
        "unique_leaked_tokens": len(leak_counter),
        "top_leaks": leak_counter.most_common(120),
        "sample_leaked_rows": leaked_rows[:25],
    }
    out_path = REPO_ROOT / "reports" / "tts_leak_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> int:
    rep = run_audit()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(json.dumps({
        "total": rep["total_sentences"],
        "clean": rep["clean_sentences"],
        "clean_pct": rep["clean_pct"],
        "unique_leaked_tokens": rep["unique_leaked_tokens"],
        "top_25_leaks": rep["top_leaks"][:25],
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
