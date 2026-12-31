"""Brand-new 100-sentence UNSEEN hard Hinglish TTS T1 stress test.

Completely disjoint from the earlier 120-sentence matrix to catch genuine OOV Roman
Hinglish words, slang, idioms, festivals, cricket, college, IRCTC, reels, and tech terms.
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

UNSEEN_100: list[str] = [
    # Cricket & Sports
    "Kohli ne aaj century maar di bawal match tha",
    "last over mein 12 run chahiye jeetne ke liye",
    "RCB is baar trophy jeetegi ya nahi",
    "toss kisne jeeta batting kaun kar raha hai",
    "wicket gir gaya umpire ne out de diya",
    "India vs Australia ka semifinal shaam 7:30 baje hai",
    "bowling line up kaafi strong lag raha hai aaj",
    "match draw ho gaya barish ki wajah se",
    "football ground mein 6 baje khelne chalenge",
    "badminton racket ghar pe bhool gaya",
    # Reels, Social & Pop Culture
    "yeh reel kaafi viral ho rahi hai dekhna",
    "Instagram pe story daal di tag kar dena",
    "meme bhej de group mein sab hasenge",
    "subscribe karke bell icon daba dena",
    "comment section mein kaafi debate chal rahi hai",
    "trending song laga de car mein vibe banate hain",
    "podcast sunte sunte neend aa gayi raat ko",
    "edit karke video quality 4K mein export karo",
    "filter laga ke photo mast lag rahi hai",
    "livestream 9 baje shuru hogi alert rakhna",
    # College, Study & Career
    "kal viva hai aur abhi tak kuch nahi padha",
    "notes PDF mein scan karke bhej do bhai",
    "resume update karna hai internship ke liye",
    "interview ka mail aaya subah 10 baje online hai",
    "attendance short ho gayi hai proxy lagwana padega",
    "exam postponed ho gaya agle hafte tak",
    "library mein shaanti hoti hai wahan padhenge",
    "presentation slides ready ho gayi hain kya",
    "marks sheet download karni hai portal se",
    "coding practice karni hai daily 2 ghante",
    # Family & Home Life
    "Mummy bol rahi hain shaam tak ghar aa jaana",
    "Papa ka phone aaya tha urgently call back karo",
    "chachu ki shaadi next month Jaipur mein hai",
    "bua ke ghar jaana hai Sunday dopahar ko",
    "bhai room saaf kar de mehmaan aane wale hain",
    "gas band kar diya kya check kar lena",
    "laundry ke kapde sukhane daal diye",
    "bijli ka meter reading ₹3,420 aaya is mahine",
    "tanki bhar gayi motor band kar do",
    "chhat pe patang udane ka plan hai aaj",
    # Cooking & Indian Food
    "dal tadka aur jeera rice banana hai aaj",
    "masala chai mein adrak aur elaichi daal dena",
    "biryani mein mirchi thodi zyada ho gayi",
    "samosa aur jalebi le aana market se",
    "dosa aur sambhar khane ka mann ho raha hai",
    "namak kam hai thoda upar se daal lo",
    "roti garam rakhna main 10 min mein khaunga",
    "maggi 2 min mein nahi banti sabko pata hai",
    "cold coffee bina cheeni ke bana do",
    "paneer butter masala pack karwa lena",
    # IRCTC, Trains & Traffic
    "IRCTC pe tatkal ticket 10 baje khulti hai",
    "PNR status check karo confirm hui ya RAC",
    "platform number 4 pe rajdhani khadi hai",
    "uber aur ola dono pe surge lag raha hai",
    "toll plaza pe kaafi lambi line lagi hai",
    "highway pe fog hai gaadi dheere chalana",
    "helmet pehen ke nikalna challan kat jayega",
    "petrol bharwana hai tank reserve pe hai",
    "metro card recharge ₹500 ka kar do",
    "bypass road se chalte hain shortcut hai",
    # Festivals & Seasons
    "Diwali pe ghar mein lights lagani hain",
    "Holi ke din rang khelne subah milte hain",
    "Navratri mein garba night ka pass mil gaya",
    "Eid pe sewaiyan khane zaroor aana",
    "thandi hawa chal rahi hai jacket pehen lo",
    "garmi bahut tez hai AC 22 pe kar do",
    "dhoop mein baithne se aaram mil raha hai",
    "kohra chhaya hua hai subah se",
    "tyohaar ke time train seat nahi milti",
    "birthday cake midnight 12 baje kaatenge",
    # Tech, Gaming & Gadgets
    "BGMI squad ready hai lobby mein aao",
    "FPS drop ho raha hai phone heat ho gaya",
    "storage full dikha raha hai cache clear karo",
    "earbuds charge nahi hue case khali hai",
    "hotspot on kar de mera net khatam hai",
    "dark mode enable kar do raat ko better hai",
    "Bluetooth speaker pair nahi ho raha hai",
    "app crash ho raha hai reinstall karna padega",
    "SIM card detect nahi ho raha slot check karo",
    "backup cloud pe upload ho gaya hai kya",
    # Emotions, Slang & Everyday Idioms
    "jugaad laga ke kaam sorted kar diya bhai",
    "scene set hai shaam ko chill karte hain",
    "ekdum kadak chai banayi hai maza aa gaya",
    "mind fresh karne ke liye walk pe ja raha hoon",
    "confuse mat ho seedha baat bol de",
    "bharosa rakh sab kuch acha hoga",
    "himmat mat haar aage badhte reh",
    "guilt trip mat de maine jaan bujh ke nahi kiya",
    "overthinking band kar aur so ja ab",
    "good vibes only aaj ka din apna hai",
    # Tough Mixed Numbers, Currencies & Addresses
    "flat number 402, tower B, Noida sector 62",
    "₹12.5 crore ka budget pass hua hai",
    "99.5% battery health hai naye phone ki",
    "meeting 14/02/2027 ko Bangalore office mein hai",
    "EMI ₹7,850 har mahine ki 5 tareekh ko kat-ti hai",
    "OTP 903412 screen pe dekh lo secure rakho",
    "pin code 110001 New Delhi ka hai",
    "train 04:20 AM pe chhootegi alarm laga lo",
    "weight 68.4 kg aa raha hai gym ke baad",
    "distance 12.8 km hai lagbhag 32 min lagenge",
]

_LATIN_RE = re.compile(r"[A-Za-z]+")


def run_stress() -> dict[str, object]:
    leaks: Counter[str] = Counter()
    clean = 0
    rows: list[dict[str, object]] = []
    for s in UNSEEN_100:
        out = normalize_for_tts(s).normalized_text
        found = _LATIN_RE.findall(out)
        if not found:
            clean += 1
        else:
            for t in found:
                leaks[t.lower()] += 1
            rows.append({"input": s, "output": out, "leaks": found})
    rep = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total": len(UNSEEN_100),
        "clean": clean,
        "clean_pct": round(clean / len(UNSEEN_100) * 100.0, 2),
        "unique_leaks": len(leaks),
        "all_leaks": leaks.most_common(300),
        "sample_rows": rows[:20],
    }
    out_p = REPO_ROOT / "reports" / "tts_unseen_100_report.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    return rep


def main() -> int:
    rep = run_stress()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(json.dumps({
        "total": rep["total"],
        "clean": rep["clean"],
        "clean_pct": rep["clean_pct"],
        "unique_leaks": rep["unique_leaks"],
        "top_40": rep["all_leaks"][:40],
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
