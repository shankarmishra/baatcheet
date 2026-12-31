from __future__ import annotations

import re

from baatcheet_tts import normalize_for_tts

_SAMPLES = [
    "₹1,25,000 ka UPI payment kal 10:30 baje Dr. Sharma ko bheja",
    "yaar subah 6:15 baje alarm laga de",
    "bhai 2:45 pm pe meeting hai Zoom par",
    "mera balance ₹500.50 bacha hai",
    "1.5 lakh ka phone liya aaj",
    "kal raat 11:00 baje ghar pahuncha",
    "9876543210 pe Mummy ko call karo",
    "OTP 458921 kisi ko mat batana",
    "50% battery bachi hai jaldi charge pe lagao",
    "3/12/2026 ko Rahul ka birthday hai",
    "aaj mausam mast hai chal chai peete hain",
    "kya scene hai bhai aaj milte hain kya",
    "torch jala de andhera ho raha hai",
    "volume thoda kam kar do please",
    "mujhe neend aa rahi hai good night",
    "bhai PDF download karke desktop pe rakh de",
    "Mr. Verma ne ₹2,500 ka bill bheja tha",
    "wifi off kar do aur silent mode laga do",
    "youtube pe Arijit Singh ka naya gaana chalao",
    "ghar ja raha hoon 20 min mein pahunch jaunga",
    "abhi kya time hua hai batao",
    "kal se gym start kar raha hoon pakka",
    "mera phone bahut slow chal raha hai",
    "bhai WhatsApp pe photo bhej diya dekh lena",
    "aaj ₹99 ka recharge karwana hai",
]


def test_hinglish_25_matrix_zero_latin_leaks() -> None:
    leaks: list[tuple[str, list[str]]] = []
    for s in _SAMPLES:
        out = normalize_for_tts(s).normalized_text
        latin = re.findall(r"[A-Za-z]+", out)
        if latin:
            leaks.append((s, latin))
    assert leaks == [], f"Unexpected Roman leaks in TTS T1 output: {leaks}"
