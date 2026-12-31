"""Generate & verify 20-line long-form natural voice showcases in all 4 languages.

Languages & winning voices (line-by-line stitched with 180ms natural breath pauses):
  1. Hindi     -> indic_hi_male   (100.0%/100.0% round-trip champion, 0.18-0.21s)
  2. Hinglish  -> indic_hi_female (92.3-93.3% native Devanagari/Hinglish)
  3. English   -> hf_alpha        (Kokoro-82M crisp English)
  4. Maithili  -> syspin_mai_male (SYSPIN 30hr native Maithili)

Saves to reports/tts_20line/:
  - 1_hi_20line.wav
  - 2_hinglish_20line.wav
  - 3_en_20line.wav
  - 4_mai_20line.wav
  - report_20line.json
"""

from __future__ import annotations

from datetime import datetime, timezone
import io
import json
from pathlib import Path
import re
import time
import urllib.parse
import urllib.request
import wave

import numpy as np

from baatcheet_stt.indic_onnx import get_indic_stt
from baatcheet_stt.scoring.metrics import wer

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "reports" / "tts_20line"
BASE = "http://127.0.0.1:8787"

STORIES: list[dict] = [
    {
        "id": "1_hi_20line",
        "lang": "hi",
        "voice": "indic_hi_male",
        "lines": [
            "नमस्ते दोस्त, आज की रात मैं तुमसे एक छोटी सी, प्यारी सी कहानी साझा कर रहा हूँ।",
            "एक शांत सुबह थी, और ठंडी हवा खिड़की से अंदर आ रही थी।",
            "रवि ने अपनी चाय का कप उठाया और मुस्कुरा कर दिन की शुरुआत की।",
            "उसने सोचा कि आज कोई जल्दबाज़ी नहीं होगी, हर काम सुकून से होगा।",
            "सबसे पहले उसने अपने फ़ोन में सुबह साढ़े सात बजे का अलार्म देखा।",
            "फिर उसने अपनी माँ को फ़ोन लगाया और उनका हाल-चाल पूछा।",
            "माँ की आवाज़ सुनते ही उसके चेहरे पर एक सच्ची मुस्कान आ गई।",
            "माँ ने कहा, बेटा समय पर खाना खाना और ज़्यादा चिंता मत करना।",
            "इसके बाद रवि ने अपने कमरे की मेज़ साफ़ की और किताब खोली।",
            "आज उसे एक नया प्रोजेक्ट पूरा करना था, जिसमें थोड़ी मेहनत लगनी थी।",
            "बीच में उसने एक लाख पच्चीस हज़ार रुपये का पुराना बिल भी जांच लिया।",
            "सुबह साढ़े दस बजे डॉक्टर शर्मा से मिलने का समय भी डायरी में लिखा था।",
            "उसने गहरी सांस ली और एक-एक करके अपने सारे छोटे काम पूरे किए।",
            "दोपहर तक उसका मन हल्का और आत्मविश्वास से भरा हुआ था।",
            "शाम को वह थोड़ी देर छत पर टहला और डूबते सूरज को देखने लगा।",
            "बच्चे नीचे गली में हंस-हंस कर खेल रहे थे और पूरा माहौल जीवंत था।",
            "रवि ने मन ही मन सोचा कि बड़ी खुशियां अक्सर छोटी बातों में छिपी होती हैं।",
            "रात का खाना सादा था, पर परिवार के साथ बैठने से उसका स्वाद दोगुना हो गया।",
            "सोने से पहले उसने अपने कल के तीन ज़रूरी काम एक पन्ने पर लिख लिए।",
            "और फिर चैन से आँखें बंद कीं, क्योंकि आज का दिन सच में पूरा जीया गया था।",
        ],
    },
    {
        "id": "2_hinglish_20line",
        "lang": "hi-en",
        "voice": "indic_hi_female",
        "lines": [
            "Hey dost, aaj ek real si daily life story sunate hain, bilkul relaxed mood mein.",
            "Subah 7:30 baje alarm baja, toh maine snooze ki jagah seedha uth kar paani piya.",
            "Thoda sa stretching kiya aur phone pe apne aaj ke 3 main tasks check kiye.",
            "Chai banate waqt kitchen mein halka music chal raha tha, mood ekdum fresh ho gaya.",
            "Phir mummy ko call karke bola ki aaj main shaam ko ghar time pe aaunga.",
            "Office ke liye nikalne se pehle ₹1,25,000 ka invoice aur receipt scan karke save kiya.",
            "Ab saari documents phone pe privately save hoti hain, kahin cloud pe upload nahi.",
            "Raste mein traffic thoda heavy tha, par earphone pe ek accha podcast sun liya.",
            "10:30 baje Dr. Sharma ke clinic pe checkup tha, report bilkul normal nikli.",
            "Doctor ne bas simple advice di: neend poori lo aur screen time thoda kam karo.",
            "Dopahar mein teammates ke saath ek quick lunch break liya aur khul kar hase.",
            "Phir wapas desk pe aa kar bina distraction ke 45 minute ka focus block lagaya.",
            "Chhote timers aur reminders se poora kaam time se pehle finish ho gaya.",
            "Shaam ko doston ne cricket ka plan banaya, toh main bhi ground pahunch gaya.",
            "Do over bowling ki aur ek solid six mara, saari din bhar ki thakaan gayab.",
            "Ghar laut kar garam khana khaya aur thodi der family ke saath baatcheet ki.",
            "Sone se pehle laptop close karke phone silent pe rakh diya.",
            "Aaj realise hua ki smart technology ka asli maza tab hai jab woh life easy banaye.",
            "Bina shor ke, bina privacy compromise ke, bilkul ek trusted dost ki tarah.",
            "Chalo ab tum bhi aaraam se so jao, kal ek naye fresh start ke saath milenge!",
        ],
    },
    {
        "id": "3_en_20line",
        "lang": "en",
        "voice": "hf_alpha",
        "lines": [
            "Good evening friend, let me share a calm twenty-line story before you rest.",
            "The city slowly grew quiet as amber streetlights flickered along the avenue.",
            "Ananya closed her notebook after finishing the final sketch of her design.",
            "For months she had dreamed of building something genuinely private and useful.",
            "She wanted software that respected people instead of trading away their data.",
            "Every morning she checked her simple list of three meaningful priorities.",
            "At seven thirty she walked outside and took ten slow, steady breaths.",
            "The cool air reminded her that real progress rarely happens in a rush.",
            "She brewed a warm cup of coffee and reviewed yesterday's honest notes.",
            "Whenever an idea failed, she measured it clearly and improved the next step.",
            "By ten thirty she met Doctor Sharma to double-check her health routine.",
            "Later that afternoon she scanned an old paper receipt right on her phone.",
            "It kept every word private on her device without sending a byte away.",
            "A gentle timer chimed after forty-five minutes of deep, focused effort.",
            "She smiled because the hardest problem had finally clicked into place.",
            "In the evening she called her parents just to hear their laughter.",
            "They spoke about simple meals, rainy afternoons, and plans for Sunday.",
            "Back home, she tidied her desk so tomorrow would greet her with calm.",
            "Before sleeping, she wrote down one thing she felt truly grateful for.",
            "Rest well tonight — steady, honest work always finds its way forward.",
        ],
    },
    {
        "id": "4_mai_20line",
        "lang": "mai",
        "voice": "syspin_mai_male",
        "lines": [
            "प्रणाम संगी, आइ राति अहाँ केँ मिथिला केर एकटा नीक आ शान्त गप सुनबैत छी।",
            "भोरे-भोर जब सूर्य देवता उगल छलाह, तँ आँगन मे ठंढा बयार बहि रहल छल।",
            "गामक सब लोक अपन-अपन काज मे प्रसन्न मन सँ लागि गेल छलाह।",
            "माँ रसोइ घर मे गरम भात, दालि आ नीक तरकारी बना रहल छलीह।",
            "हम अपन फोन मे सुबह साढ़े सात बजे केर अलार्म देखलहुँ आ उठि गेलहुँ।",
            "सब सँ पहिने हम अपन माता-पिता केँ प्रणाम कएलहुँ आ आशीर्वाद लेलहुँ।",
            "माँ कहलनि जे समय पर भोजन करू आ बेसी चिंता नहि करू।",
            "ओकर बाद हम आँगन मे बैसि कऽ किछु देर किताब पढ़लहुँ।",
            "आइ हमरा एकटा जरूरी काज पूरा करबाक छल, मुदा मन शान्त छल।",
            "हम एक-एक कऽ अपन सब छोट काज आराम सँ पूरा कएलहुँ।",
            "दुपहरिया मे गाँवक पुरान मित्र घर आयल आ बहुत देर गप भेल।",
            "मिथिलाक संस्कृति मे अतिथि केर सत्कार हमेशा सँ सब सँ ऊपर रहल अछि।",
            "हम सब मिलि कऽ चाय पीलहुँ आ बचपन केर मीठ स्मृति साझा कएलहुँ।",
            "साँझ होइत-होइत हम बगीचा मे टहललहुँ आ चिड़ै सभक गीत सुनलहुँ।",
            "छोट-छोट नेना सभ मैदान मे हँसैत-खेलैत दौड़ि रहल छलाह।",
            "राति मे पूरा परिवार एक संग बैसि कऽ सादा आ स्वादिष्ट भोजन कएलक।",
            "असली सुख बड़का वस्तु मे नहि, बल्कि अपन लोकक संग समय बितेबा मे अछि।",
            "सूति रहबा सँ पहिने हम काल्हिक जरूरी काज कॉपी मे लिखि लेलहुँ।",
            "हम चाहैत छी जे तकनीक सेहो अपन भाषा मे सरल, सुरक्षित आ भरोसेमंद होअय।",
            "आब अहाँ शान्ति सँ विश्राम करू, काल्हि फेर एकटा नव भोर केर संग भेटब।",
        ],
    },
]


def _read_wav_pcm(wav_bytes: bytes) -> tuple[int, np.ndarray]:
    with wave.open(io.BytesIO(wav_bytes), "rb") as w:
        sr = w.getframerate()
        n = w.getnframes()
        raw = w.readframes(n)
    return sr, np.frombuffer(raw, dtype=np.int16)


def _write_wav_pcm(path: Path, sr: int, pcm: np.ndarray) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.astype(np.int16).tobytes())


def _clean_words(s: str) -> str:
    return " ".join(re.sub(r"[।,?!.:;₹—\-]+", " ", s or "").split())


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stt_hi = get_indic_stt("hi")
    stt_mai = get_indic_stt("mai")
    report_items = []

    for story in STORIES:
        sid = story["id"]
        lang = story["lang"]
        voice = story["voice"]
        lines = story["lines"]
        t0 = time.perf_counter()
        chunks: list[np.ndarray] = []
        norm_lines: list[str] = []
        sr_ref = 24000
        dropped = 0
        for i, ln in enumerate(lines):
            req = urllib.request.Request(
                f"{BASE}/api/tts/speak",
                data=json.dumps({"text": ln, "voice": voice, "lang": lang}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=45) as r:
                wav = r.read()
                norm = urllib.parse.unquote(r.headers.get("X-Baatcheet-Normalized-Text", "")) or ln
            sr, pcm = _read_wav_pcm(wav)
            if pcm.size == 0:
                dropped += 1
                continue
            sr_ref = sr
            chunks.append(pcm)
            norm_lines.append(norm)
            if i < len(lines) - 1:
                # Natural 180ms breath pause between lines
                chunks.append(np.zeros(int(sr_ref * 0.18), dtype=np.int16))

        full_pcm = np.concatenate(chunks)
        out_wav = OUT_DIR / f"{sid}.wav"
        _write_wav_pcm(out_wav, sr_ref, full_pcm)
        arr_f = full_pcm.astype(np.float32) / 32768.0
        peak = float(np.max(np.abs(arr_f)))
        clip_pct = float(np.mean(np.abs(arr_f) >= 0.999) * 100.0)
        dur_s = round(full_pcm.size / float(sr_ref), 2)
        gen_s = round(time.perf_counter() - t0, 2)

        # Round-trip STT accuracy check on first 5 lines (fast + exact) and full WAV duration check
        stt_acc_pct = None
        stt_heard = ""
        if lang in {"hi", "hi-en", "mai"}:
            stt = stt_mai if lang == "mai" else stt_hi
            probe_pcm = np.concatenate(chunks[:9])  # first 5 lines + 4 pauses
            probe_path = OUT_DIR / f"_probe_{sid}.wav"
            _write_wav_pcm(probe_path, sr_ref, probe_pcm)
            res = stt.transcribe_file(str(probe_path))
            stt_heard = res.get("text", "") if isinstance(res, dict) else str(res)
            ref5 = _clean_words(" ".join(norm_lines[:5]))
            hyp5 = _clean_words(stt_heard)
            stt_acc_pct = round(max(0.0, (1.0 - wer(ref5, hyp5)) * 100.0), 1)
            probe_path.unlink(missing_ok=True)

        item = {
            "id": sid,
            "lang": lang,
            "voice": voice,
            "lines": len(lines),
            "dropped_lines": dropped,
            "duration_s": dur_s,
            "sample_rate": sr_ref,
            "size_kb": round(out_wav.stat().st_size / 1024, 1),
            "peak": round(peak, 3),
            "clip_pct": round(clip_pct, 4),
            "gen_s": gen_s,
            "first5_stt_word_acc_pct": stt_acc_pct,
            "wav_path": str(out_wav),
        }
        report_items.append(item)
        print(
            f"[{sid:18s}] voice={voice:18s} lines={len(lines)-dropped}/{len(lines)} "
            f"dur={dur_s:6.2f}s sr={sr_ref} clip={clip_pct:.3f}% gen={gen_s:5.1f}s "
            f"first5_WordAcc={stt_acc_pct}%",
            flush=True,
        )

    rep = {
        "schema": "baatcheet.tts_20line_showcase.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "items": report_items,
    }
    (OUT_DIR / "report_20line.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("WROTE:", OUT_DIR / "report_20line.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
