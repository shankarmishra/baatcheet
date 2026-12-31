"""CLI entry point and benchmark runner for Baatcheet-TTS T1 Text Brain."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys
from typing import Any, Callable, Sequence

from .t1_normalizer import T1NormalizationResult, T1TextBrain


@dataclass(frozen=True)
class BenchmarkCase:
    """Single automated T1 Text Brain verification case."""

    case_id: str
    category: str
    text: str
    check: Callable[[T1NormalizationResult], bool]
    description: str


def _contains_all(substrings: Sequence[str], *, in_phonemes: bool = False) -> Callable[[T1NormalizationResult], bool]:
    def _fn(res: T1NormalizationResult) -> bool:
        target = res.phonemes if in_phonemes else res.normalized_text
        return all(sub in target for sub in substrings)
    return _fn


def _not_contains_any(substrings: Sequence[str], *, in_phonemes: bool = False) -> Callable[[T1NormalizationResult], bool]:
    def _fn(res: T1NormalizationResult) -> bool:
        target = res.phonemes if in_phonemes else res.normalized_text
        return all(sub not in target for sub in substrings)
    return _fn


def build_benchmark_cases() -> list[BenchmarkCase]:
    """Construct Vol 3 §3 TTS-01..TTS-16 + 100+ tricky Hinglish verification cases."""
    long_320_words = " ".join(["नमस्ते आप कैसे हैं"] * 80)  # 320 words

    cases: list[BenchmarkCase] = [
        # --- Vol 3 §3 TTS-01 .. TTS-16 ---
        BenchmarkCase(
            "TTS-01", "vol3_hinglish", "आपका order dispatch हो गया है",
            _contains_all(["आपका", "ऑर्डर", "डिस्पैच", "हो", "गया", "है"]),
            "Mixed Hindi + English loanwords normalized smoothly",
        ),
        BenchmarkCase(
            "TTS-02", "vol3_currency", "₹1,25,000",
            _contains_all(["एक लाख पच्चीस हज़ार रुपये"]),
            "Indian lakh currency grouping",
        ),
        BenchmarkCase(
            "TTS-03", "vol3_currency", "₹1.5 करोड़",
            _contains_all(["डेढ़ करोड़ रुपये"]),
            "Idiomatic 1.5 crore",
        ),
        BenchmarkCase(
            "TTS-04", "vol3_time", "10:30, 11:15, 12:45",
            _contains_all(["साढ़े दस बजे", "सवा ग्यारह बजे", "पौने एक बजे"]),
            "Irregular Hindi time idioms",
        ),
        BenchmarkCase(
            "TTS-05", "vol3_phone", "98765 43210",
            lambda r: (
                "नौ आठ सात छह पांच" in r.normalized_text
                and "चार तीन दो एक शून्य" in r.normalized_text
                and any(pm.marker == "<pause>" for pm in r.pause_markers)
            ),
            "10-digit Indian mobile with pause grouping",
        ),
        BenchmarkCase(
            "TTS-06", "vol3_date", "03/04/2027",
            _contains_all(["तीन अप्रैल दो हज़ार सत्ताईस"]),
            "Indian DD/MM/YYYY date order",
        ),
        BenchmarkCase(
            "TTS-07", "vol3_abbrev_acronym", "Dr. Sharma, MRI, UPI, NASA",
            _contains_all(["डॉक्टर", "शर्मा", "एम आर आई", "यू पी आई", "नासा"]),
            "Abbreviations and acronyms",
        ),
        BenchmarkCase(
            "TTS-08", "vol3_schwa", "नमक, समझना, कमल, जनता",
            _contains_all(["n a m a k", "s a m a jh n aa", "k a m a l", "j a n t aa"], in_phonemes=True),
            "Hindi schwa deletion without extra trailing/medial vowels",
        ),
        BenchmarkCase(
            "TTS-09", "vol3_nasal", "हैं / है, में / मे",
            lambda r: (
                "h ai~" in r.phonemes
                and " h ai " in f" {r.phonemes} "
                and "m e~" in r.phonemes
                and " m e " in f" {r.phonemes} "
            ),
            "Audible nasalization contrast",
        ),
        BenchmarkCase(
            "TTS-10", "vol3_nukta", "ज़रा / जरा, फ़ोन / फोन",
            _contains_all(["z a r aa", "j a r aa", "f o n", "ph o n"], in_phonemes=True),
            "Nukta vs non-nukta pronunciation",
        ),
        BenchmarkCase(
            "TTS-11", "vol3_prosody", "क्या आप आ रहे हैं?",
            lambda r: r.normalized_text.endswith("?") and any(pm.marker == "<question>" for pm in r.pause_markers),
            "Question intonation marker",
        ),
        BenchmarkCase(
            "TTS-12", "vol3_roman", "kal milte hain",
            lambda r: (
                "कल मिलते हैं" in r.normalized_text
                and all(t.lang == "hi_roman" for t in r.token_tags)
                and "h ai~" in r.phonemes
            ),
            "Roman Hindi read as Hindi",
        ),
        BenchmarkCase(
            "TTS-13", "vol3_one_word", "ठीक",
            lambda r: r.normalized_text == "ठीक" and r.phonemes == "Th ii k",
            "Single-word clean rendering",
        ),
        BenchmarkCase(
            "TTS-14", "vol3_long_text", long_320_words,
            lambda r: len(r.token_tags) == 320 and len(r.normalized_text.split()) == 320,
            "300+ words without truncation or skip",
        ),
        BenchmarkCase(
            "TTS-15", "vol3_edge_safe", "https://baatcheet.in/help?date=03/04/2027 😊",
            lambda r: "दो हज़ार सत्ताईस" not in r.normalized_text and "बातचीत डॉट इन" in r.normalized_text and bool(r.phonemes),
            "URL and emoji handled safely without false date expansion",
        ),
        BenchmarkCase(
            "TTS-16", "vol3_apology", "माफ़ कीजिए, call fail हो गया",
            _contains_all(["माफ़ कीजिए, कॉल फ़ेल हो गया"]),
            "Calm apology Hinglish sentence",
        ),
    ]

    # --- 104 additional tricky Hinglish/Hindi/English normalization cases (total 120) ---
    extra_specs: list[tuple[str, str, str, Callable[[T1NormalizationResult], bool]]] = [
        # Numbers & Currency (20)
        ("NUM-01", "currency", "₹2.5 लाख", _contains_all(["ढाई लाख रुपये"])),
        ("NUM-02", "currency", "₹1", _contains_all(["एक रुपया"])),
        ("NUM-03", "currency", "₹500.50", _contains_all(["पांच सौ रुपये पचास पैसे"])),
        ("NUM-04", "currency", "Rs. 2,500", _contains_all(["दो हज़ार पांच सौ रुपये"])),
        ("NUM-05", "currency", "INR 1000/-", _contains_all(["एक हज़ार रुपये"])),
        ("NUM-06", "currency", "₹3.5 करोड़", _contains_all(["साढ़े तीन करोड़ रुपये"])),
        ("NUM-07", "currency", "₹1.25 लाख", _contains_all(["सवा लाख रुपये"])),
        ("NUM-08", "currency", "₹1.75 करोड़", _contains_all(["पौने दो करोड़ रुपये"])),
        ("NUM-09", "number", "1,25,000", _contains_all(["एक लाख पच्चीस हज़ार"])),
        ("NUM-10", "number", "10,00,00,000", _contains_all(["दस करोड़"])),
        ("NUM-11", "number", "1,00,00,00,000", _contains_all(["एक अरब"])),
        ("NUM-12", "number", "0", _contains_all(["शून्य"])),
        ("NUM-13", "number", "3.14", _contains_all(["तीन दशमलव एक चार"])),
        ("NUM-14", "number", "15%", _contains_all(["पंद्रह प्रतिशत"])),
        ("NUM-15", "number", "12.5%", _contains_all(["बारह दशमलव पांच प्रतिशत"])),
        ("NUM-16", "unit", "5 km", _contains_all(["पांच किलोमीटर"])),
        ("NUM-17", "unit", "250 ml", _contains_all(["दो सौ पचास मिलीलीटर"])),
        ("NUM-18", "unit", "64 GB", _contains_all(["चौंसठ जी बी"])),
        ("NUM-19", "unit", "-5°C", _contains_all(["माइनस पांच डिग्री सेल्सियस"])),
        ("NUM-20", "unit", "100 Mbps", _contains_all(["एक सौ एम बी पी एस"])),
        # Times (15)
        ("TIM-01", "time", "1:30", _contains_all(["डेढ़ बजे"])),
        ("TIM-02", "time", "2:30", _contains_all(["ढाई बजे"])),
        ("TIM-03", "time", "06:00 AM", _contains_all(["सुबह छह बजे"])),
        ("TIM-04", "time", "1:30 PM", _contains_all(["दोपहर डेढ़ बजे"])),
        ("TIM-05", "time", "2:30 PM", _contains_all(["दोपहर ढाई बजे"])),
        ("TIM-06", "time", "14:30", _contains_all(["दोपहर ढाई बजे"])),
        ("TIM-07", "time", "18:15", _contains_all(["शाम सवा छह बजे"])),
        ("TIM-08", "time", "21:45", _contains_all(["रात पौने दस बजे"])),
        ("TIM-09", "time", "12:00 PM", _contains_all(["दोपहर बारह बजे"])),
        ("TIM-10", "time", "12:00 AM", _contains_all(["रात बारह बजे"])),
        ("TIM-11", "time", "7:05", _contains_all(["सात बजकर पांच मिनट"])),
        ("TIM-12", "time", "09:40 AM", _contains_all(["सुबह नौ बजकर चालीस मिनट"])),
        ("TIM-13", "time", "12:30", _contains_all(["साढ़े बारह बजे"])),
        ("TIM-14", "time", "1:45", _contains_all(["पौने दो बजे"])),
        ("TIM-15", "time", "10:05:30", _contains_all(["दस बजकर पांच मिनट तीस सेकंड"])),
        # Dates (10)
        ("DAT-01", "date", "03-04-2027", _contains_all(["तीन अप्रैल दो हज़ार सत्ताईस"])),
        ("DAT-02", "date", "15/08/1947", _contains_all(["पंद्रह अगस्त एक हज़ार नौ सौ सैंतालीस"])),
        ("DAT-03", "date", "26/01/2025", _contains_all(["छब्बीस जनवरी दो हज़ार पच्चीस"])),
        ("DAT-04", "date", "01/02/2026", _contains_all(["एक फ़रवरी दो हज़ार छब्बीस"])),
        ("DAT-05", "date", "31/12/2026", _contains_all(["इकतीस दिसंबर दो हज़ार छब्बीस"])),
        ("DAT-06", "date", "2027-04-03", _contains_all(["तीन अप्रैल दो हज़ार सत्ताईस"])),
        ("DAT-07", "date", "05/09/2024", _contains_all(["पांच सितंबर दो हज़ार चौबीस"])),
        ("DAT-08", "date", "14/11/2025", _contains_all(["चौदह नवंबर दो हज़ार पच्चीस"])),
        ("DAT-09", "date", "02/10/2026", _contains_all(["दो अक्टूबर दो हज़ार छब्बीस"])),
        ("DAT-10", "date", "07/07/2027", _contains_all(["सात जुलाई दो हज़ार सत्ताईस"])),
        # Phones & OTPs (10)
        ("PHN-01", "phone", "+91 98765 43210", _contains_all(["प्लस नौ एक", "नौ आठ सात छह पांच", "चार तीन दो एक शून्य"])),
        ("PHN-02", "phone", "98765-43210", _contains_all(["नौ आठ सात छह पांच", "चार तीन दो एक शून्य"])),
        ("PHN-03", "phone", "9123456780", _contains_all(["नौ एक दो तीन चार", "पांच छह सात आठ शून्य"])),
        ("PHN-04", "phone", "011-23456789", _contains_all(["शून्य एक एक", "दो तीन चार पांच छह सात आठ नौ"])),
        ("PHN-05", "otp", "OTP 47229", _contains_all(["ओ टी पी", "चार सात", "दो दो नौ"])),
        ("PHN-06", "otp", "OTP 482910", _contains_all(["ओ टी पी", "चार आठ दो", "नौ एक शून्य"])),
        ("PHN-07", "otp", "PIN 1234", _contains_all(["पिन", "एक दो तीन चार"])),
        ("PHN-08", "otp", "ओटीपी 908172", _contains_all(["ओटीपी", "नौ शून्य आठ", "एक सात दो"])),
        ("PHN-09", "phone", "70001 20003", lambda r: any(pm.marker == "<pause>" for pm in r.pause_markers)),
        ("PHN-10", "phone", "मेरा number 98765 43210 है", _contains_all(["मेरा", "नंबर", "नौ आठ सात छह पांच"])),
        # Abbreviations & Acronyms (15)
        ("ABR-01", "abbrev", "Mr. Verma", _contains_all(["मिस्टर", "वर्मा"])),
        ("ABR-02", "abbrev", "Mrs. Gupta", _contains_all(["मिसेज़", "गुप्ता"])),
        ("ABR-03", "abbrev", "Prof. Patel", _contains_all(["प्रोफेसर", "पटेल"])),
        ("ABR-04", "abbrev", "No. 5", _contains_all(["नंबर", "पांच"])),
        ("ABR-05", "abbrev", "Sr. Singh", _contains_all(["सीनियर", "सिंह"])),
        ("ABR-06", "abbrev", "Jr. Kumar", _contains_all(["जूनियर", "कुमार"])),
        ("ACR-01", "acronym", "OTP SMS पर आया", _contains_all(["ओ टी पी", "एस एम एस"])),
        ("ACR-02", "acronym", "URL check करो", _contains_all(["यू आर एल", "चेक", "करो"])),
        ("ACR-03", "acronym", "AI और GPU", _contains_all(["ए आई", "और", "जी पी यू"])),
        ("ACR-04", "acronym", "PIN मत बताओ", _contains_all(["पिन", "मत", "बताओ"])),
        ("ACR-05", "acronym", "ISRO ने launch किया", _contains_all(["इसरो"])),
        ("ACR-06", "acronym", "UPI payment", _contains_all(["यू पी आई", "पेमेंट"])),
        ("ACR-07", "acronym", "KYC pending है", _contains_all(["के वाई सी", "पेंडिंग", "है"])),
        ("ACR-08", "acronym", "EMI और GST", _contains_all(["ई एम आई", "और", "जी एस टी"])),
        ("ACR-09", "acronym", "ATM से cash", _contains_all(["ए टी एम"])),
        # Brands & Tech Hinglish (14)
        ("BRD-01", "brand", "WhatsApp पर message भेजो", _contains_all(["व्हाट्सएप", "मैसेज"])),
        ("BRD-02", "brand", "Bluetooth और Wi-Fi ऑन करो", _contains_all(["ब्लूटूथ", "वाई फाई"])),
        ("BRD-03", "brand", "Google Maps खोलो", _contains_all(["गूगल", "मैप्स", "खोलो"])),
        ("BRD-04", "brand", "YouTube video चलाओ", _contains_all(["यूट्यूब", "वीडियो", "चलाओ"])),
        ("BRD-05", "brand", "PhonePe या Paytm से", _contains_all(["फ़ोन पे", "पेटीएम"])),
        ("BRD-06", "brand", "Swiggy और Zomato", _contains_all(["स्विगी", "ज़ोमैटो"])),
        ("BRD-07", "brand", "Amazon और Flipkart", _contains_all(["अमेज़न", "फ्लिपकार्ट"])),
        ("BRD-08", "brand", "Android mobile update", _contains_all(["एंड्रॉइड", "मोबाइल", "अपडेट"])),
        ("BRD-09", "brand", "Gmail password reset", _contains_all(["जीमेल", "पासवर्ड"])),
        ("BRD-10", "brand", "Jio network slow है", _contains_all(["जियो", "नेटवर्क", "स्लो", "है"])),
        ("BRD-11", "brand", "Uber cab book करो", _contains_all(["उबर", "कैब"])),
        ("BRD-12", "brand", "Chrome browser खोलो", _contains_all(["क्रोम"])),
        ("BRD-13", "brand", "Netflix पर movie", _contains_all(["नेटफ्लिक्स"])),
        ("BRD-14", "brand", "Baatcheet app ready है", _contains_all(["बातचीत", "ऐप", "रेडी", "है"])),
        # Roman Hindi & Code-Switch (12)
        ("ROM-01", "roman", "aap kaise hain?", lambda r: "आप कैसे हैं?" in r.normalized_text and "<question>" in r.phonemes),
        ("ROM-02", "roman", "mujhe paani chahiye", _contains_all(["मुझे पानी चाहिए"])),
        ("ROM-03", "roman", "abhi ghar jao", _contains_all(["अभी घर जाओ"])),
        ("ROM-04", "roman", "subah 6:00 AM alarm lagao", _contains_all(["सुबह", "छह बजे", "अलार्म", "लगाओ"])),
        ("ROM-05", "roman", "main theek hoon", _contains_all(["ठीक हूं"])),
        ("ROM-06", "roman", "ruko zara", _contains_all(["रुको ज़रा"])),
        ("ROM-07", "roman", "dhanyawad bhai", _contains_all(["धन्यवाद भाई"])),
        ("ROM-08", "roman", "kuch nahi hua", _contains_all(["कुछ नहीं हुआ"])),
        ("ROM-09", "roman", "ghar me sab theek hai", _contains_all(["घर में सब ठीक है"])),
        ("ROM-10", "roman", "call me", lambda r: "में" not in r.normalized_text and "कॉल" in r.normalized_text),
        ("ROM-11", "roman", "kal shaam 5 baje milenge", _contains_all(["कल शाम पांच बजे मिलेंगे"])),
        ("ROM-12", "roman", "maaf kijiye", _contains_all(["माफ़ कीजिए"])),
        # Schwa, Nukta, Nasal, Prosody, Safety (8)
        ("PHN-11", "schwa", "बचपन", _contains_all(["b a ch p a n"], in_phonemes=True)),
        ("PHN-12", "schwa", "दरवाज़ा", _contains_all(["d a r v aa z aa"], in_phonemes=True)),
        ("PHN-13", "schwa", "सफलता", _contains_all(["s a ph a l t aa"], in_phonemes=True)),
        ("PHN-14", "schwa", "चमत्कार", _contains_all(["ch a m a t k aa r"], in_phonemes=True)),
        ("SAF-01", "safety", "", lambda r: r.normalized_text == "" and r.phonemes == ""),
        ("SAF-02", "safety", "😊🎉🙏", lambda r: r.normalized_text == "" and r.phonemes == ""),
        ("SAF-03", "safety", "email rahul99@gmail.com पर भेजो", _contains_all(["ईमेल", "राहुल", "नौ नौ", "एट", "जीमेल डॉट कॉम"])),
        ("SAF-04", "prosody", "हाँ, मैं आ रहा हूँ।", lambda r: "<pause>" in r.phonemes and "<pause_long>" in r.phonemes),
    ]

    for cid, cat, txt, fn in extra_specs:
        cases.append(BenchmarkCase(cid, cat, txt, fn, f"{cat} case {cid}"))
    return cases


def run_benchmark(brain: T1TextBrain | None = None) -> dict[str, Any]:
    """Run all built-in T1 benchmark cases and return structured pass/fail report."""
    engine = brain or T1TextBrain()
    cases = build_benchmark_cases()
    results: list[dict[str, Any]] = []
    passed = 0

    for case in cases:
        res = engine.normalize(case.text)
        ok = bool(case.check(res))
        if ok:
            passed += 1
        results.append(
            {
                "case_id": case.case_id,
                "category": case.category,
                "passed": ok,
                "description": case.description,
                "normalized_text": res.normalized_text[:120],
                "phonemes": res.phonemes[:120],
            }
        )

    total = len(cases)
    pass_rate = (passed / total) * 100.0 if total else 0.0
    failures = [r for r in results if not r["passed"]]
    return {
        "total": total,
        "passed": passed,
        "failed": total - passed,
        "pass_rate_pct": round(pass_rate, 2),
        "threshold_pct": 98.0,
        "benchmark_passed": pass_rate >= 98.0,
        "failures": failures,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m baatcheet_tts.cli",
        description="Baatcheet-TTS T1 Text Brain normalizer and benchmark CLI.",
    )
    parser.add_argument("--text", default=None, help="Normalize a single input string.")
    parser.add_argument("--input-jsonl", default=None, help="Path to input JSONL file.")
    parser.add_argument("--output-jsonl", default=None, help="Optional output JSONL path.")
    parser.add_argument("--text-key", default="text", help="JSON field containing input text (default: text).")
    parser.add_argument(
        "--overlay",
        action="append",
        default=[],
        help="Optional user exception dictionary JSON/TSV overlay (repeatable).",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run built-in Vol 3 §3 TTS-01..TTS-16 + 100+ tricky Hinglish benchmark.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    args = parse_args(argv)
    brain = T1TextBrain(overlay_paths=args.overlay)

    if args.benchmark:
        report = run_benchmark(brain)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["benchmark_passed"] else 1

    if args.text is not None:
        res = brain.normalize(args.text)
        print(json.dumps(asdict(res), ensure_ascii=False, indent=2))
        return 0

    if args.input_jsonl is not None:
        in_path = Path(args.input_jsonl)
        if not in_path.is_file():
            print(json.dumps({"error": f"Input JSONL not found: {in_path}"}), file=sys.stderr)
            return 2

        out_records: list[dict[str, Any]] = []
        for raw_line in in_path.read_text(encoding="utf-8").splitlines():
            stripped = raw_line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            src_text = str(row.get(args.text_key) or "")
            res = brain.normalize(src_text)
            out_row = {
                **row,
                "t1_normalized_text": res.normalized_text,
                "t1_phonemes": res.phonemes,
                "t1_used_exceptions": list(res.used_exceptions),
            }
            out_records.append(out_row)

        if args.output_jsonl:
            out_path = Path(args.output_jsonl)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in out_records) + ("\n" if out_records else ""),
                encoding="utf-8",
            )
            print(json.dumps({"processed": len(out_records), "output_jsonl": str(out_path)}, ensure_ascii=False))
        else:
            for r in out_records:
                print(json.dumps(r, ensure_ascii=False))
        return 0

    # Default help when no mode flag passed
    print(json.dumps({"status": "ready", "hint": "Pass --text, --input-jsonl, or --benchmark"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
