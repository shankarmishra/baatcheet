"""Comprehensive unit tests for Baatcheet-TTS T1 Text Brain (R3 + R6)."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import time

import pytest

from baatcheet_stt.data.license_policy import assert_private_only
from baatcheet_stt.training.reporting import assert_private_only as rep_assert_private_only
from baatcheet_tts import (
    DEFAULT_SEED_PATH,
    ExceptionDictionary,
    ExceptionEntry,
    T1NormalizationResult,
    T1TextBrain,
    normalize_for_tts,
)
from baatcheet_tts.cli import main as tts_cli_main, run_benchmark
from baatcheet_tts.g2p_hi import devanagari_word_to_phonemes
from baatcheet_tts.numbers_hi import (
    PLACE_VALUE_NAMES,
    decimal_to_hindi,
    expand_all_numbers,
    number_to_hindi,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TTS_SRC_DIR = PROJECT_ROOT / "src" / "baatcheet_tts"


class TestZeroGplAndPrivateOwnership:
    def test_zero_copyleft_or_espeak_dependencies_in_baatcheet_tts(self) -> None:
        forbidden_tokens = ("espeak", "phonemizer", "gpl", "agpl")
        files = sorted(p for p in TTS_SRC_DIR.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
        assert files, "src/baatcheet_tts must contain implementation files"

        for path in files:
            content = path.read_text(encoding="utf-8", errors="replace")
            lowered = content.lower()
            for tok in forbidden_tokens:
                assert tok not in lowered, f"Forbidden token {tok!r} found in {path}"

            if path.suffix == ".py":
                tree = ast.parse(content, filename=str(path))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            assert not any(f in alias.name.lower() for f in ("espeak", "phonemizer", "subprocess"))
                    elif isinstance(node, ast.ImportFrom):
                        mod = (node.module or "").lower()
                        assert not any(f in mod for f in ("espeak", "phonemizer", "subprocess"))

    def test_baatcheet_tts_passes_private_ownership_scanners(self) -> None:
        assert assert_private_only(TTS_SRC_DIR) is True
        rep_res = rep_assert_private_only([TTS_SRC_DIR])
        assert rep_res["passed"] is True


class TestIndianNumbersCurrencyTimeDatePhone:
    def test_place_value_names_and_cardinals(self) -> None:
        assert PLACE_VALUE_NAMES == ("इकाई", "दहाई", "सैकड़ा", "हज़ार", "लाख", "करोड़", "अरब")
        assert number_to_hindi(0) == "शून्य"
        assert number_to_hindi(125000) == "एक लाख पच्चीस हज़ार"
        assert number_to_hindi(10000000) == "एक करोड़"
        assert number_to_hindi(1000000000) == "एक अरब"
        assert number_to_hindi(-42) == "माइनस बयालीस"

    @pytest.mark.parametrize(
        ("inp", "expected"),
        [
            ("₹1,25,000", "एक लाख पच्चीस हज़ार रुपये"),
            ("₹1.5 करोड़", "डेढ़ करोड़ रुपये"),
            ("₹2.5 लाख", "ढाई लाख रुपये"),
            ("₹1", "एक रुपया"),
            ("₹500.50", "पांच सौ रुपये पचास पैसे"),
            ("Rs. 2,500", "दो हज़ार पांच सौ रुपये"),
            ("INR 1500/-", "एक हज़ार पांच सौ रुपये"),
        ],
    )
    def test_currency_expansion(self, inp: str, expected: str) -> None:
        assert expand_all_numbers(inp) == expected

    @pytest.mark.parametrize(
        ("inp", "expected"),
        [
            ("1:30", "डेढ़ बजे"),
            ("2:30", "ढाई बजे"),
            ("10:30", "साढ़े दस बजे"),
            ("11:15", "सवा ग्यारह बजे"),
            ("12:45", "पौने एक बजे"),
            ("06:00 AM", "सुबह छह बजे"),
            ("1:30 PM", "दोपहर डेढ़ बजे"),
            ("14:30", "दोपहर ढाई बजे"),
            ("18:15", "शाम सवा छह बजे"),
            ("21:45", "रात पौने दस बजे"),
            ("7:05", "सात बजकर पांच मिनट"),
        ],
    )
    def test_time_expansion(self, inp: str, expected: str) -> None:
        assert expand_all_numbers(inp) == expected

    @pytest.mark.parametrize(
        ("inp", "expected"),
        [
            ("03/04/2027", "तीन अप्रैल दो हज़ार सत्ताईस"),
            ("03-04-2027", "तीन अप्रैल दो हज़ार सत्ताईस"),
            ("15/08/1947", "पंद्रह अगस्त एक हज़ार नौ सौ सैंतालीस"),
            ("2027-04-03", "तीन अप्रैल दो हज़ार सत्ताईस"),
        ],
    )
    def test_indian_date_expansion(self, inp: str, expected: str) -> None:
        assert expand_all_numbers(inp) == expected

    def test_phone_and_otp_pause_grouping(self) -> None:
        out_phone = expand_all_numbers("98765 43210")
        assert out_phone == "नौ आठ सात छह पांच <pause> चार तीन दो एक शून्य"

        out_intl = expand_all_numbers("+91 98765 43210")
        assert out_intl == "प्लस नौ एक <pause> नौ आठ सात छह पांच <pause> चार तीन दो एक शून्य"

        out_otp = expand_all_numbers("OTP 482910")
        assert out_otp == "OTP चार आठ दो <pause> नौ एक शून्य"

    def test_percentage_decimal_and_units(self) -> None:
        assert expand_all_numbers("15%") == "पंद्रह प्रतिशत"
        assert decimal_to_hindi("3.14") == "तीन दशमलव एक चार"
        assert expand_all_numbers("3.14") == "तीन दशमलव एक चार"
        assert expand_all_numbers("25 km") == "पच्चीस किलोमीटर"
        assert expand_all_numbers("64 GB") == "चौंसठ जी बी"
        assert expand_all_numbers("-5°C") == "माइनस पांच डिग्री सेल्सियस"


class TestExceptionDictionary:
    def test_seed_dictionary_covers_required_categories(self) -> None:
        d = ExceptionDictionary.default()
        assert DEFAULT_SEED_PATH.is_file()
        assert len(d) >= 150

        for abbrev in ("Dr.", "Mr.", "Mrs.", "Prof.", "No."):
            assert d.lookup(abbrev) is not None
        assert d.lookup("Dr.").spoken == "डॉक्टर"
        assert d.lookup("No.").spoken == "नंबर"
        assert d.lookup("no") is None or d.lookup("no").spoken != "नंबर"

        for acr, expected in (
            ("MRI", "एम आर आई"),
            ("UPI", "यू पी आई"),
            ("OTP", "ओ टी पी"),
            ("PIN", "पिन"),
            ("SMS", "एस एम एस"),
            ("URL", "यू आर एल"),
            ("NASA", "नासा"),
            ("AI", "ए आई"),
        ):
            entry = d.lookup(acr)
            assert entry is not None and entry.spoken == expected

        for brand in ("WhatsApp", "Bluetooth", "Wi-Fi", "Google"):
            assert d.lookup(brand) is not None

        for rom in ("kal", "milte", "hain"):
            assert d.lookup(rom) is not None and d.lookup(rom).lang == "hi_roman"

    def test_scales_cleanly_to_10000_plus_entries_with_json_and_tsv_overlays(self, tmp_path: Path) -> None:
        json_overlay = tmp_path / "custom_overlay.json"
        tsv_overlay = tmp_path / "custom_overlay.tsv"

        json_entries = [
            {"token": f"CustomTok{i}", "spoken": f"कस्टम{i}", "lang": "en", "category": "custom"}
            for i in range(6000)
        ]
        # Override Dr. in overlay to verify overlay precedence
        json_entries.append({"token": "HinglishTestBrand", "spoken": "हिंग्लिशब्रांड", "lang": "en"})
        json_overlay.write_text(json.dumps({"entries": json_entries}, ensure_ascii=False), encoding="utf-8")

        tsv_lines = ["token\tspoken\tphonemes\tcategory\tlang"]
        for i in range(6000, 11000):
            tsv_lines.append(f"TsvTok{i}\tटीएसवी{i}\t\tcustom\thi_roman")
        tsv_overlay.write_text("\n".join(tsv_lines) + "\n", encoding="utf-8")

        t0 = time.perf_counter()
        d = ExceptionDictionary.from_files(DEFAULT_SEED_PATH, overlay_paths=[json_overlay, tsv_overlay])
        elapsed = time.perf_counter() - t0

        assert len(d) >= 11000
        assert elapsed < 2.0
        assert d.lookup("CustomTok5999").spoken == "कस्टम5999"
        assert d.lookup("TsvTok10999").spoken == "टीएसवी10999"
        assert d.lookup("HinglishTestBrand").spoken == "हिंग्लिशब्रांड"

        brain = T1TextBrain(exception_dict=d)
        res = brain.normalize("HinglishTestBrand और TsvTok10999")
        assert "हिंग्लिशब्रांड" in res.normalized_text
        assert "टीएसवी10999" in res.normalized_text


class TestRuleBasedHindiG2P:
    @pytest.mark.parametrize(
        ("word", "expected_phonemes"),
        [
            ("नमक", "n a m a k"),
            ("समझना", "s a m a jh n aa"),
            ("कमल", "k a m a l"),
            ("जनता", "j a n t aa"),
            ("अदरक", "a d r a k"),
            ("लड़का", "l a R k aa"),
            ("किताब", "k i t aa b"),
            ("पुस्तक", "p u s t a k"),
            ("मित्र", "m i t r a"),
        ],
    )
    def test_schwa_deletion_rules(self, word: str, expected_phonemes: str) -> None:
        assert devanagari_word_to_phonemes(word) == expected_phonemes

    def test_nasalization_contrast(self) -> None:
        assert devanagari_word_to_phonemes("हैं") == "h ai~"
        assert devanagari_word_to_phonemes("है") == "h ai"
        assert devanagari_word_to_phonemes("में") == "m e~"
        assert devanagari_word_to_phonemes("मे") == "m e"

    def test_nukta_and_non_nukta_pronunciation(self) -> None:
        assert devanagari_word_to_phonemes("ज़रा") == "z a r aa"
        assert devanagari_word_to_phonemes("जरा") == "j a r aa"
        assert devanagari_word_to_phonemes("फ़ोन") == "f o n"
        assert devanagari_word_to_phonemes("फोन") == "ph o n"
        assert devanagari_word_to_phonemes("क़दम") == "q a d a m"
        assert devanagari_word_to_phonemes("ख़बर") == "x a b a r"
        assert devanagari_word_to_phonemes("ग़लत") == "G a l a t"


class TestT1NormalizerPipeline:
    def test_returns_t1_normalization_result_contract(self) -> None:
        res = normalize_for_tts("Dr. Sharma का ₹1,25,000 वाला order 03/04/2027 को 10:30 पर dispatch हुआ।")
        assert isinstance(res, T1NormalizationResult)
        assert "डॉक्टर शर्मा" in res.normalized_text
        assert "एक लाख पच्चीस हज़ार रुपये" in res.normalized_text
        assert "ऑर्डर" in res.normalized_text
        assert "तीन अप्रैल दो हज़ार सत्ताईस" in res.normalized_text
        assert "साढ़े दस बजे" in res.normalized_text
        assert "डिस्पैच" in res.normalized_text
        assert "<pause_long>" in res.phonemes
        assert "Dr." in res.used_exceptions
        assert "Sharma" in res.used_exceptions

    def test_mixed_hindi_english_and_roman_hinglish(self) -> None:
        brain = T1TextBrain()
        res_roman = brain.normalize("kal milte hain")
        assert res_roman.normalized_text == "कल मिलते हैं"
        assert [t.lang for t in res_roman.token_tags] == ["hi_roman", "hi_roman", "hi_roman"]
        assert "h ai~" in res_roman.phonemes

        res_ctx_en = brain.normalize("call me")
        assert "कॉल" in res_ctx_en.normalized_text
        assert "में" not in res_ctx_en.normalized_text

        res_ctx_hi = brain.normalize("ghar me sab theek hai")
        assert res_ctx_hi.normalized_text == "घर में सब ठीक है"

        res_main_en = brain.normalize("main server busy है")
        assert "मैं" not in res_main_en.normalized_text

        res_main_hi = brain.normalize("main theek hoon")
        assert res_main_hi.normalized_text == "मैं ठीक हूं"

    def test_empty_emoji_url_and_prosody_robustness(self) -> None:
        brain = T1TextBrain()
        for empty_case in ("", "   ", "😊🎉🙏"):
            res = brain.normalize(empty_case)
            assert res.normalized_text == ""
            assert res.phonemes == ""
            assert res.token_tags == ()

        url_res = brain.normalize("Check https://baatcheet.in/03/04/2027?otp=482910 😊")
        assert "दो हज़ार सत्ताईस" not in url_res.normalized_text
        assert "बातचीत डॉट इन" in url_res.normalized_text
        assert url_res.phonemes

        q_res = brain.normalize("क्या आप आ रहे हैं?")
        assert any(pm.marker == "<question>" for pm in q_res.pause_markers)
        assert q_res.phonemes.endswith("<question>")


class TestT1CliAndBenchmark:
    def test_benchmark_passes_above_98_percent(self) -> None:
        report = run_benchmark()
        assert report["total"] >= 116
        assert report["pass_rate_pct"] >= 98.0
        assert report["benchmark_passed"] is True
        assert report["failures"] == []

    def test_cli_benchmark_text_and_jsonl(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        rc_bench = tts_cli_main(["--benchmark"])
        assert rc_bench == 0
        bench_out = json.loads(capsys.readouterr().out)
        assert bench_out["benchmark_passed"] is True

        rc_text = tts_cli_main(["--text", "₹1.5 करोड़ और 1:30"])
        assert rc_text == 0
        text_out = json.loads(capsys.readouterr().out)
        assert "डेढ़ करोड़ रुपये" in text_out["normalized_text"]
        assert "डेढ़ बजे" in text_out["normalized_text"]

        in_jsonl = tmp_path / "in.jsonl"
        out_jsonl = tmp_path / "out.jsonl"
        in_jsonl.write_text(
            json.dumps({"id": "1", "text": "Dr. Sharma 98765 43210"}, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        rc_jsonl = tts_cli_main(["--input-jsonl", str(in_jsonl), "--output-jsonl", str(out_jsonl)])
        assert rc_jsonl == 0
        _ = capsys.readouterr()
        out_row = json.loads(out_jsonl.read_text(encoding="utf-8").strip())
        assert "डॉक्टर शर्मा" in out_row["t1_normalized_text"]
        assert "नौ आठ सात छह पांच, चार तीन दो एक शून्य" in out_row["t1_normalized_text"]

    def test_currency_scale_word_boundary_and_duplicate_baje_regressions(self) -> None:
        # Must NOT treat leading 'k' of 'ka'/'ke'/'kar' as thousands scale
        assert expand_all_numbers("₹1,25,000 ka") == "एक लाख पच्चीस हज़ार रुपये ka"
        assert expand_all_numbers("₹500 ke andar") == "पांच सौ रुपये ke andar"
        assert expand_all_numbers("₹100 kar do") == "एक सौ रुपये kar do"
        # Standalone 'k' MUST still expand to हज़ार
        assert expand_all_numbers("₹2.5k ka bill") == "ढाई हज़ार रुपये ka bill"
        # Trailing 'baje' / 'बजे' must NOT duplicate
        assert expand_all_numbers("10:30 baje") == "साढ़े दस बजे"
        assert expand_all_numbers("10:30 बजे") == "साढ़े दस बजे"
        assert expand_all_numbers("6:00 am baje") == "सुबह छह बजे"
        # Full end-to-end Hinglish sentence check
        res = normalize_for_tts("₹1,25,000 ka UPI payment kal 10:30 baje Dr. Sharma ko bheja")
        assert "हज़ार हज़ार" not in res.normalized_text
        assert "रुपयेa" not in res.normalized_text
        assert "बजे बजे" not in res.normalized_text
        assert "एक लाख पच्चीस हज़ार रुपये का" in res.normalized_text
        assert "साढ़े दस बजे" in res.normalized_text
        assert "भेजा" in res.normalized_text

    def test_multilang_audit_t1_regressions(self) -> None:
        # 1. Currency must NOT double trailing "रुपये"
        assert expand_all_numbers("₹1.5 करोड़ रुपये") == "डेढ़ करोड़ रुपये"
        assert expand_all_numbers("कुल भुगतान ₹1,25,000 और ₹1.5 करोड़ रुपये है।") == (
            "कुल भुगतान एक लाख पच्चीस हज़ार रुपये और डेढ़ करोड़ रुपये है।"
        )
        res_cur = normalize_for_tts("कुल भुगतान ₹1,25,000 और ₹1.5 करोड़ रुपये है।")
        assert "रुपये रुपये" not in res_cur.normalized_text
        assert "डेढ़ करोड़ रुपये" in res_cur.normalized_text

        # 2. Hyphenated Latin+Devanagari compound must transliterate Latin side ("meeting-वीटिंग")
        res_hyph = normalize_for_tts("meeting-वीटिंग छोड़ो, payment मत करना जब तक मैं confirm न करूँ।")
        assert "meeting" not in res_hyph.normalized_text.lower()
        assert "मीटिंग-वीटिंग" in res_hyph.normalized_text
        assert "पेमेंट" in res_hyph.normalized_text
        assert "कन्फ़र्म" in res_hyph.normalized_text

        # Known hyphenated exceptions like Wi-Fi must stay intact
        res_wifi = normalize_for_tts("Wi-Fi चालू करो")
        assert "वाई फाई" in res_wifi.normalized_text

        # 3. Hindi abbreviation "डॉ." must expand cleanly to "डॉक्टर"
        res_doc = normalize_for_tts("डॉ. राजेश्वर शर्मा और प्रियंका चौरसिया से मीटिंग है।")
        assert "डॉ." not in res_doc.normalized_text
        assert "डॉक्टर राजेश्वर शर्मा" in res_doc.normalized_text
        # Trailing punctuation after "डॉ." must also be preserved
        res_doc_comma = normalize_for_tts("डॉ., कृपया सुनिए।")
        assert "डॉक्टर, कृपया सुनिए।" == res_doc_comma.normalized_text
