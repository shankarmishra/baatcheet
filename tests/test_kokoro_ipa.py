"""Unit tests for clean-room pure-Python Kokoro-82M IPA conversion (zero espeak-ng/GPL)."""

from __future__ import annotations

import ast
from pathlib import Path

from baatcheet_tts.kokoro_ipa import _baatcheet_tokens_to_ipa, text_to_kokoro_ipa

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_no_gpl_or_espeak_imports_in_kokoro_module() -> None:
    src = (REPO_ROOT / "src" / "baatcheet_tts" / "kokoro_ipa.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    banned = {"espeak", "espeakng", "misaki", "kokoro", "phonemizer"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0].lower() not in banned
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0].lower() not in banned


def test_currency_time_hinglish_to_kokoro_ipa() -> None:
    norm, ipa = text_to_kokoro_ipa("₹1,25,000 ka payment kal 10:30 baje Dr. Sharma ko bheja.")
    assert "एक लाख पच्चीस हज़ार" in norm
    assert "डॉक्टर शर्मा" in norm
    assert "lɑːkʰ" in ipa
    assert "ɖɔːkʈəɾ" in ipa
    assert "ʃəɾmɑː" in ipa


def test_hyphenated_compound_keeps_medial_schwa() -> None:
    _, ipa = text_to_kokoro_ipa("गरमा-गरम चाय")
    assert "ɡəɾmɑː" in ipa
    assert "ɡəɾəm" in ipa
    assert "ʧɑːj" in ipa


def test_nasalization_combines_with_tilde_vocab() -> None:
    ipa = _baatcheet_tokens_to_ipa("m e~")
    assert ipa == "me\u0303"


def test_empty_text_returns_empty() -> None:
    assert text_to_kokoro_ipa("   ") == ("", "")
