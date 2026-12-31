"""Unit tests for the SYSPIN 30hr native Maithili TTS wrapper."""

from __future__ import annotations

from baatcheet_tts.syspin_maithili import (
    SYSPIN_VOICE_MAP,
    get_syspin_maithili_tts,
    split_maithili_clauses,
)


def test_split_maithili_clauses_replaces_danda_and_splits() -> None:
    out = split_maithili_clauses("प्रणाम मित्र! अहाँ केहन छी? आइ मौसम बहुत नीक अछि। कहू, की काज करी?")
    assert len(out) == 4
    assert all("।" not in s for s in out)


def test_syspin_maithili_singleton_and_voices() -> None:
    a = get_syspin_maithili_tts()
    b = get_syspin_maithili_tts()
    assert a is b
    assert "syspin_mai_female" in SYSPIN_VOICE_MAP
    assert "syspin_mai_male" in SYSPIN_VOICE_MAP
    assert isinstance(a.available_voices(), list)
