from baatcheet_stt.mai_postprocess import normalize_maithili_ctc


def test_normalize_maithili_ctc_dedups_matras_and_splits_postpositions() -> None:
    raw = "विभिन्न वस्तुसभक निर्यातसँ देशमे दानाावला प्रधानमन्त्रीीक"
    out = normalize_maithili_ctc(raw)
    assert "वस्तु सभक" in out
    assert "निर्यात सँ" in out
    assert "देश मे" in out
    assert "दानावला" in out
    assert "प्रधानमन्त्रीक" in out
    assert normalize_maithili_ctc("नहिी बान्हिीकय") == "नहि बान्हि" + "कय"
    assert normalize_maithili_ctc(out) == out  # idempotent
