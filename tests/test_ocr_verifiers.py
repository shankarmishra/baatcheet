from baatcheet_ocr.verifiers import verify_receipt_and_fields


def test_detects_rupee_to_7_leading_digit_confusion_via_bill_math() -> None:
    # Real PP-OCRv5 error pattern from bc_lo_kir_0000: ₹863.00 -> 7863.00
    raw = (
        "मधुवन मिल्क & ग्रोसरी\n"
        "GSTIN: 09ABCDE6910F1Z1\n"
        "Bill No: KRN-99300\n"
        "Date: 03/12/2026\n"
        "Subtotal 7863.00\n"
        "CGST 2.5% 721.58\n"
        "SGST 2.5% 721.58\n"
        "कुल राशि (Total) 7906.16\n"
    )
    rep = verify_receipt_and_fields(raw)
    assert rep.gstin_status == "pass"
    assert rep.extracted_kv["GSTIN"] == "09ABCDE6910F1Z1"
    assert rep.extracted_kv["Bill No"] == "KRN-99300"
    assert rep.extracted_kv["Date"] == "03/12/2026"
    assert rep.rupee_confusion_suspects == 1
    assert rep.math_status == "review"
    assert rep.suggestions[0]["suggested"] == "₹906.16"
    assert rep.suggestions[0]["requires_user_review"] is True


def test_valid_bill_math_passes_cleanly() -> None:
    raw = (
        "GSTIN: 09ABCDE6910F1Z1\n"
        "Subtotal ₹831.00\n"
        "CGST 2.5% ₹20.78\n"
        "SGST 2.5% ₹20.78\n"
        "Total ₹872.56\n"
    )
    rep = verify_receipt_and_fields(raw)
    assert rep.math_status == "pass"
    assert rep.gstin_status == "pass"
    assert rep.rupee_confusion_suspects == 0


def test_corrupted_gstin_flagged_for_review() -> None:
    raw = "GSTM1 094BCDE691OF1Z1\nTotal ₹100.00\n"
    rep = verify_receipt_and_fields(raw)
    assert rep.gstin_status == "review"
    assert rep.suggestions[0]["field"] == "GSTIN"
    assert rep.suggestions[0]["requires_user_review"] is True
