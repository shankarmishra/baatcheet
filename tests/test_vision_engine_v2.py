"""Unit tests for Baatcheet Vision Engine v2: Model Registry, Fusion, Grounded Assistant."""

from __future__ import annotations

from pathlib import Path

from baatcheet_ocr.fusion import fuse_fast_and_deep
from baatcheet_ocr.model_registry import MODEL_REGISTRY, export_registry_summary, verify_model_integrity
from baatcheet_ocr.paddle_vl_engine import should_escalate_to_vl
from baatcheet_ocr.vision_assistant import answer_document_question, search_document


def test_registry_has_verified_active_models_and_rejects_openrail():
    summary = export_registry_summary()
    assert summary["schema"] == "baatcheet.vision_model_registry.v1"
    by_id = {m.model_id: m for m in MODEL_REGISTRY}
    assert by_id["paddleocr-vl-1.8"].license == "Apache-2.0"
    assert by_id["paddleocr-vl-1.8"].commercial_ok is True
    assert by_id["chandra-ocr-2"].status == "rejected"
    assert by_id["chandra-ocr-2"].commercial_ok is False
    # Verify real SHA-256 of active DocQuadNet & PP-OCRv6_tiny_det candidate models on disk
    res = verify_model_integrity(by_id["docquadnet-256"])
    assert res["present"] is True
    assert res["sha_ok"] is True
    res_v6 = verify_model_integrity(by_id["ppocrv6-tiny-det"])
    assert res_v6["present"] is True
    assert res_v6["sha_ok"] is True


def test_fusion_recovers_rupee_symbol_and_blocks_transliteration():
    fast_lines = [
        {"line_id": "L1_1", "bbox": [10, 10, 200, 35], "text": "Subtotal 7863.00", "confidence": 0.80},
        {"line_id": "L1_2", "bbox": [10, 45, 220, 70], "text": "भारती कुलकर्णी", "confidence": 0.91},
    ]
    deep_text = "Subtotal ₹863.00\nBharati Kulakarni"
    fused = fuse_fast_and_deep(fast_lines, deep_text)

    l1, l2 = fused["lines"][0], fused["lines"][1]
    assert "₹863.00" in l1["selected_text"]
    assert l1["selected_model"] == "paddleocr_vl_18_gguf"
    assert l1["verification_status"] == "needs_review"
    assert len(l1["candidates"]) == 2

    # Devanagari line MUST NOT be silently transliterated into Latin!
    assert l2["selected_text"] == "भारती कुलकर्णी"
    assert "transliteration_blocked" in l2["review_reasons"]
    assert fused["transliteration_blocked"] == 1


def test_fusion_preserves_agreed_high_confidence_lines():
    fast_lines = [{"line_id": "L1_1", "bbox": [0, 0, 100, 20], "text": "GSTIN: 09ABCDE9124F1Z9", "confidence": 0.98}]
    fused = fuse_fast_and_deep(fast_lines, "GSTIN: 09ABCDE9124F1Z9")
    assert fused["agreed_lines"] == 1
    assert fused["consensus_pct"] == 100.0
    assert fused["lines"][0]["verification_status"] == "agreed"


def test_escalation_gate_only_triggers_when_needed():
    esc, reasons = should_escalate_to_vl({"verifiers": {"gstin_status": "pass", "math_status": "pass"}, "avg_confidence": 0.95, "tables_count": 0})
    assert esc is False and reasons == []

    esc2, reasons2 = should_escalate_to_vl({"verifiers": {"math_status": "review", "rupee_confusion_suspects": 1}, "avg_confidence": 0.78, "tables_count": 1})
    assert esc2 is True
    assert "math_review" in reasons2 and "rupee_confusion_suspect" in reasons2


def test_grounded_vision_assistant_never_mutates_ocr_and_cites_evidence():
    dg = {
        "kv_pairs": [{"id": "kv_1", "page": 1, "bbox": [10, 50, 200, 80], "key": "GSTIN", "value": "09ABCDE9124F1Z9", "confidence": 0.99}],
        "lines": [{"line_id": "L1_5", "page": 1, "bbox": [10, 200, 220, 230], "selected_text": "कुल राशि ₹906.16", "raw_confidence": 0.93}],
        "verifiers": {"gstin_status": "pass", "math_status": "pass", "math_detail": "863 + 21.58 + 21.58 = 906.16"},
    }
    ans_gst = answer_document_question("What is the GSTIN?", dg)
    assert ans_gst["grounded"] is True
    assert ans_gst["verbatim_ocr_mutated"] is False
    assert "09ABCDE9124F1Z9" in ans_gst["answer"]
    assert ans_gst["citations"][0]["page"] == 1

    ans_tot = answer_document_question("What is the total amount?", dg)
    assert ans_tot["grounded"] is True
    assert "906.16" in ans_tot["answer"]
    assert ans_tot["calculations"] == "863 + 21.58 + 21.58 = 906.16"

    ans_miss = answer_document_question("What is the flight gate number?", dg)
    assert ans_miss["grounded"] is False
    assert ans_miss["citations"] == []

    hits = search_document("906.16", dg)
    assert len(hits) == 1 and hits[0]["node_id"] == "L1_5"


def test_run_vision_pipeline_rebuilds_verifiers_and_kv_from_fused_lines(tmp_path: Path):
    from types import SimpleNamespace
    from PIL import Image
    from baatcheet_ocr.contracts import BoundingBox, OcrLine, ScriptType
    from baatcheet_ocr.vision_engine import run_vision_pipeline

    img_p = tmp_path / "bill.png"
    Image.new("RGB", (500, 400), color="white").save(img_p)

    fake_lines = (
        OcrLine("GSTIN: 09ABCDE9124F1Z9", BoundingBox(20, 20, 260, 45), ScriptType.LATIN, 0.99, reading_order=0),
        OcrLine("Subtotal", BoundingBox(20, 80, 120, 105), ScriptType.LATIN, 0.98, reading_order=1),
        OcrLine("7863.00", BoundingBox(380, 80, 470, 105), ScriptType.LATIN, 0.92, reading_order=2),
        OcrLine("CGST 2.5%", BoundingBox(20, 120, 130, 145), ScriptType.LATIN, 0.97, reading_order=3),
        OcrLine("721.58", BoundingBox(380, 120, 470, 145), ScriptType.LATIN, 0.91, reading_order=4),
        OcrLine("SGST 2.5%", BoundingBox(20, 160, 130, 185), ScriptType.LATIN, 0.97, reading_order=5),
        OcrLine("F21.58", BoundingBox(380, 160, 470, 185), ScriptType.LATIN, 0.89, reading_order=6),
        OcrLine("Total", BoundingBox(20, 200, 90, 225), ScriptType.LATIN, 0.98, reading_order=7),
        OcrLine("7906.16", BoundingBox(380, 200, 470, 225), ScriptType.LATIN, 0.90, reading_order=8),
    )

    class _FakeFast:
        def recognize(self, prepared):
            return SimpleNamespace(lines=fake_lines)

    class _FakeVl:
        def is_available(self) -> bool:
            return True

        def recognize_file(self, path, prompt="OCR:"):
            return {
                "text": "GSTIN: 09ABCDE9124F1Z9\nSubtotal\n₹863.00\nCGST 2.5%\n₹21.58\nSGST 2.5%\n₹21.58\nTotal\n₹906.16",
                "latency_s": 0.1,
                "rupee_count": 4,
                "model": "PaddleOCR-VL-1.8-0.9B",
            }

    out = run_vision_pipeline(
        img_p,
        mode="auto",
        question="What is the total amount?",
        fast_engine=_FakeFast(),
        vl_client=_FakeVl(),
    )
    assert out["deep_escalation"]["invoked"] is True
    assert "math_review" in out["deep_escalation"]["reasons"]
    # Fast baseline stays preserved untouched
    assert "7863.00" in out["verbatim_ocr"]["fast_ppocrv5"]
    assert out["verifiers_fast"]["math_status"] == "review"
    # Fused verifiers, KV pairs, and assistant citations reflect upgraded ₹ values & real bboxes
    assert out["verifiers"]["math_status"] == "pass"
    assert out["verifiers"]["extracted_kv"]["CGST"] == "₹21.58"
    assert out["verifiers"]["extracted_kv"]["Total"] == "₹906.16"
    kv_by_key = {kv["key"]: kv for kv in out["kv_pairs"]}
    assert kv_by_key["Total"]["value"] == "₹906.16"
    assert kv_by_key["Total"]["bbox"] != [0.0, 0.0, 0.0, 0.0]
    assert out["assistant_answer"]["grounded"] is True
    assert out["assistant_answer"]["verbatim_ocr_mutated"] is False
    assert "₹906.16" in out["assistant_answer"]["answer"]


def test_fusion_splits_multispace_table_rows_without_rupee_duplication():
    fast_lines = [
        {"line_id": "L1_1", "bbox": [10, 10, 150, 30], "text": "नमक टाटा 1kg", "confidence": 0.94},
        {"line_id": "L1_2", "bbox": [260, 10, 290, 30], "text": "2", "confidence": 0.99},
        {"line_id": "L1_3", "bbox": [350, 10, 420, 30], "text": "756.00", "confidence": 0.91},
    ]
    deep_text = "नमक टाटा 1kg          2          ₹56.00"
    fused = fuse_fast_and_deep(fast_lines, deep_text)
    assert fused["fused_text"].count("₹") == 1
    assert fused["lines"][0]["selected_text"] == "नमक टाटा 1kg"
    assert fused["lines"][1]["selected_text"] == "2"
    assert fused["lines"][2]["selected_text"] == "₹56.00"
