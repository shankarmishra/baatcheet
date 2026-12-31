"""Unit and integration tests for Baatcheet-DocGraph v1 OCR stack.

Covers:
1. DocGraphBlock / DocGraphDocument hierarchy, normalized [0..1] geometry,
   immutable raw_text, trust_boundary='UNTRUSTED_DATA', Relationship edges
   (CHILD, VALUE, ANSWER), integrity checks, KV & merged-cell table extraction,
   JSON round-trip, and OcrResult -> DocGraphDocument conversion.
2. Repetition-loop detector (n-gram cycles, spaceless Devanagari loops,
   char runs, diversity collapse, thermal separator non-false-positive, fallback).
3. Devanagari NFC/halant/nukta normalizer, hard-pair look-alike confusion
   auditor (बा↔वा, घ↔ध, म↔भ, द↔ध, ड↔ड़, ढ↔ढ़, conjuncts क्ष/त्र/ज्ञ/श्र/त्त, matras),
   and CER / WER / chrF++ / Exact-Line / Field-EM scorers.
4. Synthetic Indian DocGraph dataset outputs (1,200 docs, 960/120/120 split,
   zero doc-level leakage, non-blank images, valid DocGraph graphs, reports).
5. Kaggle notebook valid JSON + every code cell passes Python compile().
"""

from __future__ import annotations

import json
from dataclasses import FrozenInstanceError
from pathlib import Path

import cv2
import pytest

from baatcheet_ocr import (
    BlockType,
    BoundingBox,
    DocGraphBlock,
    DocGraphDocument,
    EntityType,
    NormalizedBoundingBox,
    NormalizedGeometry,
    NormalizedPoint,
    OcrLine,
    OcrRegion,
    OcrResult,
    OcrStatus,
    Relationship,
    RelationshipType,
    ScriptType,
    audit_devanagari_confusions,
    compute_cer,
    compute_chrf_pp,
    compute_exact_line,
    compute_field_em,
    compute_wer,
    detect_repetition_loop,
    evaluate_predictions,
    normalize_devanagari,
    ocr_result_to_docgraph,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_docgraph_hierarchy_kv_tables_and_roundtrip() -> None:
    geom = NormalizedGeometry(
        bounding_box=NormalizedBoundingBox(0.1, 0.2, 0.4, 0.1),
        polygon=(
            NormalizedPoint(0.1, 0.2),
            NormalizedPoint(0.5, 0.2),
            NormalizedPoint(0.5, 0.3),
            NormalizedPoint(0.1, 0.3),
        ),
    )

    word_k = DocGraphBlock(id="wk", block_type=BlockType.WORD, raw_text="कुल राशि", geometry=geom, confidence=99.0)
    word_v = DocGraphBlock(id="wv", block_type=BlockType.WORD, raw_text="₹450.00", geometry=geom, confidence=98.5)
    kv_val = DocGraphBlock(
        id="val1",
        block_type=BlockType.KEY_VALUE_SET,
        entity_types=(EntityType.VALUE,),
        relationships=(Relationship(RelationshipType.CHILD, ("wv",)),),
    )
    kv_key = DocGraphBlock(
        id="key1",
        block_type=BlockType.KEY_VALUE_SET,
        entity_types=(EntityType.KEY,),
        relationships=(
            Relationship(RelationshipType.CHILD, ("wk",)),
            Relationship(RelationshipType.VALUE, ("val1",)),
        ),
        confidence=97.0,
    )
    c1 = DocGraphBlock(
        id="c1",
        block_type=BlockType.CELL,
        row_index=1,
        column_index=1,
        row_span=1,
        column_span=2,
        raw_text="Merged Header",
    )
    c2 = DocGraphBlock(
        id="c2",
        block_type=BlockType.CELL,
        row_index=2,
        column_index=1,
        row_span=2,
        column_span=1,
        raw_text="Category",
    )
    c3 = DocGraphBlock(id="c3", block_type=BlockType.CELL, row_index=2, column_index=2, raw_text="₹300")
    c4 = DocGraphBlock(id="c4", block_type=BlockType.CELL, row_index=3, column_index=2, raw_text="₹150")
    tbl = DocGraphBlock(
        id="tbl1",
        block_type=BlockType.TABLE,
        relationships=(Relationship(RelationshipType.CHILD, ("c1", "c2", "c3", "c4")),),
    )
    seal = DocGraphBlock(id="seal1", block_type=BlockType.SEAL, raw_text="PAID")
    qa = DocGraphBlock(
        id="qa1",
        block_type=BlockType.QUERY_ANSWER,
        query="What is total?",
        raw_text="₹450.00",
        relationships=(Relationship(RelationshipType.ANSWER, ("val1",)),),
    )
    page = DocGraphBlock(
        id="p1",
        block_type=BlockType.PAGE,
        raw_text="कुल राशि ₹450.00",
        relationships=(Relationship(RelationshipType.CHILD, ("key1", "val1", "tbl1", "seal1", "qa1")),),
    )

    doc = DocGraphDocument(
        doc_id="doc_test_1",
        blocks=(page, kv_key, kv_val, word_k, word_v, tbl, c1, c2, c3, c4, seal, qa),
        image_width=1000,
        image_height=1000,
    )
    assert doc.validate_integrity() == []

    # Immutability & trust boundary invariants
    with pytest.raises(FrozenInstanceError):
        word_k.raw_text = "tampered"  # type: ignore[misc]
    with pytest.raises(ValueError, match="UNTRUSTED_DATA"):
        DocGraphBlock(id="bad", block_type=BlockType.LINE, trust_boundary="TRUSTED")
    with pytest.raises(ValueError, match="normalized"):
        NormalizedPoint(1.5, 0.2)
    with pytest.raises(ValueError, match="offline must be True"):
        DocGraphDocument(doc_id="bad_online", blocks=(), offline=False)

    # KV and merged-cell table extraction
    kvs = doc.extract_key_values()
    assert len(kvs) == 1
    assert kvs[0]["key"] == "कुल राशि"
    assert kvs[0]["value"] == "₹450.00"
    assert kvs[0]["trust_boundary"] == "UNTRUSTED_DATA"

    tables = doc.extract_tables()
    assert len(tables) == 1
    assert tables[0]["rows"] == 3
    assert tables[0]["cols"] == 2
    assert tables[0]["grid"][0] == ["Merged Header", "Merged Header"]
    assert tables[0]["grid"][1][0] == "Category"
    assert tables[0]["grid"][2][0] == "Category"
    assert tables[0]["grid"][2][1] == "₹150"
    assert [doc.resolve_block_text(a) for a in doc.answers_of("qa1")] == ["₹450.00"]

    # Lossless JSON round-trip
    restored = DocGraphDocument.from_json(doc.to_json())
    assert restored.validate_integrity() == []
    assert restored.to_dict() == doc.to_dict()


def test_docgraph_integrity_catches_dangling_and_duplicates() -> None:
    b1 = DocGraphBlock(
        id="dup",
        block_type=BlockType.PAGE,
        relationships=(Relationship(RelationshipType.CHILD, ("missing_node",)),),
    )
    b2 = DocGraphBlock(id="dup", block_type=BlockType.LINE, raw_text="hi")
    bad_cell = DocGraphBlock(id="c_bad", block_type=BlockType.CELL)
    doc = DocGraphDocument(doc_id="bad_doc", blocks=(b1, b2, bad_cell))
    errs = doc.validate_integrity()
    assert any("Duplicate block ID" in e for e in errs)
    assert any("Dangling CHILD edge" in e for e in errs)
    assert any("missing row_index" in e for e in errs)


def test_ocr_result_to_docgraph_preserves_confidence_separation() -> None:
    line = OcrLine(
        text="नमस्ते Bill ₹120",
        bounding_box=BoundingBox(50, 100, 450, 140),
        script=ScriptType.MIXED,
        engine_confidence=0.87,
        calibrated_confidence=None,  # Must stay None — NEVER copied from engine_confidence!
        reading_order=0,
    )
    region = OcrRegion(
        region_id="r0",
        lines=(line,),
        bounding_box=BoundingBox(40, 90, 460, 150),
        script=ScriptType.MIXED,
        region_type="receipt_header",
        reading_order=0,
    )
    ocr_res = OcrResult(
        status=OcrStatus.OK,
        raw_text="नमस्ते Bill ₹120",
        lines=(line,),
        regions=(region,),
        engine_id="paddle_ppocrv5",
        model_version="v5-local",
        preprocessing_id="original",
        offline=True,
        provenance=(("source_sha256", "abcdef1234567890"),),
    )
    dg = ocr_result_to_docgraph(ocr_res, image_width=500, image_height=500)
    assert dg.validate_integrity() == []
    assert dg.trust_boundary == "UNTRUSTED_DATA"
    assert dg.offline is True
    line_blocks = dg.blocks_of_type(BlockType.LINE)
    assert len(line_blocks) == 1
    lb = line_blocks[0]
    assert lb.raw_text == "नमस्ते Bill ₹120"
    assert lb.confidence is None
    assert lb.engine_confidence == pytest.approx(87.0)
    assert lb.geometry is not None
    assert lb.geometry.bounding_box.left == pytest.approx(0.1)
    assert lb.geometry.bounding_box.width == pytest.approx(0.8)
    assert len(dg.blocks_of_type(BlockType.WORD)) == 3


def test_repetition_loop_guard_thermal_receipts() -> None:
    benign = (
        "बाबा किराना स्टोर\n"
        "------------------------\n"
        "बासमती चावल 1kg ₹112.00\n"
        "चीनी 1kg ₹46.00\n"
        "------------------------\n"
        "कुल राशि ₹158.00"
    )
    clean_rep = detect_repetition_loop(benign)
    assert clean_rep.is_looping is False
    assert clean_rep.recommended_fallback is None
    assert clean_rep.severity == "none"

    ngram_loop = "चीनी ₹46.00 चीनी ₹46.00 चीनी ₹46.00 चीनी ₹46.00"
    r1 = detect_repetition_loop(ngram_loop)
    assert r1.is_looping is True
    assert r1.recommended_fallback == "pp_ocrv5_ctc"
    assert r1.max_consecutive_ngram_repeats >= 4

    spaceless_loop = "आटाआटाआटाआटाआटा"
    r2 = detect_repetition_loop(spaceless_loop)
    assert r2.is_looping is True
    assert r2.recommended_fallback == "pp_ocrv5_ctc"

    runaway_char = "कुल राशि ₹100.00 अअअअअअअअअअ"
    r3 = detect_repetition_loop(runaway_char)
    assert r3.is_looping is True
    assert r3.recommended_fallback == "pp_ocrv5_ctc"


def test_devanagari_normalizer_confusions_and_metrics() -> None:
    # Precomposed nukta ड़ (\u095c) vs decomposed ड + \u093c must normalize identically.
    assert normalize_devanagari("स\u095cक") == normalize_devanagari("सड\u093cक")
    assert normalize_devanagari("बा\u200cज़ार   ₹100") == normalize_devanagari("बाज़ार ₹100")

    ref = "बाज़ार में घर और धर्म, मछली, दवा, सड़क और क्षेत्रीय शिक्षा।"
    hyp = "वाज़ार में धर और घरम, भछली, धवा, सडक और छेत्रीय शिक्षा।"
    audit = audit_devanagari_confusions(ref, hyp)
    assert audit.nukta_errors >= 1
    assert any("ब->व" in k or "बा->वा" in k for k in audit.hard_pair_confusions)
    assert any("घ->ध" in k for k in audit.hard_pair_confusions)
    assert any("म->भ" in k for k in audit.hard_pair_confusions)
    assert any("द->ध" in k for k in audit.hard_pair_confusions)
    assert audit.conjunct_ref_counts.get("क्ष", 0) == 2
    assert audit.conjunct_preserved_counts.get("क्ष", 0) == 1

    assert compute_cer("नमस्ते", "नमस्ते") == 0.0
    assert compute_wer("कुल राशि 100", "कुल राशि 100") == 0.0
    assert compute_exact_line("स\u095cक", "सड\u093cक") is True
    assert compute_chrf_pp("बाज़ार ₹450.00", "बाज़ार ₹450.00") == pytest.approx(100.0)
    assert 0.0 < compute_chrf_pp("बाज़ार ₹450.00", "वाज़ार ₹450.00") < 100.0

    em = compute_field_em({"Total": "₹450.00", "Store": "बाबा किराना"}, {"Total": "₹450.00", "Store": "वाबा किराना"})
    assert em["matched"] == 1
    assert em["total"] == 2
    assert em["field_em"] == pytest.approx(0.5)

    agg = evaluate_predictions([
        ("कुल राशि ₹100", "कुल राशि ₹100"),
        ("बाज़ार 1kg", "वाज़ार वाज़ार वाज़ार वाज़ार"),
    ])
    assert agg["count"] == 2
    assert agg["exact_line_rate"] == pytest.approx(0.5)
    assert agg["repetition_loop_rate"] == pytest.approx(0.5)


def test_license_audit_and_synthetic_dataset_integrity() -> None:
    audit_path = REPO_ROOT / "reports" / "ocr_dataset_license_audit.json"
    assert audit_path.exists(), "Run scripts/marathon/audit_ocr_datasets.py first."
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    ids = {d["repo_id"] for d in audit["datasets"]}
    assert {
        "visionbhai/language",
        "ai4bharat/indicdlp",
        "hari31416/hindi-english-line-ocr",
        "sarvamai/indic-ocr-bench",
    }.issubset(ids)

    report_path = REPO_ROOT / "reports" / "ocr_synthetic_pilot_report.json"
    assert report_path.exists(), "Run scripts/marathon/generate_indian_docgraph_synthetic.py first."
    pilot = json.loads(report_path.read_text(encoding="utf-8"))
    assert pilot["total_documents"] == 1200
    assert pilot["split_counts"] == {"train": 960, "val": 120, "locked_eval": 120}
    assert pilot["split_leakage_check"]["strict_doc_level_disjoint"] is True
    assert pilot["quality_checks"]["docgraph_integrity_errors"] == 0
    assert pilot["quality_checks"]["blank_image_errors"] == 0
    assert pilot["font_verification"]["verified_zero_tofu"] is True

    # Spot-check manifests & image readability across all 3 splits.
    all_ids: dict[str, set[str]] = {}
    for split, expected_n in (("train", 960), ("val", 120), ("locked_eval", 120)):
        mpath = REPO_ROOT / "data" / "ocr_private_v1" / "manifests" / f"{split}.jsonl"
        assert mpath.exists()
        rows = [json.loads(line) for line in mpath.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(rows) == expected_n
        all_ids[split] = {r["doc_id"] for r in rows}
        for sample in rows[:3]:
            doc = DocGraphDocument.from_dict(sample["docgraph"])
            assert doc.validate_integrity() == []
            assert doc.trust_boundary == "UNTRUSTED_DATA"
            img_path = REPO_ROOT / sample["image_path"]
            assert img_path.exists()
            img = cv2.imread(str(img_path))
            assert img is not None and img.size > 0
            assert float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).std()) >= 8.0

    assert not (all_ids["train"] & all_ids["val"])
    assert not (all_ids["train"] & all_ids["locked_eval"])
    assert not (all_ids["val"] & all_ids["locked_eval"])


def test_kaggle_notebook_valid_json_and_compiles() -> None:
    nb_path = REPO_ROOT / "notebooks" / "ocr" / "baatcheet_docgraph_kaggle_v1.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) >= 5
    for idx, cell in enumerate(code_cells):
        src = "".join(cell.get("source", []))
        compile(src, f"{nb_path.name}#code_cell_{idx}", "exec")
