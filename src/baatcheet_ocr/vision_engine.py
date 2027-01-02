"""Unified Baatcheet Vision Engine (Stages A -> H, Offline-First Open-Source).

Modes:
  - `fast`: DocQuadNet-256 -> PP-OCRv5 Hybrid ONNX -> LayoutGraph -> Verifiers (~0.6s CPU)
  - `auto`: `fast`, escalating to `PaddleOCR-VL-1.8-GGUF` ONLY when Stage-4 flags
            gstin/math review, rupee-symbol suspect, low confidence, or tables
  - `deep`: Runs `fast` (for exact line bounding boxes) + `PaddleOCR-VL-1.8-GGUF`
            (for verbatim Devanagari/table/rupee precision) + Multi-Model Consensus Fusion

Strict Separation Invariant:
  - `verbatim_ocr` (raw engine output) is NEVER silently overwritten by AI explanations.
  - `assistant_answer` (if `question` supplied) is strictly separate with exact citations.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from PIL import Image

from baatcheet_ocr.contracts import BoundingBox, OcrLine, ScriptType
from baatcheet_ocr.fusion import fuse_fast_and_deep
from baatcheet_ocr.layout_graph import build_textract_style_graph
from baatcheet_ocr.paddle_vl_engine import PaddleOcrVl18Client, should_escalate_to_vl
from baatcheet_ocr.verifiers import VerificationReport, verify_receipt_and_fields
from baatcheet_ocr.vision_assistant import answer_document_question


def _ver_to_dict(ver_rep: VerificationReport) -> dict[str, Any]:
    math_check = next((c for c in ver_rep.checks if c.name == "Bill Math"), None)
    return {
        "gstin": ver_rep.extracted_kv.get("GSTIN"),
        "gstin_status": ver_rep.gstin_status,
        "math_status": ver_rep.math_status,
        "math_detail": (
            f"{math_check.raw_value} ({math_check.reason})"
            if math_check is not None
            else None
        ),
        "math_suggested": math_check.suggested_value if math_check is not None else None,
        "rupee_confusion_suspects": int(ver_rep.rupee_confusion_suspects),
        "extracted_kv": dict(ver_rep.extracted_kv),
        "suggestions": list(ver_rep.suggestions),
    }


def _extract_kv_pairs_with_bbox(lg: Any, page_w: int, page_h: int) -> list[dict[str, Any]]:
    """Map LayoutGraph KV pairs to real pixel bounding boxes from KV_V blocks."""
    val_boxes: dict[str, list[float]] = {}
    key_id_to_val_id: dict[str, str] = {}
    key_id_to_text: dict[str, str] = {}
    for blk in (getattr(lg, "blocks", None) or ()):
        if blk.get("BlockType") != "KEY_VALUE_SET":
            continue
        ents = blk.get("EntityTypes") or []
        geom = (blk.get("Geometry") or {}).get("BoundingBox") or {}
        px = [
            round(float(geom.get("left", 0.0)) * page_w, 1),
            round(float(geom.get("top", 0.0)) * page_h, 1),
            round((float(geom.get("left", 0.0)) + float(geom.get("width", 0.0))) * page_w, 1),
            round((float(geom.get("top", 0.0)) + float(geom.get("height", 0.0))) * page_h, 1),
        ]
        if "VALUE" in ents:
            val_boxes[str(blk.get("Id"))] = px
        elif "KEY" in ents:
            kid = str(blk.get("Id"))
            key_id_to_text[kid] = str(blk.get("Text") or "").strip().lower()
            for rel in (blk.get("Relationships") or []):
                if rel.get("Type") == "VALUE" and rel.get("Ids"):
                    key_id_to_val_id[kid] = str(rel["Ids"][0])

    text_to_box: dict[str, list[float]] = {}
    for kid, ktxt in key_id_to_text.items():
        vid = key_id_to_val_id.get(kid)
        if vid and vid in val_boxes and ktxt not in text_to_box:
            text_to_box[ktxt] = val_boxes[vid]

    out: list[dict[str, Any]] = []
    for kv in (getattr(lg, "kv_pairs", None) or []):
        if isinstance(kv, (tuple, list)) and len(kv) >= 3:
            k, v, c = str(kv[0]), str(kv[1]), float(kv[2])
        elif isinstance(kv, dict):
            k, v, c = str(kv.get("key", "")), str(kv.get("value", "")), float(kv.get("confidence", 1.0))
        else:
            k, v, c = str(getattr(kv, "key", "")), str(getattr(kv, "value", "")), float(getattr(kv, "confidence", 1.0))
        out.append(
            {
                "key": k,
                "value": v,
                "confidence": round(c, 4),
                "page": 1,
                "bbox": text_to_box.get(k.strip().lower(), [0.0, 0.0, 0.0, 0.0]),
            }
        )
    return out


def _coerce_script(val: Any) -> ScriptType:
    if isinstance(val, ScriptType):
        return val
    s = str(val or "").strip().lower()
    for st in ScriptType:
        if st.value.lower() == s:
            return st
    return ScriptType.UNKNOWN


def run_vision_pipeline(
    image_path: Path,
    *,
    mode: str = "auto",
    question: str = "",
    fast_engine: Any | None = None,
    vl_client: PaddleOcrVl18Client | None = None,
) -> dict[str, Any]:
    """Run the modular Vision Engine on a local image file, returning DocumentGraph v2."""
    t_start = time.perf_counter()
    eff_mode = (mode or "auto").strip().lower()
    if eff_mode not in ("fast", "auto", "deep"):
        eff_mode = "auto"

    with Image.open(image_path) as im:
        page_w, page_h = im.size

    # Stage 1-3: Fast OCR (DocQuadNet + PP-OCRv5 Hybrid ONNX)
    import hashlib
    import numpy as np
    from baatcheet_ocr.contracts import PreparedOcrInput

    if fast_engine is None:
        from baatcheet_ocr.engines import PpOcrV5HybridOnnxEngine

        fast_engine = PpOcrV5HybridOnnxEngine(auto_docquad=True)

    img_bytes = image_path.read_bytes()
    with Image.open(image_path) as im_rgb:
        arr = np.asarray(im_rgb.convert("RGB"), dtype=np.uint8)
    prepared = PreparedOcrInput(
        image_array=arr,
        width=int(arr.shape[1]),
        height=int(arr.shape[0]),
        channels=3,
        preprocessing_id="original",
        source_sha256=hashlib.sha256(img_bytes).hexdigest(),
    )
    fast_res = fast_engine.recognize(prepared)
    ocr_lines = list(getattr(fast_res, "lines", []) or [])
    raw_lines: list[dict[str, Any]] = []
    confs: list[float] = []
    for idx, ln in enumerate(ocr_lines):
        raw_bb = getattr(ln, "bounding_box", None) or getattr(ln, "bbox", None)
        if raw_bb is not None and hasattr(raw_bb, "x1"):
            bb = [float(raw_bb.x1), float(raw_bb.y1), float(raw_bb.x2), float(raw_bb.y2)]
        elif isinstance(raw_bb, (list, tuple)):
            bb = [float(v) for v in raw_bb]
        else:
            bb = [0.0, 0.0, 0.0, 0.0]
        c = float(
            getattr(ln, "engine_confidence", None)
            if getattr(ln, "engine_confidence", None) is not None
            else getattr(ln, "confidence", 0.0) or 0.0
        )
        confs.append(c)
        raw_lines.append(
            {
                "line_id": f"L1_{idx + 1}",
                "page": 1,
                "bbox": bb,
                "text": str(getattr(ln, "text", "") or "").strip(),
                "confidence": c,
                "script": getattr(ln, "script", "unknown"),
            }
        )
    verbatim_fast = "\n".join(ln["text"] for ln in raw_lines)
    avg_conf = round(sum(confs) / len(confs), 4) if confs else 0.0

    # Stage 4: Textract-style LayoutGraph (KV pairs, tables, reading order) on fast lines
    lg_fast = build_textract_style_graph(ocr_lines, page_width=int(page_w), page_height=int(page_h))
    kv_pairs_fast = _extract_kv_pairs_with_bbox(lg_fast, int(page_w), int(page_h))
    tables_count_fast = int(getattr(lg_fast, "table_count", 0) or 0)
    ordered_text = str(getattr(lg_fast, "ordered_text", verbatim_fast) or verbatim_fast)

    # Stage 5: Deterministic Domain Verifiers (fast baseline)
    ver_fast = _ver_to_dict(verify_receipt_and_fields(verbatim_fast))

    # Stage 6: Intelligent Escalation to Deep Document Vision OCR (`PaddleOCR-VL-1.8-GGUF`)
    client = vl_client or PaddleOcrVl18Client()
    esc_needed, esc_reasons = should_escalate_to_vl(
        {"verifiers": ver_fast, "avg_confidence": avg_conf, "tables_count": tables_count_fast}
    )
    want_deep = eff_mode == "deep" or (eff_mode == "auto" and esc_needed)
    deep_text: str | None = None
    deep_meta: dict[str, Any] = {"invoked": False, "reasons": esc_reasons, "available": False}
    if want_deep:
        avail = client.is_available()
        deep_meta["available"] = avail
        if avail:
            vl_res = client.recognize_file(image_path, prompt="OCR:")
            deep_text = vl_res["text"]
            deep_meta.update(
                {
                    "invoked": True,
                    "latency_s": vl_res["latency_s"],
                    "rupee_count": vl_res["rupee_count"],
                    "model": vl_res["model"],
                }
            )
        else:
            deep_meta["skip_reason"] = "vl_server_offline"

    # Stage 7: Multi-Model Consensus Fusion (preserves verbatim originals & provenance!)
    fusion = fuse_fast_and_deep(raw_lines, deep_text)

    # Rebuild LayoutGraph + Verifiers on the FUSED lines (keeping exact original bboxes)
    # so downstream KV pairs, bill math, and grounded Vision Assistant citations reflect
    # fused ₹/Devanagari upgrades while `verbatim_ocr` and `verifiers_fast` stay untouched.
    if deep_text:
        fused_ocr_lines: list[OcrLine] = []
        for idx, fl in enumerate(fusion["lines"]):
            bb_vals = fl.get("bbox") or [0.0, 0.0, 0.0, 0.0]
            try:
                bb_obj: BoundingBox | None = BoundingBox(
                    x1=float(bb_vals[0]),
                    y1=float(bb_vals[1]),
                    x2=max(float(bb_vals[0]), float(bb_vals[2])),
                    y2=max(float(bb_vals[1]), float(bb_vals[3])),
                )
            except (TypeError, ValueError, IndexError):
                bb_obj = None
            raw_script = raw_lines[idx]["script"] if idx < len(raw_lines) else ScriptType.UNKNOWN
            fused_ocr_lines.append(
                OcrLine(
                    text=str(fl.get("selected_text") or ""),
                    bounding_box=bb_obj,
                    script=_coerce_script(raw_script),
                    engine_confidence=float(fl.get("raw_confidence") or 0.0),
                    reading_order=idx,
                )
            )
        lg_active = build_textract_style_graph(fused_ocr_lines, page_width=int(page_w), page_height=int(page_h))
        kv_pairs = _extract_kv_pairs_with_bbox(lg_active, int(page_w), int(page_h))
        tables_count = int(getattr(lg_active, "table_count", 0) or 0)
        ordered_fused_text = str(getattr(lg_active, "ordered_text", fusion["fused_text"]) or fusion["fused_text"])
        ver_dict = _ver_to_dict(verify_receipt_and_fields(ordered_fused_text))
    else:
        kv_pairs = kv_pairs_fast
        tables_count = tables_count_fast
        ordered_fused_text = ordered_text
        ver_dict = ver_fast

    doc_graph: dict[str, Any] = {
        "schema": "baatcheet.document_graph.v2",
        "mode_requested": eff_mode,
        "source_image": str(image_path.name),
        "page_size": {"width": page_w, "height": page_h},
        "verbatim_ocr": {
            "fast_ppocrv5": verbatim_fast,
            "deep_paddleocr_vl_18": deep_text,
            "ordered_fast_text": ordered_text,
            "ordered_fused_text": ordered_fused_text,
        },
        "fused_output": fusion,
        "lines": fusion["lines"],
        "kv_pairs": kv_pairs,
        "tables_count": tables_count,
        "avg_confidence": avg_conf,
        "verifiers": ver_dict,
        "verifiers_fast": ver_fast,
        "deep_escalation": deep_meta,
        "total_latency_s": round(time.perf_counter() - t_start, 3),
    }

    # Stage 8: Optional Grounded Vision Assistant (STRICTLY separate from verbatim OCR!)
    if question.strip():
        doc_graph["assistant_answer"] = answer_document_question(question, doc_graph)

    return doc_graph
