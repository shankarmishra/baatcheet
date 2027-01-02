"""Real 24-doc `locked_eval` benchmark for Textract-style Stage 4+5 `layout_graph.py`.

Measures on exact 24 unseen Indian docs (`data/ocr_private_v1/manifests/locked_eval.jsonl`):
  - Reading-order Character & Word accuracy (BEFORE raw detector order vs AFTER row-clustered order)
  - Structured KEY_VALUE_SET + TABLE/CELL extraction counts
  - Zero-regression bill verification (`GSTIN`, `Bill Math`, `₹->7/2` suspects)
  - Pure geometric CPU graph latency (ms/doc)
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "ocr"))

from baatcheet_ocr.contracts import PreparedOcrInput
from baatcheet_ocr.engines import PpOcrV5HybridOnnxEngine
from baatcheet_ocr.layout_graph import build_textract_style_graph
from baatcheet_ocr.verifiers import verify_receipt_and_fields
from benchmark_ppocrv5_hybrid import _cer, _stratified_sample, _wer

MANIFEST = REPO_ROOT / "data" / "ocr_private_v1" / "manifests" / "locked_eval.jsonl"
OUT_JSON = REPO_ROOT / "reports" / "ocr_layout_graph_benchmark.json"


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    all_rows = [json.loads(l) for l in MANIFEST.read_text(encoding="utf-8").splitlines() if l.strip()]
    sample = _stratified_sample(all_rows, 24)
    eng = PpOcrV5HybridOnnxEngine(auto_docquad=True)
    assert eng.is_available(), "PP-OCRv5 Hybrid ONNX missing!"

    raw_cers, ord_cers = [], []
    raw_wers, ord_wers = [], []
    graph_ms_list = []
    tot_kv = 0
    tot_tables = 0
    gst_pass = gst_review = 0
    math_pass = math_review = rupee_suspects = 0
    per_doc = []
    by_cat: dict[str, list[dict]] = defaultdict(list)

    for rec in sample:
        img_p = REPO_ROOT / rec["image_path"]
        img = cv2.imread(str(img_p))
        h, w = img.shape[:2]
        ref = str(rec.get("raw_text") or "")
        inp = PreparedOcrInput(
            image_array=img,
            width=w,
            height=h,
            channels=3 if img.ndim == 3 else 1,
            preprocessing_id="docquad",
            source_sha256="bench",
            requested_languages=("hi", "en"),
        )
        res = eng.recognize(inp)
        t0 = time.perf_counter()
        g = build_textract_style_graph(res.lines, page_width=w, page_height=h)
        gms = (time.perf_counter() - t0) * 1000.0
        ver = verify_receipt_and_fields(g.ordered_text or res.raw_text)

        rc, oc = _cer(ref, res.raw_text), _cer(ref, g.ordered_text)
        rw, ow = _wer(ref, res.raw_text), _wer(ref, g.ordered_text)
        raw_cers.append(rc)
        ord_cers.append(oc)
        raw_wers.append(rw)
        ord_wers.append(ow)
        graph_ms_list.append(gms)
        tot_kv += len(g.kv_pairs)
        tot_tables += g.table_count

        if ver.gstin_status == "pass":
            gst_pass += 1
        elif ver.gstin_status == "review":
            gst_review += 1
        if ver.math_status == "pass":
            math_pass += 1
        elif ver.math_status == "review":
            math_review += 1
        rupee_suspects += ver.rupee_confusion_suspects

        row = {
            "doc_id": rec["doc_id"],
            "category": rec["category"],
            "raw_char_acc": round(max(0.0, 1.0 - rc) * 100.0, 2),
            "ordered_char_acc": round(max(0.0, 1.0 - oc) * 100.0, 2),
            "raw_word_acc": round(max(0.0, 1.0 - rw) * 100.0, 2),
            "ordered_word_acc": round(max(0.0, 1.0 - ow) * 100.0, 2),
            "rows": len(g.rows),
            "kv_pairs": len(g.kv_pairs),
            "tables": g.table_count,
            "graph_ms": round(gms, 2),
            "gstin": ver.gstin_status,
            "math": ver.math_status,
            "rupee_suspects": ver.rupee_confusion_suspects,
        }
        per_doc.append(row)
        by_cat[rec["category"]].append(row)

    def _avg(vals: list[float]) -> float:
        return round(sum(vals) / max(1, len(vals)), 2)

    summary = {
        "docs": len(per_doc),
        "before_raw_char_pct": round(max(0.0, 1.0 - sum(raw_cers) / len(raw_cers)) * 100.0, 2),
        "after_ordered_char_pct": round(max(0.0, 1.0 - sum(ord_cers) / len(ord_cers)) * 100.0, 2),
        "before_raw_word_pct": round(max(0.0, 1.0 - sum(raw_wers) / len(raw_wers)) * 100.0, 2),
        "after_ordered_word_pct": round(max(0.0, 1.0 - sum(ord_wers) / len(ord_wers)) * 100.0, 2),
        "total_kv_pairs_extracted": tot_kv,
        "avg_kv_per_doc": round(tot_kv / max(1, len(per_doc)), 2),
        "total_tables_detected": tot_tables,
        "avg_graph_ms": _avg(graph_ms_list),
        "gstin_pass": gst_pass,
        "gstin_review": gst_review,
        "math_pass": math_pass,
        "math_review": math_review,
        "rupee_confusion_suspects": rupee_suspects,
        "by_category": {
            cat: {
                "docs": len(items),
                "raw_char_pct": _avg([x["raw_char_acc"] for x in items]),
                "ordered_char_pct": _avg([x["ordered_char_acc"] for x in items]),
                "raw_word_pct": _avg([x["raw_word_acc"] for x in items]),
                "ordered_word_pct": _avg([x["ordered_word_acc"] for x in items]),
                "kv_pairs": sum(x["kv_pairs"] for x in items),
                "tables": sum(x["tables"] for x in items),
            }
            for cat, items in sorted(by_cat.items())
        },
        "per_doc": per_doc,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_doc"}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
