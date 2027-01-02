"""Reproducible Stage 2/3/6 Benchmark Suite for Baatcheet Vision Engine v2.

Runs apples-to-apples comparisons on the EXACT SAME 24 locked_eval documents
(8 kirana_gst_receipt + 8 form_kv_table + 8 devanagari_stress):
  1. PP-OCRv5_mobile_det (4.60 MB) + PP-OCRv5 Hybrid Recs (baseline)
  2. PP-OCRv6_tiny_det (1.70 MB, default RapidOCR thresholds) + PP-OCRv5 Hybrid Recs
  3. PP-OCRv6_tiny_det (1.70 MB, official inference.yml thresholds) + PP-OCRv5 Hybrid Recs
  4. (Optional) PaddleOCR-VL-1.8-GGUF (0.9B, live :8118) + Multi-Model Fusion v2

Reports BOTH:
  - Raw whitespace-normalized CharAcc / WordAcc
  - Format-normalized (collapses `₹ 20.00`->`₹20.00`, `1,202.00`->`1202.00`, pipes/tabs/spaces)
  - Exact ₹ symbol recall, GSTIN pass rate, and Bill Math pass rate (before vs after fusion!)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from baatcheet_ocr.contracts import PreparedOcrInput
from baatcheet_ocr.engines import PpOcrV5HybridOnnxEngine
from baatcheet_ocr.fusion import fuse_fast_and_deep
from baatcheet_ocr.paddle_vl_engine import PaddleOcrVl18Client
from baatcheet_ocr.verifiers import verify_receipt_and_fields


def _lev(a: str, b: str) -> int:
    if len(a) > len(b):
        a, b = b, a
    prev = list(range(len(a) + 1))
    for i, cb in enumerate(b, 1):
        curr = [i]
        for j, ca in enumerate(a, 1):
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (0 if ca == cb else 1)))
        prev = curr
    return prev[-1]


def _lev_list(a: list[str], b: list[str]) -> int:
    if len(a) > len(b):
        a, b = b, a
    prev = list(range(len(a) + 1))
    for i, cb in enumerate(b, 1):
        curr = [i]
        for j, ca in enumerate(a, 1):
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (0 if ca == cb else 1)))
        prev = curr
    return prev[-1]


def norm_raw(s: str) -> str:
    return re.sub(r"\s+", " ", str(s or "")).strip()


def norm_layout(s: str) -> str:
    t = str(s or "")
    t = t.replace("|", " ").replace("\t", " ")
    t = re.sub(r"₹\s+(\d)", r"₹\1", t)
    t = re.sub(r"(\d),(\d{3})", r"\1\2", t)
    t = re.sub(r"\s*[:：]\s*", ": ", t)
    t = re.sub(r"\s*/\s*", "/", t)
    t = re.sub(r"\s*,\s*", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def score_pair(ref: str, hyp: str) -> dict[str, float]:
    rr, hh = norm_raw(ref), norm_raw(hyp)
    rc = 100.0 * max(0.0, 1.0 - _lev(rr, hh) / max(1, len(rr)))
    rw_l, hw_l = rr.split(), hh.split()
    rw = 100.0 * max(0.0, 1.0 - _lev_list(rw_l, hw_l) / max(1, len(rw_l)))

    lr, lh = norm_layout(ref), norm_layout(hyp)
    lc = 100.0 * max(0.0, 1.0 - _lev(lr, lh) / max(1, len(lr)))
    lr_l, lh_l = lr.split(), lh.split()
    lw = 100.0 * max(0.0, 1.0 - _lev_list(lr_l, lh_l) / max(1, len(lr_l)))

    return {
        "raw_char_pct": round(rc, 2),
        "raw_word_pct": round(rw, 2),
        "layout_char_pct": round(lc, 2),
        "layout_word_pct": round(lw, 2),
    }


def load_24_locked() -> list[dict]:
    man = ROOT / "data" / "ocr_private_v1" / "manifests" / "locked_eval.jsonl"
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for ln in man.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        d = json.loads(ln)
        cat = d.get("category", "unknown")
        if len(by_cat[cat]) < 8:
            by_cat[cat].append(d)
    docs: list[dict] = []
    for cat in ("kirana_gst_receipt", "form_kv_table", "devanagari_stress"):
        docs.extend(by_cat.get(cat, []))
    return docs


def resolve_img(d: dict) -> Path:
    p = Path(d.get("image_path", ""))
    if p.exists():
        return p
    return ROOT / "data" / "ocr_private_v1" / "images" / "locked_eval" / p.name


def make_prepared(img_path: Path) -> PreparedOcrInput:
    raw = img_path.read_bytes()
    with Image.open(img_path) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
    return PreparedOcrInput(
        image_array=arr,
        width=int(arr.shape[1]),
        height=int(arr.shape[0]),
        channels=3,
        preprocessing_id="original",
        source_sha256=hashlib.sha256(raw).hexdigest(),
    )


def summarize(rows: list[dict], key_prefix: str) -> dict:
    def _avg(vals: list[float]) -> float:
        return round(sum(vals) / len(vals), 2) if vals else 0.0

    out: dict = {
        "overall": {
            "n": len(rows),
            "raw_char_pct": _avg([r[f"{key_prefix}_raw_char_pct"] for r in rows]),
            "raw_word_pct": _avg([r[f"{key_prefix}_raw_word_pct"] for r in rows]),
            "layout_char_pct": _avg([r[f"{key_prefix}_layout_char_pct"] for r in rows]),
            "layout_word_pct": _avg([r[f"{key_prefix}_layout_word_pct"] for r in rows]),
            "rupee_hit": sum(r[f"{key_prefix}_rupee"] for r in rows),
            "rupee_ref": sum(r["rupee_ref"] for r in rows),
            "avg_ms": _avg([r[f"{key_prefix}_ms"] for r in rows]),
            "gstin_pass": sum(1 for r in rows if r.get(f"{key_prefix}_gstin") == "pass"),
            "math_pass": sum(1 for r in rows if r.get(f"{key_prefix}_math") == "pass"),
        },
        "by_category": {},
    }
    cats = sorted({r["category"] for r in rows})
    for c in cats:
        sub = [r for r in rows if r["category"] == c]
        out["by_category"][c] = {
            "n": len(sub),
            "raw_char_pct": _avg([r[f"{key_prefix}_raw_char_pct"] for r in sub]),
            "raw_word_pct": _avg([r[f"{key_prefix}_raw_word_pct"] for r in sub]),
            "layout_char_pct": _avg([r[f"{key_prefix}_layout_char_pct"] for r in sub]),
            "layout_word_pct": _avg([r[f"{key_prefix}_layout_word_pct"] for r in sub]),
            "rupee_hit": sum(r[f"{key_prefix}_rupee"] for r in sub),
            "rupee_ref": sum(r["rupee_ref"] for r in sub),
            "avg_ms": _avg([r[f"{key_prefix}_ms"] for r in sub]),
            "gstin_pass": sum(1 for r in sub if r.get(f"{key_prefix}_gstin") == "pass"),
            "math_pass": sum(1 for r in sub if r.get(f"{key_prefix}_math") == "pass"),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--det-ab-only", action="store_true")
    args = ap.parse_args()

    docs = load_24_locked()
    v6_det = ROOT / "models" / "ocr" / "pp_ocrv6_tiny_det" / "inference.onnx"
    configs = {
        "v5_det": PpOcrV5HybridOnnxEngine(auto_docquad=True),
        "v6_det_def": PpOcrV5HybridOnnxEngine(auto_docquad=True, det_model_path=v6_det),
        "v6_det_yml": PpOcrV5HybridOnnxEngine(
            auto_docquad=True,
            det_model_path=v6_det,
            det_params={"Det.thresh": 0.2, "Det.box_thresh": 0.4, "Det.unclip_ratio": 1.4},
        ),
    }

    client = None if args.det_ab_only else PaddleOcrVl18Client()
    use_vl = bool(client and client.is_available())
    print(f"Loaded {len(docs)} locked_eval docs | det_ab_only={args.det_ab_only} | vl_live={use_vl}")

    rows: list[dict] = []
    for idx, d in enumerate(docs, 1):
        img_p = resolve_img(d)
        ref = str(d.get("raw_text") or d.get("ground_truth_text") or d.get("text") or "")
        prep = make_prepared(img_p)
        row: dict = {
            "doc_id": d.get("doc_id") or img_p.stem,
            "category": d.get("category", "unknown"),
            "rupee_ref": ref.count("₹"),
        }
        v5_raw_lines: list[dict] = []
        v6_raw_lines: list[dict] = []
        for name, eng in configs.items():
            t0 = time.perf_counter()
            res = eng.recognize(prep)
            ms = round((time.perf_counter() - t0) * 1000.0, 1)
            txt = str(res.raw_text or "")
            sc = score_pair(ref, txt)
            vr = verify_receipt_and_fields(txt)
            row[f"{name}_ms"] = ms
            row[f"{name}_lines"] = len(res.lines)
            row[f"{name}_rupee"] = txt.count("₹")
            row[f"{name}_gstin"] = vr.gstin_status
            row[f"{name}_math"] = vr.math_status
            for k, v in sc.items():
                row[f"{name}_{k}"] = v
            if name in ("v5_det", "v6_det_yml"):
                target_list = v5_raw_lines if name == "v5_det" else v6_raw_lines
                for li, ln in enumerate(res.lines):
                    bb = ln.bounding_box
                    target_list.append(
                        {
                            "line_id": f"L1_{li + 1}",
                            "text": str(ln.text or ""),
                            "bbox": [float(bb.x1), float(bb.y1), float(bb.x2), float(bb.y2)] if bb else [0, 0, 0, 0],
                            "confidence": float(ln.engine_confidence or 0.0),
                        }
                    )

        if use_vl and client is not None:
            vl_res = client.recognize_file(img_p, prompt="OCR:")
            vl_txt = str(vl_res["text"] or "")
            sc_vl = score_pair(ref, vl_txt)
            vr_vl = verify_receipt_and_fields(vl_txt)
            row["vl18_ms"] = round(float(vl_res["latency_s"]) * 1000.0, 1)
            row["vl18_rupee"] = vl_txt.count("₹")
            row["vl18_gstin"] = vr_vl.gstin_status
            row["vl18_math"] = vr_vl.math_status
            for k, v in sc_vl.items():
                row[f"vl18_{k}"] = v

            for f_tag, flines, f_ms_key in (
                ("fused", v5_raw_lines, "v5_det_ms"),
                ("fused_v6", v6_raw_lines, "v6_det_yml_ms"),
            ):
                fus = fuse_fast_and_deep(flines, vl_txt)
                ftxt = str(fus["fused_text"] or "")
                sc_f = score_pair(ref, ftxt)
                vr_f = verify_receipt_and_fields(ftxt)
                row[f"{f_tag}_ms"] = round(row[f_ms_key] + row["vl18_ms"], 1)
                row[f"{f_tag}_rupee"] = ftxt.count("₹")
                row[f"{f_tag}_gstin"] = vr_f.gstin_status
                row[f"{f_tag}_math"] = vr_f.math_status
                row[f"{f_tag}_consensus_pct"] = fus["consensus_pct"]
                row[f"{f_tag}_upgraded"] = fus["upgraded_from_deep"]
                row[f"{f_tag}_needs_review"] = fus["needs_review_lines"]
                row[f"{f_tag}_translit_blocked"] = fus["transliteration_blocked"]
                for k, v in sc_f.items():
                    row[f"{f_tag}_{k}"] = v

        rows.append(row)
        print(
            f"[{idx:02d}/{len(docs)}] {row['doc_id']} ({row['category'][:4]}): "
            f"v5={row['v5_det_layout_word_pct']:5.1f}%/{row['v5_det_ms']:.0f}ms "
            f"v6yml={row['v6_det_yml_layout_word_pct']:5.1f}%/{row['v6_det_yml_ms']:.0f}ms"
            + (
                f" | vl={row['vl18_layout_word_pct']:5.1f}% "
                f"fus_v5={row['fused_layout_word_pct']:5.1f}% "
                f"fus_v6={row['fused_v6_layout_word_pct']:5.1f}%"
                if use_vl
                else ""
            ),
            flush=True,
        )

    keys = list(configs.keys()) + (["vl18", "fused", "fused_v6"] if use_vl else [])
    report = {
        "schema": "baatcheet.vision_v2_benchmark_suite.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "docs_tested": len(rows),
        "vl_live": use_vl,
        "detector_sizes_mb": {
            "ppocrv5_mobile_det": round((ROOT / "models/ocr/pp_ocrv5_deva/ppocrv5_mobile_det.onnx").stat().st_size / 1e6, 2),
            "ppocrv6_tiny_det": round(v6_det.stat().st_size / 1e6, 2),
        },
        "summary": {k: summarize(rows, k) for k in keys},
        "per_doc": rows,
    }
    out_name = "ocr_ppocrv6_tiny_det_ab.json" if args.det_ab_only else "vision_v2_full24_benchmark.json"
    out_path = ROOT / "reports" / out_name
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSAVED: {out_path}")
    print(json.dumps({k: report["summary"][k]["overall"] for k in keys}, indent=2))


if __name__ == "__main__":
    main()
