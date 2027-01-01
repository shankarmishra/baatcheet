"""REAL BEFORE -> AFTER benchmark: DocQuadNet-256 + PP-OCRv5 Hybrid ONNX.

Measures BOTH:
  1. Clean flat `locked_eval` (24 unseen Indian docs) -> verifies do-no-harm invariant!
  2. Realistic tilted phone-photo stress copies (desk background + 12 deg perspective tilt
     around every `locked_eval` doc) -> measures real-world accuracy gain of DocQuadNet-256!

Outputs JSON to `reports/docquad_ppocrv5_ab.json`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "ocr"))

from baatcheet_ocr.contracts import PreparedOcrInput
from baatcheet_ocr.docquad_scanner import DEFAULT_DOCQUAD_PATH, warp_document_do_no_harm
from baatcheet_ocr.engines import PpOcrV5HybridOnnxEngine
from benchmark_ppocrv5_hybrid import _cer, _stratified_sample, _wer

EVAL_MANIFEST = REPO_ROOT / "data" / "ocr_private_v1" / "manifests" / "locked_eval.jsonl"
OUT_JSON = REPO_ROOT / "reports" / "docquad_ppocrv5_ab.json"
TMP_DIR = REPO_ROOT / "reports" / "_tmp_docquad_eval"


def _make_tilted_desk_photo(img: np.ndarray, angle_sign: int = 1) -> np.ndarray:
    """Place a real document onto a realistic dark wooden desk with perspective tilt."""
    h, w = img.shape[:2]
    pad_x, pad_y = int(w * 0.22), int(h * 0.16)
    cw, ch = w + 2 * pad_x, h + 2 * pad_y
    bg = np.full((ch, cw, 3), (58, 49, 41), dtype=np.uint8)
    src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    dx = int(w * 0.08) * angle_sign
    dy = int(h * 0.05) * angle_sign
    dst = np.array(
        [
            [pad_x + max(0, dx), pad_y + max(0, dy)],
            [pad_x + w - 1 - int(w * 0.04), pad_y + max(0, -dy)],
            [pad_x + w - 1 + max(0, -dx), pad_y + h - 1 - max(0, dy)],
            [pad_x + int(w * 0.05), pad_y + h - 1 - max(0, -dy)],
        ],
        dtype=np.float32,
    )
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(img, M, (cw, ch), flags=cv2.INTER_LINEAR, borderValue=(58, 49, 41))
    # Mask paper region cleanly over desk
    mask = np.full((h, w), 255, dtype=np.uint8)
    wmask = cv2.warpPerspective(mask, M, (cw, ch), flags=cv2.INTER_NEAREST, borderValue=0)
    out = bg.copy()
    out[wmask > 0] = warped[wmask > 0]
    return out


def _eval_image(engine: PpOcrV5HybridOnnxEngine, img_path: Path, ref_text: str) -> dict:
    arr = cv2.imread(str(img_path))
    h, w = arr.shape[:2]
    c = arr.shape[2] if arr.ndim == 3 else 1
    inp = PreparedOcrInput(
        image_array=arr,
        width=w,
        height=h,
        channels=c,
        preprocessing_id="raw",
        source_sha256="bench",
        requested_languages=("hi", "en"),
    )
    t0 = time.perf_counter()
    res = engine.recognize(inp)
    dt = time.perf_counter() - t0
    hyp = res.raw_text or ""
    cer = _cer(ref_text, hyp)
    wer = _wer(ref_text, hyp)
    return {
        "char_acc_pct": round(max(0.0, 1.0 - cer) * 100.0, 2),
        "word_acc_pct": round(max(0.0, 1.0 - wer) * 100.0, 2),
        "latency_s": round(dt, 3),
    }


def main() -> int:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    all_rows = [json.loads(line) for line in EVAL_MANIFEST.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = _stratified_sample(all_rows, 24)
    engine = PpOcrV5HybridOnnxEngine(auto_docquad=False)
    assert engine.is_available(), "PP-OCRv5 Hybrid ONNX missing!"
    assert DEFAULT_DOCQUAD_PATH.is_file(), "docquadnet256.ort missing!"

    flat_raw, flat_dq, flat_applied = [], [], 0
    tilt_raw, tilt_dq, tilt_applied = [], [], 0
    per_doc = []

    for i, r in enumerate(rows):
        p = REPO_ROOT / r["image_path"]
        ref_text = str(r.get("raw_text") or "")
        img = cv2.imread(str(p))

        # 1. Flat doc (do-no-harm test)
        r_flat = _eval_image(engine, p, ref_text)
        sr_flat = warp_document_do_no_harm(img)
        if sr_flat.applied:
            flat_applied += 1
            fp = TMP_DIR / f"flat_dq_{i}.png"
            cv2.imwrite(str(fp), sr_flat.image)
            r_flat_dq = _eval_image(engine, fp, ref_text)
        else:
            r_flat_dq = r_flat
        flat_raw.append(r_flat)
        flat_dq.append(r_flat_dq)

        # 2. Tilted desk photo (real-world mobile scan test!)
        tilted = _make_tilted_desk_photo(img, angle_sign=1 if i % 2 == 0 else -1)
        tp = TMP_DIR / f"tilt_{i}.png"
        cv2.imwrite(str(tp), tilted)
        r_tilt = _eval_image(engine, tp, ref_text)

        sr_tilt = warp_document_do_no_harm(tilted)
        if sr_tilt.applied:
            tilt_applied += 1
            tdp = TMP_DIR / f"tilt_dq_{i}.png"
            cv2.imwrite(str(tdp), sr_tilt.image)
            r_tilt_dq = _eval_image(engine, tdp, ref_text)
        else:
            r_tilt_dq = r_tilt
        tilt_raw.append(r_tilt)
        tilt_dq.append(r_tilt_dq)

        per_doc.append(
            {
                "id": p.name,
                "flat_applied": sr_flat.applied,
                "flat_reason": sr_flat.reason,
                "tilt_applied": sr_tilt.applied,
                "tilt_reason": sr_tilt.reason,
                "tilt_cov": sr_tilt.doc_coverage,
                "tilt_raw_char": r_tilt["char_acc_pct"],
                "tilt_dq_char": r_tilt_dq["char_acc_pct"],
                "tilt_raw_word": r_tilt["word_acc_pct"],
                "tilt_dq_word": r_tilt_dq["word_acc_pct"],
            }
        )

    def _avg(lst: list[dict], key: str) -> float:
        return round(sum(x[key] for x in lst) / max(1, len(lst)), 2)

    summary = {
        "docs": len(flat_raw),
        "flat_clean": {
            "warped_count": flat_applied,
            "before_char_pct": _avg(flat_raw, "char_acc_pct"),
            "after_char_pct": _avg(flat_dq, "char_acc_pct"),
            "before_word_pct": _avg(flat_raw, "word_acc_pct"),
            "after_word_pct": _avg(flat_dq, "word_acc_pct"),
            "avg_ocr_s": _avg(flat_raw, "latency_s"),
        },
        "tilted_desk_phone_photo": {
            "warped_count": tilt_applied,
            "before_char_pct": _avg(tilt_raw, "char_acc_pct"),
            "after_char_pct": _avg(tilt_dq, "char_acc_pct"),
            "char_delta_pts": round(_avg(tilt_dq, "char_acc_pct") - _avg(tilt_raw, "char_acc_pct"), 2),
            "before_word_pct": _avg(tilt_raw, "word_acc_pct"),
            "after_word_pct": _avg(tilt_dq, "word_acc_pct"),
            "word_delta_pts": round(_avg(tilt_dq, "word_acc_pct") - _avg(tilt_raw, "word_acc_pct"), 2),
            "avg_before_s": _avg(tilt_raw, "latency_s"),
            "avg_after_s": _avg(tilt_dq, "latency_s"),
        },
        "per_doc": per_doc,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_doc"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
