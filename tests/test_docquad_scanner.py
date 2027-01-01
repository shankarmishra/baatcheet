"""Unit tests for DocQuadNet-256 on-device scanner adapter."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from baatcheet_ocr.docquad_scanner import (
    DEFAULT_DOCQUAD_PATH,
    order_quad_points,
    warp_document_do_no_harm,
)


def test_order_quad_points_canonical_tl_tr_br_bl() -> None:
    raw = np.array([[300, 400], [10, 20], [290, 15], [12, 395]], dtype=np.float32)
    ordered = order_quad_points(raw)
    assert ordered[0].tolist() == [10, 20]
    assert ordered[1].tolist() == [290, 15]
    assert ordered[2].tolist() == [300, 400]
    assert ordered[3].tolist() == [12, 395]


def test_warp_missing_model_is_no_op(tmp_path: Path) -> None:
    img = np.full((240, 320, 3), 255, dtype=np.uint8)
    res = warp_document_do_no_harm(img, model_path=tmp_path / "missing.ort")
    assert res.applied is False
    assert res.reason == "model_missing"
    assert res.image.shape == img.shape


def test_docquadnet_real_model_tilted_card_smoke() -> None:
    if not DEFAULT_DOCQUAD_PATH.is_file():
        return
    # Synthetic dark desk with a white tilted paper sheet
    canvas = np.full((600, 800, 3), (45, 38, 32), dtype=np.uint8)
    poly = np.array([[180, 90], [640, 115], [610, 520], [130, 490]], dtype=np.int32)
    cv2.fillConvexPoly(canvas, poly, (245, 245, 242))
    cv2.putText(canvas, "GSTIN 09ABCDE1234F1Z5", (210, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (20, 20, 20), 2)
    cv2.putText(canvas, "TOTAL Rs 906.16", (220, 310), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2)
    res = warp_document_do_no_harm(canvas, model_path=DEFAULT_DOCQUAD_PATH)
    assert res.applied is True
    assert res.reason in {"docquadnet_warped", "contour_fallback_warped"}
    assert res.image.shape[0] >= 64 and res.image.shape[1] >= 64
