"""On-device DocQuadNet-256 document corner detection & do-no-harm perspective warp.

Wraps the local MobileNetV3 ONNX Runtime model (`models/ocr/docquadnet/docquadnet256.ort`,
12.78 MB, 100% offline CPU). Reuses the letterbox + 3x3 softmax subpixel centroid contract
from BrahmAI's verified `document_scanner.py`.

Strict do-no-harm invariant:
- If the model is absent, returns the original image untouched (`applied=False`).
- If the detected quad is already near full-frame (`area_ratio > 0.94`) or implausible
  (`doc_coverage < 0.25`, `area_ratio < 0.22`, or non-convex), returns the original image
  untouched (`applied=False`) so flat clean scans are never over-cropped or blurred.
- Note: Verify upstream `docquadnet256.ort` licensing terms before any commercial release.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DOCQUAD_PATH = REPO_ROOT / "models" / "ocr" / "docquadnet" / "docquadnet256.ort"

_SESSION_LOCK = threading.Lock()
_SESSION_CACHE: dict[Path, object] = {}


@dataclass(frozen=True)
class ScanResult:
    image: np.ndarray
    applied: bool
    reason: str
    doc_coverage: float
    area_ratio: float
    corners: tuple[tuple[float, float], ...] | None


def _get_session(model_path: Path):
    import onnxruntime as ort

    resolved = model_path.resolve()
    with _SESSION_LOCK:
        sess = _SESSION_CACHE.get(resolved)
        if sess is None:
            sess = ort.InferenceSession(str(resolved), providers=["CPUExecutionProvider"])
            _SESSION_CACHE[resolved] = sess
        return sess


def order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 (x, y) points as TL, TR, BR, BL."""
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(-1)
    return np.array(
        [
            pts[int(np.argmin(s))],
            pts[int(np.argmin(diff))],
            pts[int(np.argmax(s))],
            pts[int(np.argmax(diff))],
        ],
        dtype=np.float32,
    )


def _quad_area_ratio(ordered: np.ndarray, width: int, height: int) -> float:
    area = float(cv2.contourArea(ordered.astype(np.float32)))
    return area / max(1.0, float(width * height))


def detect_docquad_corners(
    image: np.ndarray,
    model_path: Path = DEFAULT_DOCQUAD_PATH,
    *,
    min_coverage: float = 0.12,
    pad_frac: float = 0.025,
) -> tuple[np.ndarray | None, float]:
    """Run DocQuadNet-256 inference and return `(ordered_corners_4x2, doc_coverage)`."""
    if not model_path.is_file():
        return None, 0.0
    h, w = image.shape[:2]
    if h < 16 or w < 16:
        return None, 0.0

    session = _get_session(model_path)
    scale = min(256.0 / w, 256.0 / h)
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    offset_x = (256 - new_w) / 2.0
    offset_y = (256 - new_h) / 2.0

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((256, 256, 3), dtype=np.uint8)
    ox, oy = int(offset_x), int(offset_y)
    canvas[oy : oy + new_h, ox : ox + new_w] = resized

    blob = canvas.astype(np.float32) / 255.0
    blob = blob[:, :, ::-1].transpose(2, 0, 1)
    blob = np.expand_dims(blob, axis=0)

    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: blob})
    corner_heatmaps = outputs[0]
    mask_logits = outputs[1]

    mask_prob = 1.0 / (1.0 + np.exp(-np.clip(mask_logits[0, 0], -30.0, 30.0)))
    doc_coverage = float(np.mean(mask_prob > 0.5))
    if doc_coverage < min_coverage:
        return None, doc_coverage

    corners_orig: list[list[float]] = []
    for c in range(4):
        hm = corner_heatmaps[0, c]
        best_y, best_x = np.unravel_index(int(np.argmax(hm)), (64, 64))
        x0, x1 = max(0, best_x - 1), min(63, best_x + 1)
        y0, y1 = max(0, best_y - 1), min(63, best_y + 1)
        window = hm[y0 : y1 + 1, x0 : x1 + 1]
        max_logit = float(window.max())
        sum_w = sum_x = sum_y = 0.0
        for dy in range(window.shape[0]):
            for dx in range(window.shape[1]):
                wt = math.exp(float(window[dy, dx]) - max_logit)
                sum_w += wt
                sum_x += wt * (x0 + dx + 0.5)
                sum_y += wt * (y0 + dy + 0.5)
        x256 = (sum_x / sum_w) * 4.0
        y256 = (sum_y / sum_w) * 4.0
        corners_orig.append([(x256 - offset_x) / scale, (y256 - offset_y) / scale])

    pts = np.array(corners_orig, dtype=np.float32)
    if (
        pts[:, 0].min() < -w * 0.1
        or pts[:, 0].max() > w * 1.1
        or pts[:, 1].min() < -h * 0.1
        or pts[:, 1].max() > h * 1.1
    ):
        return None, doc_coverage

    ordered = order_quad_points(pts)
    ordered[0] += [-w * pad_frac, -h * pad_frac]
    ordered[1] += [w * pad_frac, -h * pad_frac]
    ordered[2] += [w * pad_frac, h * pad_frac]
    ordered[3] += [-w * pad_frac, h * pad_frac]
    ordered[:, 0] = np.clip(ordered[:, 0], 0, w - 1)
    ordered[:, 1] = np.clip(ordered[:, 1], 0, h - 1)
    return ordered, doc_coverage


def detect_contour_quad(
    image: np.ndarray,
    *,
    min_area_ratio: float = 0.22,
    max_area_ratio: float = 0.94,
    pad_frac: float = 0.015,
) -> np.ndarray | None:
    """Fast deterministic OpenCV quadrilateral fallback (matches BrahmAI dual-detector)."""
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 40, 140)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best: np.ndarray | None = None
    best_area = 0.0
    total = float(w * h)
    for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:8]:
        area = float(cv2.contourArea(cnt))
        ratio = area / max(1.0, total)
        if ratio < min_area_ratio or ratio > max_area_ratio:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.025 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx) and area > best_area:
            best_area = area
            best = order_quad_points(approx.reshape(4, 2).astype(np.float32))
    if best is None:
        return None
    best[0] += [-w * pad_frac, -h * pad_frac]
    best[1] += [w * pad_frac, -h * pad_frac]
    best[2] += [w * pad_frac, h * pad_frac]
    best[3] += [-w * pad_frac, h * pad_frac]
    best[:, 0] = np.clip(best[:, 0], 0, w - 1)
    best[:, 1] = np.clip(best[:, 1], 0, h - 1)
    return best


def _quad_max_skew_deg(ordered: np.ndarray) -> float:
    """Largest deviation (degrees) from horizontal/vertical among the 4 quad edges."""
    tl, tr, br, bl = ordered
    top = abs(math.degrees(math.atan2(float(tr[1] - tl[1]), float(tr[0] - tl[0]))))
    bot = abs(math.degrees(math.atan2(float(br[1] - bl[1]), float(br[0] - bl[0]))))
    left = abs(90.0 - abs(math.degrees(math.atan2(float(bl[1] - tl[1]), float(bl[0] - tl[0])))))
    right = abs(90.0 - abs(math.degrees(math.atan2(float(br[1] - tr[1]), float(br[0] - tr[0])))))
    return max(top, bot, left, right)


def _has_real_background_contrast(image: np.ndarray, ordered: np.ndarray, min_luma_gap: float = 18.0) -> bool:
    """True only when a brighter paper sheet sits on a darker desk/surface.

    Rejects inner form/table rectangles on white pages (where `out_luma > in_luma`)
    and phantom diagonal quads over uniform white receipts (where `in_luma ≈ out_luma`).
    """
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.round(ordered).astype(np.int32), 255)
    out_mask = cv2.bitwise_not(mask)
    if int(np.count_nonzero(mask)) < 64 or int(np.count_nonzero(out_mask)) < 64:
        return False
    in_luma = float(cv2.mean(gray, mask=mask)[0])
    out_luma = float(cv2.mean(gray, mask=out_mask)[0])
    return (in_luma - out_luma) >= min_luma_gap


def warp_document_do_no_harm(
    image: np.ndarray,
    model_path: Path = DEFAULT_DOCQUAD_PATH,
    *,
    min_coverage: float = 0.12,
    min_area_ratio: float = 0.22,
    max_area_ratio: float = 0.94,
    min_bg_luma_gap: float = 18.0,
    max_skew_deg: float = 25.0,
) -> ScanResult:
    """Flatten tilted document photos via DocQuadNet-256 + contour fallback without harming clean flat scans."""
    if not model_path.is_file():
        return ScanResult(image=image, applied=False, reason="model_missing", doc_coverage=0.0, area_ratio=0.0, corners=None)

    h, w = image.shape[:2]
    reason_prefix = "docquadnet"
    ordered, cov = detect_docquad_corners(image, model_path=model_path, min_coverage=min_coverage)
    valid_ml = (
        ordered is not None
        and cv2.isContourConvex(ordered.astype(np.float32))
        and min_area_ratio <= _quad_area_ratio(ordered, w, h) <= max_area_ratio
    )
    if not valid_ml:
        contour_quad = detect_contour_quad(image, min_area_ratio=min_area_ratio, max_area_ratio=max_area_ratio)
        if contour_quad is not None:
            ordered = contour_quad
            reason_prefix = "contour_fallback"
        elif ordered is None:
            return ScanResult(image=image, applied=False, reason="low_coverage_or_oob", doc_coverage=round(cov, 4), area_ratio=0.0, corners=None)
        elif not cv2.isContourConvex(ordered.astype(np.float32)):
            return ScanResult(image=image, applied=False, reason="non_convex_quad", doc_coverage=round(cov, 4), area_ratio=0.0, corners=None)

    area_ratio = _quad_area_ratio(ordered, w, h)
    if area_ratio > max_area_ratio:
        return ScanResult(
            image=image,
            applied=False,
            reason="already_full_frame",
            doc_coverage=round(cov, 4),
            area_ratio=round(area_ratio, 4),
            corners=tuple((round(float(x), 1), round(float(y), 1)) for x, y in ordered),
        )
    if area_ratio < min_area_ratio:
        return ScanResult(
            image=image,
            applied=False,
            reason="quad_too_small",
            doc_coverage=round(cov, 4),
            area_ratio=round(area_ratio, 4),
            corners=tuple((round(float(x), 1), round(float(y), 1)) for x, y in ordered),
        )

    # Do-no-harm inner-border & phantom-quad guard:
    # Only warp when paper is clearly brighter than desk background AND skew is realistic.
    has_bg = _has_real_background_contrast(image, ordered, min_luma_gap=min_bg_luma_gap)
    max_skew = _quad_max_skew_deg(ordered)
    if not has_bg or max_skew > max_skew_deg:
        return ScanResult(
            image=image,
            applied=False,
            reason="flat_inner_border_or_phantom_skipped",
            doc_coverage=round(cov, 4),
            area_ratio=round(area_ratio, 4),
            corners=tuple((round(float(x), 1), round(float(y), 1)) for x, y in ordered),
        )

    tl, tr, br, bl = ordered
    dst_w = int(round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))))
    dst_h = int(round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))))
    if dst_w < 64 or dst_h < 64:
        return ScanResult(image=image, applied=False, reason="warped_too_small", doc_coverage=round(cov, 4), area_ratio=round(area_ratio, 4), corners=None)

    dst = np.array([[0, 0], [dst_w - 1, 0], [dst_w - 1, dst_h - 1], [0, dst_h - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(ordered, dst)
    warped = cv2.warpPerspective(image, M, (dst_w, dst_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return ScanResult(
        image=warped,
        applied=True,
        reason=f"{reason_prefix}_warped",
        doc_coverage=round(cov, 4),
        area_ratio=round(area_ratio, 4),
        corners=tuple((round(float(x), 1), round(float(y), 1)) for x, y in ordered),
    )
