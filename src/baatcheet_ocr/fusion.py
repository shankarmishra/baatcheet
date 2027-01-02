"""Multi-Model Consensus & Output Fusion Engine (NO naive majority voting).

Fuses Fast OCR (`PP-OCRv5` Hybrid ONNX — exact line bounding boxes & calibrated
script routing) with Deep Document Vision OCR (`PaddleOCR-VL-1.8-GGUF` — superior
Devanagari words, forms & 100% rupee symbol accuracy).

Strict invariants:
  1. Verbatim original text from EVERY engine is preserved (`candidates`).
  2. Exact original-image bounding boxes come from the geometric detector (`PP-OCRv5`).
  3. Never silently transliterates Devanagari into Latin or invents missing lines.
  4. High-stakes disagreements (`₹`, decimals, GSTIN, amounts) are explicitly marked
     `verification_status="needs_review"` for 1-tap user confirmation.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

_SPACE_RE = re.compile(r"\s+")
_AMOUNT_RE = re.compile(r"(?:₹\s*)?\d[\d,]*(?:\.\d{1,2})?")
_GSTIN_RE = re.compile(r"\b\d{2}[A-Z]{5}\d{4}[A-Z]\d[A-Z\d]Z[A-Z\d]\b")


def _norm(s: str) -> str:
    return _SPACE_RE.sub(" ", unicodedata.normalize("NFC", str(s or "")).strip()).lower()


def _lev(a: str, b: str) -> int:
    n, m = len(a), len(b)
    if not n:
        return m
    if not m:
        return n
    prev = list(range(m + 1))
    curr = [0] * (m + 1)
    for i in range(1, n + 1):
        curr[0] = i
        ai = a[i - 1]
        for j in range(1, m + 1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (0 if ai == b[j - 1] else 1))
        prev, curr = curr, prev
    return prev[m]


def char_similarity(a: str, b: str) -> float:
    na, nb = _norm(a), _norm(b)
    if not na and not nb:
        return 1.0
    if not na or not nb:
        return 0.0
    return max(0.0, 1.0 - (_lev(na, nb) / max(len(na), len(nb))))


def _script_profile(s: str) -> tuple[float, float]:
    letters = [ch for ch in s if ch.isalpha()]
    if not letters:
        return 0.0, 0.0
    deva = sum(1 for ch in letters if "\u0900" <= ch <= "\u097f")
    lat = sum(1 for ch in letters if "a" <= ch.lower() <= "z")
    return deva / len(letters), lat / len(letters)


def _is_transliteration_flip(fast_txt: str, deep_txt: str) -> bool:
    """Reject a deep-model candidate that silently transliterates Devanagari into Latin."""
    fd, _ = _script_profile(fast_txt)
    dd, dl = _script_profile(deep_txt)
    return fd >= 0.6 and dd < 0.15 and dl >= 0.6


@dataclass
class FusedLine:
    line_id: str
    bbox: list[float]  # [x1, y1, x2, y2] in original image coordinates
    selected_text: str
    selected_model: str
    raw_confidence: float
    agreement_score: float
    verification_status: str  # verified | agreed | needs_review | fast_only | deep_only
    review_reasons: list[str] = field(default_factory=list)
    candidates: list[dict[str, Any]] = field(default_factory=list)
    manual_corrected: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "line_id": self.line_id,
            "bbox": self.bbox,
            "selected_text": self.selected_text,
            "selected_model": self.selected_model,
            "raw_confidence": round(self.raw_confidence, 4),
            "agreement_score": round(self.agreement_score, 4),
            "verification_status": self.verification_status,
            "review_reasons": self.review_reasons,
            "candidates": self.candidates,
            "manual_corrected": self.manual_corrected,
        }


def _best_deep_match(fast_text: str, deep_lines: list[str], used_indices: set[int]) -> tuple[int | None, float]:
    best_idx = None
    best_sim = 0.0
    for idx, dl in enumerate(deep_lines):
        if idx in used_indices or not dl.strip():
            continue
        sim = char_similarity(fast_text, dl)
        if sim > best_sim:
            best_sim = sim
            best_idx = idx
    return best_idx, best_sim


def _has_sensitive_value(text: str) -> bool:
    return bool("₹" in text or _GSTIN_RE.search(text) or _AMOUNT_RE.search(text))


def fuse_fast_and_deep(
    fast_lines: list[dict[str, Any]],
    deep_text: str | None,
    *,
    fast_model: str = "ppocrv5_hybrid_onnx",
    deep_model: str = "paddleocr_vl_18_gguf",
    agree_threshold: float = 0.90,
) -> dict[str, Any]:
    """Align & fuse fast OCR boxed lines with deep Vision-OCR lines without losing provenance."""
    # Split on newlines, Markdown/table pipes, AND multi-space table column gaps (`   `)
    # so wide VL-1.8 receipt rows align 1:1 to individual fast OCR cell boxes (no `₹` duplication!).
    deep_lines = [ln.strip() for ln in re.split(r"[\r\n|]+|\s{2,}", str(deep_text or "")) if ln.strip()]
    used_deep: set[int] = set()
    fused: list[FusedLine] = []
    agreed_count = 0
    upgraded_count = 0
    review_count = 0
    translit_blocked = 0

    for i, fl in enumerate(fast_lines):
        lid = str(fl.get("line_id") or f"L1_{i + 1}")
        ftxt = str(fl.get("text") or "").strip()
        bbox = list(fl.get("bbox") or fl.get("bounding_box") or [0, 0, 0, 0])
        conf = float(fl.get("confidence") if fl.get("confidence") is not None else 0.0)
        cands = [{"model": fast_model, "text": ftxt, "confidence": round(conf, 4)}]

        if not deep_lines:
            status = "needs_review" if (conf < 0.72 and _has_sensitive_value(ftxt)) else "fast_only"
            reasons = ["low_conf_sensitive"] if status == "needs_review" else []
            if status == "needs_review":
                review_count += 1
            fused.append(
                FusedLine(
                    line_id=lid,
                    bbox=bbox,
                    selected_text=ftxt,
                    selected_model=fast_model,
                    raw_confidence=conf,
                    agreement_score=1.0,
                    verification_status=status,
                    review_reasons=reasons,
                    candidates=cands,
                )
            )
            continue

        m_idx, sim = _best_deep_match(ftxt, deep_lines, used_deep)
        # Positional fallback: catch cross-script transliteration flips (sim ~ 0.0 across Devanagari vs Latin!)
        if (m_idx is None or sim < 0.38) and i < len(deep_lines) and i not in used_deep:
            if _is_transliteration_flip(ftxt, deep_lines[i]):
                m_idx, sim = i, char_similarity(ftxt, deep_lines[i])
        if m_idx is None or (sim < 0.38 and not _is_transliteration_flip(ftxt, deep_lines[m_idx])):
            # No reliable aligned deep line — keep fast verbatim text & flag if sensitive
            reasons = ["no_deep_match"] if _has_sensitive_value(ftxt) else []
            status = "needs_review" if reasons else "fast_only"
            if status == "needs_review":
                review_count += 1
            fused.append(
                FusedLine(
                    line_id=lid,
                    bbox=bbox,
                    selected_text=ftxt,
                    selected_model=fast_model,
                    raw_confidence=conf,
                    agreement_score=round(sim, 4),
                    verification_status=status,
                    review_reasons=reasons,
                    candidates=cands,
                )
            )
            continue

        used_deep.add(m_idx)
        dtxt = deep_lines[m_idx]
        cands.append({"model": deep_model, "text": dtxt, "similarity": round(sim, 4)})

        # Never allow silent Devanagari -> Latin transliteration
        if _is_transliteration_flip(ftxt, dtxt):
            translit_blocked += 1
            review_count += 1
            fused.append(
                FusedLine(
                    line_id=lid,
                    bbox=bbox,
                    selected_text=ftxt,
                    selected_model=fast_model,
                    raw_confidence=conf,
                    agreement_score=round(sim, 4),
                    verification_status="needs_review",
                    review_reasons=["transliteration_blocked"],
                    candidates=cands,
                )
            )
            continue

        # Guard: reject accidental gluing of a wide multi-column deep row onto a single small fast cell
        wide_row_mismatch = (len(dtxt) > max(12, int(len(ftxt) * 1.65))) and (len(dtxt.split()) >= len(ftxt.split()) + 2)
        if wide_row_mismatch:
            used_deep.discard(m_idx)
            reasons = ["wide_row_skipped"]
            if _has_sensitive_value(ftxt):
                reasons.append("sensitive_field_confirm")
                review_count += 1
                status = "needs_review"
            else:
                status = "fast_only"
            fused.append(
                FusedLine(
                    line_id=lid,
                    bbox=bbox,
                    selected_text=ftxt,
                    selected_model=fast_model,
                    raw_confidence=conf,
                    agreement_score=round(sim, 4),
                    verification_status=status,
                    review_reasons=reasons,
                    candidates=cands,
                )
            )
            continue

        # Never mark a sensitive currency/number mismatch (`7863.00` vs `₹863.00`) as "agreed"!
        rupee_mismatch = ("₹" in dtxt) != ("₹" in ftxt)
        nums_fast = _AMOUNT_RE.findall(ftxt)
        nums_deep = _AMOUNT_RE.findall(dtxt)
        numeric_mismatch = (nums_fast != nums_deep) and (bool(nums_fast) or bool(nums_deep))

        if sim >= agree_threshold and not rupee_mismatch and not numeric_mismatch:
            agreed_count += 1
            sel_txt, sel_mod = (dtxt, deep_model) if (conf < 0.85 and len(dtxt) > 0) else (ftxt, fast_model)
            fused.append(
                FusedLine(
                    line_id=lid,
                    bbox=bbox,
                    selected_text=sel_txt,
                    selected_model=sel_mod,
                    raw_confidence=conf,
                    agreement_score=round(sim, 4),
                    verification_status="agreed",
                    candidates=cands,
                )
            )
            continue

        # Models materially disagree (or sensitive currency/number mismatch) -> evidence-based choice + review flag
        reasons: list[str] = ["model_disagreement"]
        if rupee_mismatch:
            reasons.append("rupee_symbol_mismatch")
        if numeric_mismatch:
            reasons.append("numeric_value_mismatch")
        sel_txt, sel_mod = ftxt, fast_model
        # Deep OCR (PaddleOCR-VL-1.8) strongly outperforms PP-OCRv5 on rupee symbols (171/171 vs 78/171)
        # and Devanagari words (98.7%/93.0% vs 95.4%/78.6%), where PP-OCRv5 can be overconfidently wrong!
        if "₹" in dtxt and "₹" not in ftxt and dtxt.count("₹") <= max(1, ftxt.count("₹") + 1):
            sel_txt, sel_mod = dtxt, deep_model
            reasons.append("deep_rupee_symbol_recovered")
            upgraded_count += 1
        elif _script_profile(dtxt)[0] >= 0.5 and sim >= 0.55 and not _is_transliteration_flip(ftxt, dtxt):
            sel_txt, sel_mod = dtxt, deep_model
            reasons.append("deep_devanagari_preferred")
            upgraded_count += 1

        is_sensitive = _has_sensitive_value(ftxt) or _has_sensitive_value(dtxt)
        if is_sensitive:
            reasons.append("sensitive_field_confirm")
        status = "needs_review"
        review_count += 1
        fused.append(
            FusedLine(
                line_id=lid,
                bbox=bbox,
                selected_text=sel_txt,
                selected_model=sel_mod,
                raw_confidence=conf,
                agreement_score=round(sim, 4),
                verification_status=status,
                review_reasons=reasons,
                candidates=cands,
            )
        )

    # Preserve unmatched deep lines separately (never drop real content!)
    deep_only_lines = [dl for idx, dl in enumerate(deep_lines) if idx not in used_deep]

    return {
        "schema": "baatcheet.ocr_fusion.v1",
        "fast_model": fast_model,
        "deep_model": deep_model if deep_lines else None,
        "total_lines": len(fused),
        "agreed_lines": agreed_count,
        "upgraded_from_deep": upgraded_count,
        "needs_review_lines": review_count,
        "transliteration_blocked": translit_blocked,
        "consensus_pct": round(agreed_count / max(1, len(fused)) * 100.0, 1) if deep_lines else None,
        "fused_text": "\n".join(ln.selected_text for ln in fused),
        "lines": [ln.to_dict() for ln in fused],
        "deep_only_unmatched_lines": deep_only_lines,
    }
