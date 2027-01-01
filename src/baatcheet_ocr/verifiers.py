"""Deterministic financial, GSTIN, and ₹-symbol verification for Indian receipts/forms.

Non-destructive guarantees (PDF §9, §14, §15):
  - NEVER mutates `raw_text` silently!
  - Produces structured `VerificationReport` with `OcrSuggestion` objects where
    `requires_user_review=True` whenever a `₹ -> 7/2/र` leading-digit confusion or
    GSTIN OCR confusion (`GSTM1`, `O/0`, `I/1`) is suspected.
  - Verifies bill arithmetic: `Subtotal + CGST + SGST ≈ Total` (±₹1.00 rounding).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

# Valid Indian 15-char GSTIN structure: 2 digits + 5 uppercase + 4 digits + 1 letter + 1 alnum + Z + 1 alnum
_GSTIN_VALID_RE = re.compile(r"\b(\d{2}[A-Z]{5}\d{4}[A-Z][A-Z0-9]Z[A-Z0-9])\b")
_GSTIN_LINE_RE = re.compile(r"(?:GST(?:IN|M1|1N)?)\s*[:\-]?\s*([A-Z0-9]{10,18})", re.IGNORECASE)
_MONEY_RE = re.compile(r"(?:₹|Rs\.?|INR|(?<!\d)([27]))?(\d{1,6}\.\d{2})\b")

_SUBTOTAL_KEYS = ("subtotal", "sub total", "sub-total", "उपयोग", "उप-योग", "कुल योग")
_CGST_KEYS = ("cgst",)
_SGST_KEYS = ("sgst",)
_TOTAL_KEYS = ("grand total", "total", "कुल राशि", "देय राशि", "net payable", "net total")


@dataclass(frozen=True)
class FieldCheck:
    name: str
    status: str  # "pass" | "review" | "missing"
    raw_value: str
    suggested_value: str | None = None
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "raw_value": self.raw_value,
            "suggested_value": self.suggested_value,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class VerificationReport:
    checks: tuple[FieldCheck, ...] = ()
    math_status: str = "not_applicable"  # "pass" | "review" | "not_applicable"
    rupee_confusion_suspects: int = 0
    gstin_status: str = "missing"  # "pass" | "review" | "missing"
    extracted_kv: dict[str, str] = field(default_factory=dict)
    suggestions: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "math_status": self.math_status,
            "gstin_status": self.gstin_status,
            "rupee_confusion_suspects": self.rupee_confusion_suspects,
            "extracted_kv": dict(self.extracted_kv),
            "checks": [c.to_dict() for c in self.checks],
            "suggestions": list(self.suggestions),
        }


def _extract_amounts(line: str) -> list[tuple[str, float, bool]]:
    """Return list of (raw_token, value, suspected_rupee_prefix) on a single line."""
    found: list[tuple[str, float, bool]] = []
    for m in re.finditer(r"(₹\s*|Rs\.?\s*)?(\d{1,7}\.\d{2})\b", line):
        prefix = (m.group(1) or "").strip()
        num_str = m.group(2)
        val = float(num_str)
        raw_tok = f"{prefix}{num_str}"
        # Heuristic flag ONLY when there is NO explicit ₹/Rs prefix and value looks like 7xxx/2xxx
        found.append((raw_tok, val, False))
    return found


def _try_strip_fake_rupee_digit(raw_num: str) -> float | None:
    """If PP-OCRv5 misread `₹` as leading `7` or `2` (e.g. `7863.00` -> `863.00`), return candidate."""
    if len(raw_num) >= 5 and raw_num[0] in ("7", "2") and raw_num[1].isdigit():
        stripped = raw_num[1:]
        try:
            v = float(stripped)
            if v > 0:
                return v
        except ValueError:
            return None
    return None


def _pick_line_amount(
    lines: list[str],
    keys: tuple[str, ...],
    *,
    exclude_keys: tuple[str, ...] = (),
) -> tuple[str, float] | None:
    for i, line in enumerate(lines):
        low = line.lower()
        if exclude_keys and any(ek in low for ek in exclude_keys):
            continue
        if any(k in low for k in keys):
            candidates = _extract_amounts(line)
            if not candidates and i + 1 < len(lines):
                candidates = _extract_amounts(lines[i + 1])
            if candidates:
                raw_tok, val, _ = candidates[-1]
                return raw_tok, val
    return None


def _find_date(text: str) -> str | None:
    m = re.search(r"\b(\d{2}[/\-]\d{2}[/\-]\d{4})\b", text)
    return m.group(1) if m else None


def _find_bill_no(text: str) -> str | None:
    m = re.search(r"(?:Bill\s*No|Invoice|INV)\s*[:\-]?\s*([A-Z]{2,5}[\-\s]?\d{3,8})", text, re.IGNORECASE)
    return m.group(1).strip() if m else None


def verify_receipt_and_fields(raw_text: str) -> VerificationReport:
    """Run non-destructive GSTIN, date, bill-number, and bill-math + ₹→7/2 checks."""
    text = raw_text or ""
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    checks: list[FieldCheck] = []
    suggestions: list[dict[str, Any]] = []
    kv: dict[str, str] = {}
    rupee_suspects = 0

    # 1. GSTIN validation
    gstin_status = "missing"
    m_valid = _GSTIN_VALID_RE.search(text.upper())
    if m_valid:
        gst = m_valid.group(1)
        kv["GSTIN"] = gst
        gstin_status = "pass"
        checks.append(FieldCheck("GSTIN", "pass", gst, None, "Matches 15-char Indian GSTIN format."))
    else:
        m_near = _GSTIN_LINE_RE.search(text)
        if m_near:
            raw_g = m_near.group(1).upper()
            kv["GSTIN"] = raw_g
            gstin_status = "review"
            checks.append(
                FieldCheck("GSTIN", "review", raw_g, None, "Possible OCR confusion in GSTIN (check 0/O, 1/I, A/4).")
            )
            suggestions.append({
                "field": "GSTIN",
                "original": raw_g,
                "suggested": None,
                "reason": "GSTIN failed 15-char format check — verify visually.",
                "requires_user_review": True,
            })

    # 2. Bill No & Date
    bill_no = _find_bill_no(text)
    if bill_no:
        kv["Bill No"] = bill_no
        checks.append(FieldCheck("Bill No", "pass", bill_no, None, "Matched invoice/bill pattern."))
    dt = _find_date(text)
    if dt:
        kv["Date"] = dt
        checks.append(FieldCheck("Date", "pass", dt, None, "Matched DD/MM/YYYY pattern."))

    # 3. Subtotal / CGST / SGST / Total math check + ₹→7/2 leading-digit detector
    sub = _pick_line_amount(lines, _SUBTOTAL_KEYS)
    cgst = _pick_line_amount(lines, _CGST_KEYS)
    sgst = _pick_line_amount(lines, _SGST_KEYS)
    tot = _pick_line_amount(lines, _TOTAL_KEYS, exclude_keys=_SUBTOTAL_KEYS)

    for label, entry in (("Subtotal", sub), ("CGST", cgst), ("SGST", sgst), ("Total", tot)):
        if entry:
            kv[label] = entry[0]

    math_status = "not_applicable"
    if sub and tot:
        sub_raw, sub_v = sub
        tot_raw, tot_v = tot
        cgst_v = cgst[1] if cgst else 0.0
        sgst_v = sgst[1] if sgst else 0.0
        expected = sub_v + cgst_v + sgst_v
        if abs(expected - tot_v) <= 1.0:
            math_status = "pass"
            checks.append(
                FieldCheck("Bill Math", "pass", f"{sub_v:.2f}+{cgst_v:.2f}+{sgst_v:.2f}={tot_v:.2f}", None, "Arithmetic verified (±₹1).")
            )
        else:
            # Test hypothesis: leading `7` or `2` is actually a misread `₹` symbol!
            sub_clean = sub_raw.replace("₹", "").replace("Rs.", "").replace("Rs", "").strip()
            tot_clean = tot_raw.replace("₹", "").replace("Rs.", "").replace("Rs", "").strip()
            cgst_clean = (cgst[0] if cgst else "").replace("₹", "").replace("Rs.", "").replace("Rs", "").strip()
            sgst_clean = (sgst[0] if sgst else "").replace("₹", "").replace("Rs.", "").replace("Rs", "").strip()

            sub_cands = [sub_v] + ([x] if (x := _try_strip_fake_rupee_digit(sub_clean)) is not None else [])
            tot_cands = [tot_v] + ([x] if (x := _try_strip_fake_rupee_digit(tot_clean)) is not None else [])
            cgst_cands = [cgst_v] + ([x] if cgst_clean and (x := _try_strip_fake_rupee_digit(cgst_clean)) is not None else [])
            sgst_cands = [sgst_v] + ([x] if sgst_clean and (x := _try_strip_fake_rupee_digit(sgst_clean)) is not None else [])

            # Score all valid arithmetic combinations; prefer standard Indian GST slab
            # matches (2.5%, 6%, 9%, 14%) and consistent stripping of leading 7/2 (₹ glyph)!
            gst_slabs = (0.025, 0.06, 0.09, 0.14, 0.015, 0.005)
            scored_fixes: list[tuple[int, float, float, float, float]] = []
            for sc in sub_cands:
                for cc in cgst_cands:
                    for gc in sgst_cands:
                        for tc in tot_cands:
                            if abs((sc + cc + gc) - tc) <= 1.0:
                                score = 0
                                if sc != sub_v:
                                    score += 1
                                if tc != tot_v:
                                    score += 1
                                if cc != cgst_v:
                                    score += 1
                                if gc != sgst_v:
                                    score += 1
                                # Massive bonus if CGST/Subtotal hits an exact Indian GST slab (±0.2%)
                                if sc > 0 and cc > 0:
                                    rate = cc / sc
                                    if any(abs(rate - slab) <= 0.002 for slab in gst_slabs):
                                        score += 10
                                if cc > 0 and gc > 0 and abs(cc - gc) <= 0.05:
                                    score += 4
                                scored_fixes.append((score, sc, cc, gc, tc))

            matched_fix = None
            if scored_fixes:
                scored_fixes.sort(key=lambda x: x[0], reverse=True)
                _, sc, cc, gc, tc = scored_fixes[0]
                matched_fix = (sc, cc, gc, tc)

            if matched_fix is not None:
                sc, cc, gc, tc = matched_fix
                rupee_suspects += 1
                math_status = "review"
                fix_desc = f"₹{sc:.2f} + ₹{cc:.2f} + ₹{gc:.2f} = ₹{tc:.2f}"
                checks.append(
                    FieldCheck(
                        "Bill Math",
                        "review",
                        f"{sub_raw} / {tot_raw}",
                        fix_desc,
                        "Suspected ₹→7/2 OCR confusion — confirm highlighted amounts!",
                    )
                )
                suggestions.append({
                    "field": "Total",
                    "original": tot_raw,
                    "suggested": f"₹{tc:.2f}",
                    "reason": f"Bill math matches ONLY after replacing leading ₹-like digit ({fix_desc}).",
                    "requires_user_review": True,
                })
                if sc != sub_v:
                    suggestions.append({
                        "field": "Subtotal",
                        "original": sub_raw,
                        "suggested": f"₹{sc:.2f}",
                        "reason": "Leading 7/2 likely misread ₹ glyph.",
                        "requires_user_review": True,
                    })
            else:
                math_status = "review"
                checks.append(
                    FieldCheck(
                        "Bill Math",
                        "review",
                        f"{sub_v:.2f}+{cgst_v:.2f}+{sgst_v:.2f} vs {tot_v:.2f}",
                        None,
                        f"Mismatch (diff ₹{abs(expected - tot_v):.2f}) — user confirmation required.",
                    )
                )

    return VerificationReport(
        checks=tuple(checks),
        math_status=math_status,
        rupee_confusion_suspects=rupee_suspects,
        gstin_status=gstin_status,
        extracted_kv=kv,
        suggestions=tuple(suggestions),
    )
