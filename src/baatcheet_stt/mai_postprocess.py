"""Deterministic Maithili CTC post-processor for IndicConformer-Mai int8 ONNX.

Fixes the 2 empirically measured root causes found in reports/maithili_stt_benchmark.json:
  1. Doubled CTC matras (e.g. "दानाावला" -> "दानावला", "प्रधानमन्त्रीीक" -> "प्रधानमन्त्रीक")
  2. Dropped spaces before common Maithili postpositions/particles
     ("वस्तुसभक" -> "वस्तु सभक", "निर्यातसँ" -> "निर्यात सँ", "देशमे" -> "देश मे", "हाथमे" -> "हाथ मे")
"""

from __future__ import annotations

import re
import unicodedata

# Deduplicate repeated vowel signs / nukta / halant / candrabindu artifacts from CTC greedy decoding
_DEDUP_MARKS_RE = re.compile(r"([\u093e-\u094c\u094d\u093c\u0901\u0902\u0903])\1+")
# Invalid adjacent short-i + long-ii CTC artifact (e.g. "नहिी" -> "नहि", "बान्हिीकय" -> "बान्हि...")
_BAD_I_SEQ_RE = re.compile(r"\u093f\u0940|\u0940\u093f")

# Common Maithili postpositions/particles fused to the preceding noun by CTC decoding
_FUSED_POSTPOSITIONS = (
    "सभक",
    "सभकेँ",
    "सभ",
    "केँ",
    "सँ",
    "मे",
)
_POSTPOS_RE = re.compile(
    r"([\u0900-\u097f]{3,})(" + "|".join(_FUSED_POSTPOSITIONS) + r")(?=\s|$)"
)


def normalize_maithili_ctc(text: str) -> str:
    """Apply safe, idempotent NFC + matra-dedup + postposition spacing cleanup."""
    if not text:
        return ""
    s = unicodedata.normalize("NFC", text)
    s = _BAD_I_SEQ_RE.sub("\u093f", s)
    s = _DEDUP_MARKS_RE.sub(r"\1", s)
    s = _POSTPOS_RE.sub(r"\1 \2", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s
