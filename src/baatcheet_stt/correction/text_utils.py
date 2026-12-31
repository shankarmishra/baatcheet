"""Clean-room Hinglish text normalization, edit distance, WER/CER, and OI-WER utilities.

Implements the exact canonical normalization and OI-WER lattice scoring rules
specified in SPEC.md §4.5 and Volume 1 §5 using Python 3.12 stdlib only.
"""

from __future__ import annotations

from collections import Counter
import re
from typing import Any, Iterable, Sequence
import unicodedata

# Canonical nukta folding map (SPEC §4.5)
_NUKTA_FOLD_TABLE = str.maketrans(
    {
        "\u0958": "\u0915",  # क़ -> क
        "\u0959": "\u0916",  # ख़ -> ख
        "\u095a": "\u0917",  # ग़ -> ग
        "\u095b": "\u091c",  # ज़ -> ज
        "\u095c": "\u0921",  # ड़ -> ड
        "\u095d": "\u0922",  # ढ़ -> ढ
        "\u095e": "\u092b",  # फ़ -> फ
        "\u095f": "\u092f",  # य़ -> य
        "\u0931": "\u0930",  # ऱ -> र
        "\u0934": "\u0933",  # ऴ -> ळ
        "\u0929": "\u0928",  # ऩ -> न
        "\u093c": "",        # combining nukta sign removal
    }
)

_GROUPING_COMMA_RE = re.compile(r"(?<=\d),(?=\d)")
_DIGIT_DECIMAL_RE = re.compile(r"(?<=\d)\.(?=\d)")
_SPLIT_PUNCT_RE = re.compile(r"[-/\u2010\u2013\u2014\\]+")
_DECIMAL_SENTINEL = "\ue000"

NEGATION_TOKENS: tuple[str, ...] = ("नहीं", "मत", "not", "no")
_NEGATION_SET = frozenset(NEGATION_TOKENS)


def fold_nukta(text: str) -> str:
    """Apply Unicode NFC followed by canonical Devanagari nukta folding."""
    if not text:
        return ""
    nfc = unicodedata.normalize("NFC", text)
    folded = nfc.translate(_NUKTA_FOLD_TABLE)
    return unicodedata.normalize("NFC", folded)


def normalize_text(text: str) -> str:
    """Canonical Hinglish normalization pipeline matching SPEC §4.5 & Vol 1 §5.

    Order:
    1. Unicode NFC + canonical nukta folding (NFC and NFD produce identical output).
    2. Remove grouping commas inside digits (`1,50,000` -> `150000`) and
       preserve decimal points inside digits (`3.14` -> `3.14`) via sentinel.
    3. Split hyphens/slashes into spaces (`meeting-वीटिंग` -> `meeting वीटिंग`).
    4. Keep only Letters (L*), Combining Marks (M*), Numbers (N*), whitespace,
       and protected decimal points; strip Punctuation (P*), Symbols (S*), and
       Control/Format/Other (C*) characters.
    5. Lowercase ASCII [A-Z] -> [a-z] while preserving Devanagari.
    6. Collapse whitespace. Never strips negations or repeated words.
    """
    if not text:
        return ""

    s = fold_nukta(text)
    s = _GROUPING_COMMA_RE.sub("", s)
    s = _DIGIT_DECIMAL_RE.sub(_DECIMAL_SENTINEL, s)
    s = _SPLIT_PUNCT_RE.sub(" ", s)

    chars: list[str] = []
    for ch in s:
        if ch == _DECIMAL_SENTINEL:
            chars.append(".")
            continue
        if ch.isspace():
            chars.append(" ")
            continue
        cat = unicodedata.category(ch)
        # Keep Letters (L*), Combining Marks (M*), Numbers (N*).
        # Drop Punctuation (P*), Symbols (S*), Control/Format/Other (C*), Separators (Z*).
        if cat[0] in ("L", "M", "N"):
            if "A" <= ch <= "Z":
                chars.append(chr(ord(ch) + 32))
            else:
                chars.append(ch)

    return " ".join("".join(chars).split())


def tokenize(text: str) -> list[str]:
    """Normalize text and split into whitespace tokens."""
    norm = normalize_text(text)
    return norm.split() if norm else []


def levenshtein_distance(ref_seq: Sequence[str], hyp_seq: Sequence[str]) -> int:
    """Compute classic Levenshtein edit distance between two token/char sequences."""
    n = len(ref_seq)
    m = len(hyp_seq)
    if n == 0:
        return m
    if m == 0:
        return n

    prev = list(range(m + 1))
    for i, ref_item in enumerate(ref_seq, 1):
        curr = [i]
        for j, hyp_item in enumerate(hyp_seq, 1):
            cost = 0 if ref_item == hyp_item else 1
            curr.append(
                min(
                    prev[j] + 1,      # deletion
                    curr[j - 1] + 1,  # insertion
                    prev[j - 1] + cost,  # substitution / match
                )
            )
        prev = curr
    return prev[m]


def wer(ref: str | Sequence[str], hyp: str | Sequence[str]) -> float:
    """Compute normalized word error rate with exact silence edge case."""
    ref_tokens = tokenize(ref) if isinstance(ref, str) else list(ref)
    hyp_tokens = tokenize(hyp) if isinstance(hyp, str) else list(hyp)
    if not ref_tokens:
        return 0.0 if not hyp_tokens else 1.0
    return levenshtein_distance(ref_tokens, hyp_tokens) / len(ref_tokens)


def cer(ref: str, hyp: str) -> float:
    """Compute normalized character error rate with exact silence edge case."""
    ref_chars = list(normalize_text(ref))
    hyp_chars = list(normalize_text(hyp))
    if not ref_chars:
        return 0.0 if not hyp_chars else 1.0
    return levenshtein_distance(ref_chars, hyp_chars) / len(ref_chars)


def _edit_row(variant_tokens: Sequence[str], hyp_suffix: Sequence[str]) -> list[int]:
    """Distance from variant_tokens to every prefix of hyp_suffix (Vol 1 §5)."""
    prev = list(range(len(hyp_suffix) + 1))
    for i, ref_tok in enumerate(variant_tokens, 1):
        curr = [i]
        for j, hyp_tok in enumerate(hyp_suffix, 1):
            curr.append(
                min(
                    prev[j] + 1,
                    curr[j - 1] + 1,
                    prev[j - 1] + (0 if ref_tok == hyp_tok else 1),
                )
            )
        prev = curr
    return prev


def prepare_oi_slots(
    slots: Sequence[Sequence[str] | Sequence[Sequence[str]]],
) -> list[list[list[str]]]:
    """Normalize slot variants into List[List[List[str]]] for OI-WER DP."""
    prepared: list[list[list[str]]] = []
    for slot in slots:
        if not slot:
            continue
        first = slot[0]
        if isinstance(first, str):
            norm_variants: list[list[str]] = []
            seen: set[tuple[str, ...]] = set()
            for variant_str in slot:  # type: ignore[union-attr]
                toks = tokenize(str(variant_str))
                key = tuple(toks)
                if key not in seen:
                    seen.add(key)
                    norm_variants.append(toks)
            if norm_variants:
                prepared.append(norm_variants)
        else:
            norm_variants = []
            seen = set()
            for variant_toks in slot:
                joined = " ".join(str(t) for t in variant_toks)
                toks = tokenize(joined)
                key = tuple(toks)
                if key not in seen:
                    seen.add(key)
                    norm_variants.append(toks)
            if norm_variants:
                prepared.append(norm_variants)
    return prepared


def oi_wer_counts(
    slots: Sequence[Sequence[str] | Sequence[Sequence[str]]],
    hyp: str | Sequence[str],
) -> tuple[int, int]:
    """Return (minimum_edit_errors, reference_slot_word_count) via Vol 1 §5 lattice DP."""
    norm_slots = prepare_oi_slots(slots)
    hyp_tokens = tokenize(hyp) if isinstance(hyp, str) else [
        tok for item in hyp for tok in tokenize(str(item))
    ]

    n_ref = sum(len(slot[0]) for slot in norm_slots if slot)
    n = len(hyp_tokens)

    if n_ref == 0:
        return (0 if n == 0 else n), 0

    best = list(range(n + 1))
    inf = 10**9
    for variants in norm_slots:
        cur = [inf] * (n + 1)
        for k in range(n + 1):
            base_cost = best[k]
            if base_cost >= inf:
                continue
            for variant_toks in variants:
                for d, cost in enumerate(_edit_row(variant_toks, hyp_tokens[k:])):
                    idx = k + d
                    val = base_cost + cost
                    if val < cur[idx]:
                        cur[idx] = val
        best = cur

    return best[n], n_ref


def oi_wer(
    slots: Sequence[Sequence[str] | Sequence[Sequence[str]]],
    hyp: str | Sequence[str],
) -> float:
    """Compute Orthography-Insensitive WER (OI-WER) with silence edge case."""
    hyp_tokens = tokenize(hyp) if isinstance(hyp, str) else [
        tok for item in hyp for tok in tokenize(str(item))
    ]
    errors, n_ref = oi_wer_counts(slots, hyp_tokens)
    if n_ref == 0:
        return 0.0 if not hyp_tokens else 1.0
    return errors / n_ref


def extract_negations(text: str) -> Counter[str]:
    """Count negation tokens present in normalized text."""
    return Counter(tok for tok in tokenize(text) if tok in _NEGATION_SET)


def check_negation_preserved(ref_text: str, hyp_text: str) -> tuple[bool, list[str]]:
    """Verify every negation token in ref_text is preserved in hyp_text."""
    ref_neg = extract_negations(ref_text)
    if not ref_neg:
        return True, []
    hyp_neg = extract_negations(hyp_text)
    missing: list[str] = []
    for tok, count in ref_neg.items():
        if hyp_neg.get(tok, 0) < count:
            missing.append(tok)
    return len(missing) == 0, missing


def _extract_entity_text(ent: Any) -> str:
    if ent is None:
        return ""
    if isinstance(ent, dict):
        return str(ent.get("text") or ent.get("value") or ent.get("surface") or "")
    return str(ent)


def check_entities_preserved(entities: Iterable[Any], hyp_text: str) -> tuple[bool, list[str]]:
    """Verify expected entity strings appear in normalized hypothesis text."""
    norm_hyp = f" {normalize_text(hyp_text)} "
    missing: list[str] = []
    for ent in entities:
        ent_text = _extract_entity_text(ent)
        norm_ent = normalize_text(ent_text)
        if not norm_ent:
            continue
        if f" {norm_ent} " not in norm_hyp:
            missing.append(ent_text)
    return len(missing) == 0, missing


def has_nukta_nfd_mismatch(text: str) -> bool:
    """Return True if text contains combining nukta or non-NFC sequences."""
    if not text:
        return False
    return unicodedata.normalize("NFC", text) != text or "\u093c" in text


def build_slots_from_text(text: str) -> list[list[str]]:
    """Build single-variant slot list from canonical surface words of text."""
    words = text.split()
    return [[w] for w in words if w.strip()]


def rebuild_variants(
    updated_text: str,
    existing_variants: Sequence[Sequence[str | None] | None] | None = None,
) -> list[list[str]]:
    """Rebuild slot variants so they stay 100% consistent with updated_text.

    Builds a phrase lookup from normalized token tuples ``(t1, t2, ...)`` of
    every multi-word or single-word alternative in ``existing_variants`` and
    greedily matches the longest phrase starting at each token position ``i``
    of ``tokenize(updated_text)``, preserving multi-word slot alternatives.
    Unmatched positions fall back to single-token ``[tok]``.
    """
    tokens = tokenize(updated_text)
    if not tokens:
        return []

    phrase_lookup: dict[tuple[str, ...], list[str]] = {}
    max_phrase_len = 1
    if existing_variants:
        for slot in existing_variants:
            if not slot:
                continue
            slot_strs: list[str] = []
            for v in slot:
                if v is None:
                    continue
                s = str(v).strip()
                if s and tokenize(s):
                    slot_strs.append(s)
            if not slot_strs:
                continue
            for item in slot_strs:
                item_toks = tuple(tokenize(item))
                if item_toks and item_toks not in phrase_lookup:
                    phrase_lookup[item_toks] = slot_strs
                    if len(item_toks) > max_phrase_len:
                        max_phrase_len = len(item_toks)

    rebuilt: list[list[str]] = []
    n_tokens = len(tokens)
    i = 0
    while i < n_tokens:
        max_len = min(max_phrase_len, n_tokens - i)
        matched_len = 0
        matched_slot: list[str] | None = None
        for length in range(max_len, 0, -1):
            candidate_key = tuple(tokens[i : i + length])
            if candidate_key in phrase_lookup:
                matched_len = length
                matched_slot = phrase_lookup[candidate_key]
                break

        if matched_slot is not None and matched_len > 0:
            head_toks = tuple(tokens[i : i + matched_len])
            head_phrase = " ".join(head_toks)
            slot_out: list[str] = [head_phrase]
            seen_keys: set[tuple[str, ...]] = {head_toks}
            for alt in matched_slot:
                alt_toks = tuple(tokenize(alt))
                if not alt_toks:
                    continue
                if alt_toks not in seen_keys:
                    slot_out.append(alt)
                    seen_keys.add(alt_toks)
                elif alt != head_phrase and alt_toks == head_toks and alt not in slot_out:
                    # Keep distinct orthographic surface form if genuinely different
                    if alt.lower() != head_phrase.lower():
                        slot_out.append(alt)
            rebuilt.append(slot_out)
            i += matched_len
        else:
            rebuilt.append([tokens[i]])
            i += 1
    return rebuilt
