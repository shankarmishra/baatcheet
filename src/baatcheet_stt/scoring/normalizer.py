"""Clean-room Hindi/Hinglish text normalization per SPEC §4.5 and Vol 1 §5."""

from __future__ import annotations

import re
import unicodedata

NUKTA_MARK = "\u093c"

# Canonical nukta folding: fold precomposed nukta consonants to base letters
# and remove combining U+093C so NFC and NFD inputs normalize identically.
PRECOMPOSED_NUKTA_MAP: dict[str, str] = {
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
}

_NUKTA_TRANSLATION = str.maketrans(PRECOMPOSED_NUKTA_MAP)
_DIGIT_COMMA_RE = re.compile(r"(?<=\d),(?=\d)")
_DIGIT_DECIMAL_RE = re.compile(r"(?<=\d)\.(?=\d)")
_SPLIT_SEPARATORS_RE = re.compile(r"[-/\u2010\u2013\u2014\\]+")
_DECIMAL_SENTINEL = "\ue000"

NEGATION_TOKENS: frozenset[str] = frozenset({"नहीं", "मत", "not", "no"})


def fold_nukta(text: str) -> str:
    """Apply NFC normalization and canonical nukta folding."""
    if not text:
        return ""
    nfc = unicodedata.normalize("NFC", text)
    folded = nfc.translate(_NUKTA_TRANSLATION).replace(NUKTA_MARK, "")
    return unicodedata.normalize("NFC", folded)


def normalize_text(text: str) -> str:
    """Normalize Hindi/Hinglish/English text deterministically.

    Exact pipeline order (SPEC §4.5 / Vol 1 §5):
    1. Unicode NFC + canonical nukta folding.
    2. Digit grouping comma removal (`1,50,000` -> `150000`) and
       preservation of decimal points inside digits (`3.14` -> `3.14`).
    3. Hyphen/slash space-splitting (`meeting-वीटिंग` -> `meeting वीटिंग`).
    4. Strip remaining Unicode punctuation and symbols while preserving
       letters, combining marks (Devanagari matras/anusvara/halant),
       digits, whitespace, and preserved decimal points.
    5. Lowercase ASCII letters only (`[A-Z]` -> `[a-z]`), leaving Devanagari untouched.
    6. Collapse whitespace. Never strip negations or repeated words.
    """
    if not text:
        return ""

    s = fold_nukta(text)
    s = _DIGIT_COMMA_RE.sub("", s)
    s = _DIGIT_DECIMAL_RE.sub(_DECIMAL_SENTINEL, s)
    s = _SPLIT_SEPARATORS_RE.sub(" ", s)

    kept_chars: list[str] = []
    for ch in s:
        if ch == _DECIMAL_SENTINEL:
            kept_chars.append(".")
            continue
        if ch.isspace():
            kept_chars.append(" ")
            continue
        cat = unicodedata.category(ch)
        # Keep Letters (L*), Combining Marks (M*), Numbers (N*).
        # Drop Punctuation (P*), Symbols (S*), Other (C*), Separators (Z* handled above).
        if cat[0] in ("L", "M", "N"):
            if "A" <= ch <= "Z":
                kept_chars.append(chr(ord(ch) + 32))
            else:
                kept_chars.append(ch)

    return " ".join("".join(kept_chars).split())


def tokenize(text: str) -> list[str]:
    """Normalize text and split into whitespace-delimited tokens."""
    norm = normalize_text(text)
    return norm.split() if norm else []
