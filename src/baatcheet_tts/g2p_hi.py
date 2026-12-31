"""Pure-Python clean-room Hindi Devanagari & Hinglish G2P with explicit schwa deletion.

Zero external copyleft or C speech libraries are imported or invoked.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata

NUKTA_CHAR = "\u093c"
HALANT_CHAR = "\u094d"
ANUSVARA_CHAR = "\u0902"
CHANDRABINDU_CHAR = "\u0901"
VISARGA_CHAR = "\u0903"

# Precomposed nukta consonants -> base + nukta phoneme
_NUKTA_CONSONANT_MAP: dict[str, str] = {
    "क़": "q",
    "ख़": "x",
    "ग़": "G",
    "ज़": "z",
    "ड़": "R",
    "ढ़": "Rh",
    "फ़": "f",
    "य़": "y",
    "ऩ": "n",
    "ऱ": "r",
    "ऴ": "L",
    # Precomposed single-codepoint forms
    "\u0958": "q",
    "\u0959": "x",
    "\u095a": "G",
    "\u095b": "z",
    "\u095c": "R",
    "\u095d": "Rh",
    "\u095e": "f",
    "\u095f": "y",
    "\u0929": "n",
    "\u0931": "r",
    "\u0934": "L",
}

_BASE_NUKTA_BY_CODEPOINT: dict[str, str] = {
    "क": "q",
    "ख": "x",
    "ग": "G",
    "ज": "z",
    "ड": "R",
    "ढ": "Rh",
    "फ": "f",
    "य": "y",
    "न": "n",
    "र": "r",
    "ळ": "L",
}

_CONSONANTS: dict[str, str] = {
    "क": "k",
    "ख": "kh",
    "ग": "g",
    "घ": "gh",
    "ङ": "ng",
    "च": "ch",
    "छ": "chh",
    "ज": "j",
    "झ": "jh",
    "ञ": "ny",
    "ट": "T",
    "ठ": "Th",
    "ड": "D",
    "ढ": "Dh",
    "ण": "N",
    "त": "t",
    "थ": "th",
    "द": "d",
    "ध": "dh",
    "न": "n",
    "प": "p",
    "फ": "ph",
    "ब": "b",
    "भ": "bh",
    "म": "m",
    "य": "y",
    "र": "r",
    "ल": "l",
    "व": "v",
    "श": "sh",
    "ष": "sh",
    "स": "s",
    "ह": "h",
    "ळ": "L",
}

_INDEPENDENT_VOWELS: dict[str, str] = {
    "अ": "a",
    "आ": "aa",
    "इ": "i",
    "ई": "ii",
    "उ": "u",
    "ऊ": "uu",
    "ऋ": "ri",
    "ॠ": "rii",
    "ऌ": "li",
    "ए": "e",
    "ऐ": "ai",
    "ओ": "o",
    "औ": "au",
    "ऑ": "ao",
    "ऍ": "ae",
}

_MATRAS: dict[str, str] = {
    "ा": "aa",
    "ि": "i",
    "ी": "ii",
    "ु": "u",
    "ू": "uu",
    "ृ": "ri",
    "ॄ": "rii",
    "े": "e",
    "ै": "ai",
    "ो": "o",
    "ौ": "au",
    "ॉ": "ao",
    "ॅ": "ae",
    "ॆ": "e",
    "ॊ": "o",
}

_SPECIAL_CONJUNCT_PHONEMES: dict[tuple[str, str], tuple[str, ...]] = {
    ("क", "ष"): ("k", "sh"),
    ("त", "र"): ("t", "r"),
    ("ज", "ञ"): ("g", "y"),
    ("श", "र"): ("sh", "r"),
}

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_BILABIAL_STOPS = frozenset({"p", "ph", "b", "bh", "m"})
_VELAR_STOPS = frozenset({"k", "kh", "g", "gh", "q", "x", "G"})


@dataclass
class _AksharaUnit:
    consonants: list[str]
    vowel: str | None  # explicit vowel, None (inherent schwa candidate), or "" (halant killed)
    nasal: str | None = None  # "chandrabindu" | "anusvara" | "visarga"
    is_independent_vowel: bool = False
    keep_schwa: bool = False


def has_devanagari(text: str) -> bool:
    """Return True if text contains any Devanagari character."""
    return bool(_DEVANAGARI_RE.search(text))


def _segment_devanagari_word(word: str) -> list[_AksharaUnit]:
    """Parse a Devanagari word into phonological akshara units."""
    norm = unicodedata.normalize("NFC", word)
    units: list[_AksharaUnit] = []
    i = 0
    n = len(norm)

    def _read_consonant(idx: int) -> tuple[str | None, int, str | None]:
        ch = norm[idx]
        if ch in _NUKTA_CONSONANT_MAP:
            return _NUKTA_CONSONANT_MAP[ch], idx + 1, ch
        if ch in _CONSONANTS:
            if idx + 1 < n and norm[idx + 1] == NUKTA_CHAR:
                return _BASE_NUKTA_BY_CODEPOINT.get(ch, _CONSONANTS[ch]), idx + 2, ch
            return _CONSONANTS[ch], idx + 1, ch
        return None, idx, None

    while i < n:
        ch = norm[i]

        if ch in _INDEPENDENT_VOWELS:
            vowel = _INDEPENDENT_VOWELS[ch]
            i += 1
            nasal: str | None = None
            if i < n and norm[i] in (ANUSVARA_CHAR, CHANDRABINDU_CHAR, VISARGA_CHAR):
                nasal = (
                    "chandrabindu"
                    if norm[i] == CHANDRABINDU_CHAR
                    else ("anusvara" if norm[i] == ANUSVARA_CHAR else "visarga")
                )
                i += 1
            units.append(
                _AksharaUnit(
                    consonants=[],
                    vowel=vowel,
                    nasal=nasal,
                    is_independent_vowel=True,
                )
            )
            continue

        cons_ph, next_i, raw_cons = _read_consonant(i)
        if cons_ph is not None:
            cluster = [cons_ph]
            raw_cluster = [raw_cons or ""]
            i = next_i

            # Consume halant-joined conjunct consonants
            while i < n and norm[i] == HALANT_CHAR:
                i += 1
                if i < n:
                    next_ph, after_next, next_raw = _read_consonant(i)
                    if next_ph is not None:
                        if len(cluster) == 1 and (raw_cluster[-1], next_raw or "") in _SPECIAL_CONJUNCT_PHONEMES:
                            cluster = list(_SPECIAL_CONJUNCT_PHONEMES[(raw_cluster[-1], next_raw or "")])
                        else:
                            cluster.append(next_ph)
                        raw_cluster.append(next_raw or "")
                        i = after_next
                        continue
                # Trailing halant with no following consonant -> kill inherent schwa
                units.append(_AksharaUnit(consonants=cluster, vowel="", nasal=None))
                cluster = []
                break

            if not cluster:
                continue

            vowel_val: str | None = None
            if i < n and norm[i] in _MATRAS:
                vowel_val = _MATRAS[norm[i]]
                i += 1

            nasal = None
            while i < n and norm[i] in (ANUSVARA_CHAR, CHANDRABINDU_CHAR, VISARGA_CHAR):
                if norm[i] == CHANDRABINDU_CHAR:
                    nasal = "chandrabindu"
                elif norm[i] == ANUSVARA_CHAR:
                    nasal = "anusvara"
                else:
                    nasal = "visarga"
                i += 1

            units.append(_AksharaUnit(consonants=cluster, vowel=vowel_val, nasal=nasal))
            continue

        # Skip non-phonemic Devanagari punctuation/marks (e.g., avagraha, danda)
        i += 1

    return units


def _apply_schwa_deletion(units: list[_AksharaUnit]) -> None:
    """Apply Hindi Ohala-style schwa retention/deletion right-to-left."""
    n = len(units)
    if n == 0:
        return

    # Initialize explicit vs schwa-candidate units
    for idx, unit in enumerate(units):
        if unit.is_independent_vowel or (unit.vowel is not None):
            unit.keep_schwa = bool(unit.vowel)
        else:
            # Inherent schwa candidate
            unit.keep_schwa = True

    if n == 1:
        # Single-syllable word always keeps its inherent schwa unless halant-terminated
        if units[0].vowel is None:
            units[0].keep_schwa = True
        return

    # 1. Word-final position (k = n - 1)
    last = units[-1]
    if last.vowel is None and not last.is_independent_vowel:
        if len(last.consonants) >= 2 and last.consonants[-1] in {"r", "y", "l", "v"}:
            last.keep_schwa = True
        else:
            last.keep_schwa = False

    # 2. Word-initial position (k = 0) ALWAYS retains schwa
    if units[0].vowel is None:
        units[0].keep_schwa = True

    # 3. Medial positions right-to-left: k = n - 2 down to 1
    for k in range(n - 2, 0, -1):
        cur = units[k]
        if cur.vowel is not None or cur.is_independent_vowel:
            continue

        prev_u = units[k - 1]
        next_u = units[k + 1]

        # Conditions blocking syncope (retain schwa):
        # - Nasalized syllable
        if cur.nasal is not None:
            cur.keep_schwa = True
            continue
        # - Consonant cluster in current, previous, or next unit
        if len(cur.consonants) >= 2 or len(prev_u.consonants) >= 2 or len(next_u.consonants) >= 2:
            cur.keep_schwa = True
            continue
        # - Next syllable has NO audible vowel (was deleted or halant-killed)
        next_has_vowel = (
            next_u.is_independent_vowel
            or (next_u.vowel is not None and next_u.vowel != "")
            or next_u.keep_schwa
        )
        if not next_has_vowel:
            cur.keep_schwa = True
            continue
        # - Preserve schwa before 'y' glide when not an explicit suffix (e.g. रुपये)
        if next_u.consonants == ["y"] and k == n - 2:
            cur.keep_schwa = True
            continue

        # Otherwise delete medial schwa!
        cur.keep_schwa = False


def devanagari_word_to_phonemes(word: str) -> str:
    """Convert a single Devanagari word to clean phoneme tokens with schwa deletion."""
    units = _segment_devanagari_word(word)
    if not units:
        return ""

    _apply_schwa_deletion(units)

    phonemes: list[str] = []
    n = len(units)
    for idx, unit in enumerate(units):
        phonemes.extend(unit.consonants)

        vowel_ph: str | None = None
        if unit.vowel is not None:
            if unit.vowel != "":
                vowel_ph = unit.vowel
        elif unit.keep_schwa:
            vowel_ph = "a"

        if vowel_ph is not None:
            if unit.nasal == "chandrabindu":
                phonemes.append(f"{vowel_ph}~")
            elif unit.nasal == "anusvara":
                is_final = idx == n - 1
                next_unit = units[idx + 1] if idx + 1 < n else None
                if is_final or next_unit is None or not next_unit.consonants:
                    phonemes.append(f"{vowel_ph}~")
                else:
                    next_c = next_unit.consonants[0]
                    phonemes.append(vowel_ph)
                    if next_c in _BILABIAL_STOPS:
                        phonemes.append("m")
                    elif next_c in _VELAR_STOPS:
                        phonemes.append("ng")
                    else:
                        phonemes.append("n")
            elif unit.nasal == "visarga":
                phonemes.append(vowel_ph)
                phonemes.append("h")
            else:
                phonemes.append(vowel_ph)
        elif unit.nasal == "anusvara":
            phonemes.append("n")

    return " ".join(phonemes)


# --- Clean-room Roman-Hindi and English Fallback G2P ---
_ROMAN_HI_DIGRAPHS: tuple[tuple[str, str], ...] = (
    ("chh", "chh"),
    ("ksh", "k sh"),
    ("gya", "g y a"),
    ("kh", "kh"),
    ("gh", "gh"),
    ("ch", "ch"),
    ("jh", "jh"),
    ("th", "th"),
    ("dh", "dh"),
    ("ph", "ph"),
    ("bh", "bh"),
    ("sh", "sh"),
    ("ng", "ng"),
    ("aa", "aa"),
    ("ee", "ii"),
    ("ii", "ii"),
    ("oo", "uu"),
    ("uu", "uu"),
    ("ai", "ai"),
    ("au", "au"),
)

_ROMAN_CHAR_MAP: dict[str, str] = {
    "a": "a", "b": "b", "c": "k", "d": "d", "e": "e", "f": "f",
    "g": "g", "h": "h", "i": "i", "j": "j", "k": "k", "l": "l",
    "m": "m", "n": "n", "o": "o", "p": "p", "q": "q", "r": "r",
    "s": "s", "t": "t", "u": "u", "v": "v", "w": "v", "x": "k s",
    "y": "y", "z": "z",
}

_EN_DIGRAPHS: tuple[tuple[str, str], ...] = (
    ("tion", "sh a n"),
    ("sion", "zh a n"),
    ("ch", "ch"),
    ("sh", "sh"),
    ("th", "th"),
    ("ph", "f"),
    ("wh", "v"),
    ("qu", "k v"),
    ("ck", "k"),
    ("ng", "ng"),
    ("ee", "ii"),
    ("oo", "uu"),
    ("ea", "ii"),
    ("ai", "e"),
    ("oa", "o"),
    ("ou", "au"),
    ("au", "ao"),
)


def roman_word_to_phonemes(word: str) -> str:
    """Rule-based clean-room Roman-Hindi G2P fallback."""
    clean = re.sub(r"[^a-zA-Z]", "", word).lower()
    if not clean:
        return ""

    # Common word-final nasal suffixes in Roman Hindi (hain, mein, hoon, nahi)
    nasal_final = False
    if clean.endswith(("ain", "ein", "oon")) and len(clean) >= 3:
        clean = clean[:-1]
        nasal_final = True

    out: list[str] = []
    i = 0
    n = len(clean)
    while i < n:
        matched = False
        for pat, ph in _ROMAN_HI_DIGRAPHS:
            if clean.startswith(pat, i):
                out.extend(ph.split())
                i += len(pat)
                matched = True
                break
        if matched:
            continue
        ch = clean[i]
        if ch in _ROMAN_CHAR_MAP:
            out.extend(_ROMAN_CHAR_MAP[ch].split())
        i += 1

    if nasal_final and out:
        out[-1] = f"{out[-1]}~"
    return " ".join(out)


def english_word_to_phonemes(word: str) -> str:
    """Rule-based clean-room Indian-English G2P fallback."""
    clean = re.sub(r"[^a-zA-Z]", "", word).lower()
    if not clean:
        return ""

    # All-caps short acronyms passed directly to fallback
    if word.isupper() and 1 < len(word) <= 4:
        letter_map = {
            "a": "e", "b": "b ii", "c": "s ii", "d": "D ii", "e": "ii",
            "f": "e f", "g": "j ii", "h": "e ch", "i": "aa ii", "j": "j e",
            "k": "k e", "l": "e l", "m": "e m", "n": "e n", "o": "o",
            "p": "p ii", "q": "k y uu", "r": "aa r", "s": "e s", "t": "T ii",
            "u": "y uu", "v": "v ii", "w": "D a b l y uu", "x": "e k s",
            "y": "v aa ii", "z": "z e D",
        }
        parts = [letter_map[ch] for ch in clean if ch in letter_map]
        return " ".join(parts)

    out: list[str] = []
    i = 0
    n = len(clean)
    while i < n:
        # Silent trailing 'e' in CVCe words
        if i == n - 1 and clean[i] == "e" and n >= 4 and clean[i - 1] not in "aeiou":
            break
        matched = False
        for pat, ph in _EN_DIGRAPHS:
            if clean.startswith(pat, i):
                out.extend(ph.split())
                i += len(pat)
                matched = True
                break
        if matched:
            continue
        ch = clean[i]
        if ch == "c":
            next_ch = clean[i + 1] if i + 1 < n else ""
            out.append("s" if next_ch in {"e", "i", "y"} else "k")
        elif ch in _ROMAN_CHAR_MAP:
            out.extend(_ROMAN_CHAR_MAP[ch].split())
        i += 1
    return " ".join(out)


def text_to_phonemes(text: str, lang_hint: str = "hi_deva") -> str:
    """Convert a normalized token or multi-word phrase into space-separated phonemes."""
    if not text or not text.strip():
        return ""
    chunks: list[str] = []
    for tok in text.split():
        if has_devanagari(tok):
            ph = devanagari_word_to_phonemes(tok)
        elif lang_hint == "hi_roman":
            ph = roman_word_to_phonemes(tok)
        else:
            ph = english_word_to_phonemes(tok)
        if ph:
            chunks.append(ph)
    return " ".join(chunks)
