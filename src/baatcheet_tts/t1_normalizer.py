"""Baatcheet-TTS T1 Text Brain: Vol 1 §10 clean-room Hindi/Hinglish text normalizer."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Sequence
import unicodedata

from .exception_dict import DEFAULT_SEED_PATH, ExceptionDictionary
from .g2p_hi import has_devanagari, text_to_phonemes
from .numbers_hi import digits_to_hindi, expand_all_numbers

_EMOJI_RE = re.compile(
    "["
    "\U0001F1E0-\U0001F1FF"
    "\U0001F300-\U0001F5FF"
    "\U0001F600-\U0001F64F"
    "\U0001F680-\U0001F6FF"
    "\U0001F700-\U0001F77F"
    "\U0001F780-\U0001F7FF"
    "\U0001F800-\U0001F8FF"
    "\U0001F900-\U0001F9FF"
    "\U0001FA00-\U0001FAFF"
    "\u2600-\u27BF"
    "\u2300-\u23FF"
    "\u200D"
    "\uFE0E\uFE0F"
    "]+",
    flags=re.UNICODE,
)

_URL_RE = re.compile(r"(?:https?://|www\.)[^\s<>\"']+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")

_SENTINEL_URL_PREFIX = "\ue100URL"
_SENTINEL_EMAIL_PREFIX = "\ue100EMAIL"
_SENTINEL_SUFFIX = "\ue101"

_RAW_TOKEN_RE = re.compile(r"<pause>|\ue100(?:URL|EMAIL)\d+\ue101|\S+")
_TRAILING_PUNCT_RE = re.compile(r"^([\"'“‘(\[]*)(.*?)([,।?!;:\"'”’)\].]*)$")
_PURE_PUNCT_RE = re.compile(r"^[,।.?!;:\-—–/()\[\]\"'“”‘’]+$")

_TLD_SPOKEN_MAP: dict[str, str] = {
    "com": "कॉम",
    "in": "इन",
    "org": "ऑर्ग",
    "net": "नेट",
    "edu": "एड्यू",
    "gov": "गव",
    "co": "को",
    "io": "आई ओ",
    "ai": "ए आई",
}

_ENGLISH_BEFORE_ME: frozenset[str] = frozenset(
    {
        "call", "tell", "give", "send", "show", "ask", "help", "let", "for",
        "with", "to", "from", "at", "by", "about", "like", "trust", "believe",
        "excuse", "pardon", "follow", "remind", "ping", "text", "message",
    }
)

_ROMAN_HI_EXTRA_HINTS: frozenset[str] = frozenset(
    {
        "acha", "accha", "achha", "aaya", "aayi", "aaye", "baatcheet", "bhai", "behen",
        "bheja", "bheji", "bhejo", "bhejna", "bola", "boli", "bole",
        "batao", "batana", "chal", "chalo", "chalao", "chahiye", "dijiye", "dekho", "dekha",
        "dhanyawad", "diya", "diye", "gaya", "gayi", "gaye", "ghar", "haan", "hai", "hain", "hoon", "hum", "jao", "jana",
        "jara", "ji", "kab", "kaha", "kahan", "kaise", "kal", "kaam", "kar", "karo",
        "karna", "karni", "karne", "kholo", "kholna", "kijiye", "kitna", "kitne",
        "kuch", "kya", "kyun", "laga", "lagi", "lage", "lagao", "lekin", "liya", "liye",
        "maaf", "matlab", "mat", "mein", "mila", "mili",
        "mera", "meri", "mere", "milte", "milenge", "mujhe", "nahi", "nahin",
        "namak", "namaste", "paani", "paise", "parso", "pehle", "phir", "raha",
        "rahi", "rahe", "rakha", "rakho", "ruko", "sab", "sahi", "samajh", "samajhna", "shukriya",
        "subah", "shaam", "raat", "suna", "suno", "sunao", "theek", "thik", "thoda",
        "thodi", "tum", "waqt", "woh", "yaar", "yeh", "zara", "zaroor", "zaroori",
    }
)


@dataclass(frozen=True)
class TokenTag:
    """Per-token language/script detection and normalization trace."""

    token: str
    lang: str
    normalized: str
    phonemes: str
    from_exception: bool = False


@dataclass(frozen=True)
class PauseMarker:
    """Prosody/pause marker emitted at punctuation or digit-group boundaries."""

    index: int
    marker: str
    source_punct: str


@dataclass(frozen=True)
class T1NormalizationResult:
    """Output contract of the Baatcheet-TTS T1 Text Brain."""

    original_text: str
    normalized_text: str
    phonemes: str
    token_tags: tuple[TokenTag, ...]
    pause_markers: tuple[PauseMarker, ...]
    used_exceptions: tuple[str, ...]


def _domain_to_spoken(host: str) -> str:
    clean_host = host.lower().strip(".")
    if clean_host.startswith("www."):
        clean_host = clean_host[4:]
    parts = [p for p in clean_host.split(".") if p]
    if not parts:
        return "यू आर एल"
    spoken_parts: list[str] = []
    for part in parts:
        if part in _TLD_SPOKEN_MAP:
            spoken_parts.append(_TLD_SPOKEN_MAP[part])
        elif part.isdigit():
            spoken_parts.append(digits_to_hindi(part))
        else:
            spoken_parts.append(part)
    return " डॉट ".join(spoken_parts)


def _url_to_spoken(raw_url: str) -> str:
    stripped = re.sub(r"^https?://", "", raw_url, flags=re.IGNORECASE)
    host = stripped.split("/", 1)[0].split("?", 1)[0].split("#", 1)[0]
    host = host.split(":", 1)[0]
    if not host or not re.match(r"^[A-Za-z0-9.-]+$", host):
        return "यू आर एल"
    return _domain_to_spoken(host)


def _email_to_spoken(raw_email: str) -> str:
    local, _, domain = raw_email.partition("@")
    if not local or not domain:
        return "ईमेल"
    local_parts = re.findall(r"[A-Za-z]+|\d+", local)
    spoken_local: list[str] = []
    for part in local_parts:
        if part.isdigit():
            spoken_local.append(digits_to_hindi(part))
        else:
            spoken_local.append(part)
    return f"{' '.join(spoken_local)} एट {_domain_to_spoken(domain)}"


def _split_punctuation_preserving_exceptions(
    raw_tok: str,
    exc_dict: ExceptionDictionary,
) -> list[str]:
    if raw_tok == "<pause>" or _PURE_PUNCT_RE.match(raw_tok):
        return [raw_tok]
    if exc_dict.lookup(raw_tok) is not None:
        return [raw_tok]

    m = _TRAILING_PUNCT_RE.match(raw_tok)
    if not m:
        return [raw_tok]
    leading, core, trailing = m.group(1), m.group(2), m.group(3)
    if not core:
        return [raw_tok]

    out: list[str] = []
    if leading:
        out.extend(list(leading))

    # Keep dotted abbreviations like "Dr." or "Mrs." intact when followed by another punct (e.g. "Dr.,")
    if trailing.startswith(".") and exc_dict.lookup(core + ".") is not None:
        out.append(core + ".")
        rest = trailing[1:]
        if rest:
            out.extend(list(rest))
        return out

    # Handle slash- and hyphen-separated compound words (e.g. "हैं/है", "meeting-वीटिंग") cleanly
    # while leaving known hyphenated exceptions (like "Wi-Fi") intact above.
    if any(ch in core for ch in ("/", "-", "–", "—")) and core[0] not in "/-–—":
        sub_parts = [p for p in re.split(r"([/\-–—])", core) if p]
        out.extend(sub_parts)
    else:
        out.append(core)

    if trailing:
        out.extend(list(trailing))
    return out


class T1TextBrain:
    """Vol 1 §10 T1 Hindi/Hinglish text normalizer and G2P orchestrator (pure Python)."""

    def __init__(
        self,
        exception_dict: ExceptionDictionary | None = None,
        overlay_paths: Sequence[Path | str] | None = None,
    ) -> None:
        if exception_dict is not None:
            self.exception_dict = exception_dict
        else:
            self.exception_dict = ExceptionDictionary.from_files(
                seed_path=DEFAULT_SEED_PATH,
                overlay_paths=overlay_paths,
            )

    def detect_token_lang(
        self,
        token: str,
        prev_lang: str | None = None,
        prev_token: str | None = None,
    ) -> str:
        """Detect per-word script/language: hi_deva | hi_roman | en | punct | num | pause."""
        if token == "<pause>":
            return "pause"
        if _PURE_PUNCT_RE.match(token):
            return "punct"
        if token.isdigit():
            return "num"
        if has_devanagari(token):
            return "hi_deva"

        lowered = token.lower()
        # Context-sensitive disambiguation for "me" (Hindi 'में' vs English 'me')
        if lowered == "me":
            if prev_token and prev_token.lower() in _ENGLISH_BEFORE_ME:
                return "en"
            if prev_lang in {"hi_deva", "hi_roman"}:
                return "hi_roman"
            return "en"

        entry = self.exception_dict.lookup(token)
        if entry is not None:
            if entry.lang in {"hi_deva", "hi_roman", "en"}:
                return entry.lang

        if lowered in _ROMAN_HI_EXTRA_HINTS:
            return "hi_roman"

        return "en"

    def normalize(self, text: str) -> T1NormalizationResult:
        """Run the full 6-step Vol 1 §10 T1 normalization + G2P + prosody pipeline."""
        original = text if isinstance(text, str) else ""
        if not original or not original.strip():
            return T1NormalizationResult(
                original_text=original,
                normalized_text="",
                phonemes="",
                token_tags=(),
                pause_markers=(),
                used_exceptions=(),
            )

        # Step 1: Normalize Unicode, strip emojis safely, and protect URLs/emails.
        cleaned = unicodedata.normalize("NFC", original)
        cleaned = _EMOJI_RE.sub(" ", cleaned)

        protected_urls: list[str] = []
        protected_emails: list[str] = []

        def _protect_url(match: re.Match[str]) -> str:
            idx = len(protected_urls)
            protected_urls.append(match.group(0))
            return f" {_SENTINEL_URL_PREFIX}{idx}{_SENTINEL_SUFFIX} "

        def _protect_email(match: re.Match[str]) -> str:
            idx = len(protected_emails)
            protected_emails.append(match.group(0))
            return f" {_SENTINEL_EMAIL_PREFIX}{idx}{_SENTINEL_SUFFIX} "

        cleaned = _URL_RE.sub(_protect_url, cleaned)
        cleaned = _EMAIL_RE.sub(_protect_email, cleaned)
        cleaned = " ".join(cleaned.split())

        if not cleaned:
            return T1NormalizationResult(
                original_text=original,
                normalized_text="",
                phonemes="",
                token_tags=(),
                pause_markers=(),
                used_exceptions=(),
            )

        # Step 2: Expand numbers, currency, dates, times, phones/OTPs, percentages, units.
        expanded = expand_all_numbers(cleaned, pause_token="<pause>")

        # Restore protected URLs and emails into safe spoken forms.
        for idx, raw_url in enumerate(protected_urls):
            expanded = expanded.replace(
                f"{_SENTINEL_URL_PREFIX}{idx}{_SENTINEL_SUFFIX}",
                _url_to_spoken(raw_url),
            )
        for idx, raw_email in enumerate(protected_emails):
            expanded = expanded.replace(
                f"{_SENTINEL_EMAIL_PREFIX}{idx}{_SENTINEL_SUFFIX}",
                _email_to_spoken(raw_email),
            )
        expanded = " ".join(expanded.split())

        # Tokenize while preserving punctuation boundaries and dotted abbreviations.
        raw_tokens = _RAW_TOKEN_RE.findall(expanded)
        tokens: list[str] = []
        tight_hyphen_indices: set[int] = set()
        for rt in raw_tokens:
            split_toks = _split_punctuation_preserving_exceptions(rt, self.exception_dict)
            base_idx = len(tokens)
            # Mark intra-word hyphens/dashes (split from a single compound token like "meeting-वीटिंग")
            if len(split_toks) > 1:
                for off, st in enumerate(split_toks):
                    if st in {"-", "–", "—"} and 0 < off < len(split_toks) - 1:
                        tight_hyphen_indices.add(base_idx + off)
            tokens.extend(split_toks)

        # Step 3, 4, 5: Per-word lang detection -> Exception dict -> G2P phonemes.
        token_tags: list[TokenTag] = []
        pause_markers: list[PauseMarker] = []
        used_exceptions: list[str] = []
        seen_exceptions: set[str] = set()

        norm_parts: list[str] = []
        phoneme_parts: list[str] = []

        prev_lang: str | None = None
        prev_token: str | None = None

        for idx_tok, tok in enumerate(tokens):
            next_tok = tokens[idx_tok + 1] if idx_tok + 1 < len(tokens) else None
            lang = self.detect_token_lang(tok, prev_lang=prev_lang, prev_token=prev_token)
            if tok.lower() == "main" and next_tok is not None:
                next_lang = self.detect_token_lang(next_tok, prev_lang="hi_roman", prev_token=tok)
                if next_lang in {"hi_deva", "hi_roman"}:
                    lang = "hi_roman"

            if lang == "pause":
                idx_pos = len(token_tags)
                pause_markers.append(PauseMarker(index=idx_pos, marker="<pause>", source_punct="<pause>"))
                token_tags.append(
                    TokenTag(token=tok, lang="pause", normalized=",", phonemes="<pause>", from_exception=False)
                )
                norm_parts.append(",")
                phoneme_parts.append("<pause>")
                continue

            if lang == "punct":
                idx_pos = len(token_tags)
                if tok in {",", ";", ":", "-", "—", "–", "/"}:
                    marker = "<pause>"
                elif tok == "?":
                    marker = "<question>"
                elif tok in {"।", ".", "!"}:
                    marker = "<pause_long>"
                else:
                    marker = ""

                if marker:
                    pause_markers.append(PauseMarker(index=idx_pos, marker=marker, source_punct=tok))
                    phoneme_parts.append(marker)
                token_tags.append(
                    TokenTag(token=tok, lang="punct", normalized=tok, phonemes=marker, from_exception=False)
                )
                norm_parts.append(tok)
                continue

            # Contextual "me" mapped to Hindi 'में', and "main" to 'मैं' when tagged hi_roman
            if tok.lower() == "me" and lang == "hi_roman":
                entry = self.exception_dict.lookup("mein")
            elif tok.lower() == "main" and lang == "hi_roman":
                entry = self.exception_dict.lookup("main_hi") or None
                if entry is None:
                    from .exception_dict import ExceptionEntry
                    entry = ExceptionEntry(
                        token="main",
                        spoken="मैं",
                        phonemes="m ai~",
                        lang="hi_roman",
                        category="roman_hi",
                    )
            else:
                entry = self.exception_dict.lookup(tok)

            if entry is not None:
                spoken = entry.spoken
                ph = entry.phonemes if entry.phonemes else text_to_phonemes(spoken, lang_hint=entry.lang)
                from_exc = True
                if entry.token not in seen_exceptions:
                    seen_exceptions.add(entry.token)
                    used_exceptions.append(entry.token)
            else:
                spoken = tok
                ph = text_to_phonemes(spoken, lang_hint=lang)
                from_exc = False

            token_tags.append(
                TokenTag(
                    token=tok,
                    lang=lang,
                    normalized=spoken,
                    phonemes=ph,
                    from_exception=from_exc,
                )
            )
            norm_parts.append(spoken)
            if ph:
                phoneme_parts.append(ph)

            prev_lang = lang
            prev_token = tok

        # Step 6: Format clean normalized text with natural punctuation attachment.
        normalized_text = _join_normalized_tokens(norm_parts, tight_indices=tight_hyphen_indices)
        phonemes_str = " ".join(" ".join(phoneme_parts).split())

        return T1NormalizationResult(
            original_text=original,
            normalized_text=normalized_text,
            phonemes=phonemes_str,
            token_tags=tuple(token_tags),
            pause_markers=tuple(pause_markers),
            used_exceptions=tuple(used_exceptions),
        )


def _join_normalized_tokens(
    parts: Sequence[str],
    tight_indices: set[int] | None = None,
) -> str:
    """Join normalized tokens with clean spacing around punctuation."""
    out: list[str] = []
    attach_left = frozenset({",", ".", "।", "?", "!", ";", ":", ")", "]"})
    attach_right = frozenset({"(", "["})
    tight = tight_indices or set()
    glue_next = False

    for idx, part in enumerate(parts):
        if not part:
            continue
        if not out:
            out.append(part)
            continue
        if idx in tight:
            out[-1] = out[-1] + part
            glue_next = True
            continue
        if glue_next:
            out[-1] = out[-1] + part
            glue_next = False
            continue
        if part in attach_left:
            out[-1] = out[-1] + part
        elif out[-1] in attach_right:
            out[-1] = out[-1] + part
        elif part == "/":
            out.append("/")
        else:
            out.append(part)
    return " ".join(out)


_DEFAULT_BRAIN: T1TextBrain | None = None


def normalize_for_tts(text: str) -> T1NormalizationResult:
    """Convenience function using a cached default `T1TextBrain` instance."""
    global _DEFAULT_BRAIN
    if _DEFAULT_BRAIN is None:
        _DEFAULT_BRAIN = T1TextBrain()
    return _DEFAULT_BRAIN.normalize(text)
