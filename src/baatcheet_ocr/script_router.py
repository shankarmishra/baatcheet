"""Unicode script detection and language-pack router (PDF §3).

Classifies text lines into:
- Devanagari (hi/mr/mai)
- Latin (en/hinglish)
- Tamil (ta)
- Telugu (te)
- Mixed
- Unknown

Keeps script confidence strictly separate from OCR recognition confidence.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Sequence

from .contracts import ScriptType

# Lightweight offline lexicon purely for Hinglish routing hint (not translation/editing).
_HINGLISH_HINT_TOKENS = frozenset(
    {
        "aaj",
        "aap",
        "bhejo",
        "bhai",
        "dhanyawad",
        "ghar",
        "hai",
        "hain",
        "kaise",
        "kal",
        "karo",
        "kripya",
        "kya",
        "mera",
        "meri",
        "nahi",
        "namaste",
        "paise",
        "rupaye",
        "shaam",
        "subah",
        "tera",
        "teri",
        "theek",
        "yaar",
    }
)

_LATIN_WORD_RE = re.compile(r"[A-Za-z]+")

_SCRIPT_LANGUAGE_HINTS: dict[ScriptType, tuple[str, ...]] = {
    ScriptType.DEVANAGARI: ("hi", "mr", "mai"),
    ScriptType.LATIN: ("en",),
    ScriptType.TAMIL: ("ta",),
    ScriptType.TELUGU: ("te",),
    ScriptType.MIXED: (),
    ScriptType.UNKNOWN: (),
}

_SCRIPT_CANDIDATE_ENGINES: dict[ScriptType, tuple[str, ...]] = {
    ScriptType.DEVANAGARI: ("paddle_ppocrv5", "tesseract"),
    ScriptType.LATIN: ("paddle_ppocrv5", "tesseract"),
    ScriptType.TAMIL: ("paddle_ppocrv5", "tesseract"),
    ScriptType.TELUGU: ("paddle_ppocrv5", "tesseract"),
    ScriptType.MIXED: ("paddle_ppocrv5", "tesseract"),
    ScriptType.UNKNOWN: ("paddle_ppocrv5", "tesseract"),
}


def _classify_char_script(ch: str) -> ScriptType | None:
    """Return ScriptType for script-bearing characters, None for digits/punctuation/space."""
    code = ord(ch)
    category = unicodedata.category(ch)
    # Ignore whitespace, digits, punctuation, symbols, and format controls.
    if not category.startswith(("L", "M")):
        return None

    # Devanagari, Vedic Extensions, Devanagari Extended
    if (0x0900 <= code <= 0x097F) or (0x1CD0 <= code <= 0x1CFF) or (0xA8E0 <= code <= 0xA8FF):
        return ScriptType.DEVANAGARI
    # Tamil
    if 0x0B80 <= code <= 0x0BFF:
        return ScriptType.TAMIL
    # Telugu
    if 0x0C00 <= code <= 0x0C7F:
        return ScriptType.TELUGU
    # Basic Latin + Latin-1 Supplement / Latin Extended-A/B letters
    if (0x0041 <= code <= 0x005A) or (0x0061 <= code <= 0x007A) or (0x00C0 <= code <= 0x024F):
        return ScriptType.LATIN
    return ScriptType.UNKNOWN


@dataclass(frozen=True)
class ScriptDetection:
    """Script detection result for a single text snippet or line."""

    script: ScriptType
    script_confidence: float
    language_hints: tuple[str, ...]
    script_ratios: tuple[tuple[str, float], ...]
    candidate_engines: tuple[str, ...]
    route_notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "script": self.script.value,
            "script_confidence": round(self.script_confidence, 4),
            "language_hints": list(self.language_hints),
            "script_ratios": {k: round(v, 4) for k, v in self.script_ratios},
            "candidate_engines": list(self.candidate_engines),
            "route_notes": list(self.route_notes),
        }


@dataclass(frozen=True)
class LineScriptRoute:
    """Per-line script routing record."""

    line_index: int
    text: str
    detection: ScriptDetection

    def to_dict(self) -> dict[str, Any]:
        return {
            "line_index": self.line_index,
            "detection": self.detection.to_dict(),
        }


@dataclass(frozen=True)
class ScriptRoutingResult:
    """Document-level and line-level script routing metadata."""

    document_script: ScriptType
    document_script_confidence: float
    line_routes: tuple[LineScriptRoute, ...]
    requested_languages: tuple[str, ...]
    candidate_language_packs: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "document_script": self.document_script.value,
            "document_script_confidence": round(self.document_script_confidence, 4),
            "requested_languages": list(self.requested_languages),
            "candidate_language_packs": list(self.candidate_language_packs),
            "line_routes": [lr.to_dict() for lr in self.line_routes],
        }


class ScriptRouter:
    """Routes text and language hints to appropriate offline OCR model packs."""

    def __init__(self, dominant_threshold: float = 0.85, min_secondary_ratio: float = 0.12) -> None:
        self.dominant_threshold = dominant_threshold
        self.min_secondary_ratio = min_secondary_ratio

    def _has_hinglish_hint(self, text: str) -> bool:
        tokens = {match.group(0).lower() for match in _LATIN_WORD_RE.finditer(text)}
        return bool(tokens & _HINGLISH_HINT_TOKENS)

    def detect_text(self, text: str) -> ScriptDetection:
        """Classify a string into a ScriptType with separate script_confidence."""
        counts: dict[ScriptType, int] = {}
        total_letters = 0

        for ch in text:
            script = _classify_char_script(ch)
            if script is None:
                continue
            counts[script] = counts.get(script, 0) + 1
            total_letters += 1

        if total_letters == 0:
            return ScriptDetection(
                script=ScriptType.UNKNOWN,
                script_confidence=0.0,
                language_hints=(),
                script_ratios=(),
                candidate_engines=_SCRIPT_CANDIDATE_ENGINES[ScriptType.UNKNOWN],
                route_notes=("No script-bearing letters detected (digits/punctuation/empty).",),
            )

        sorted_counts = sorted(counts.items(), key=lambda item: item[1], reverse=True)
        ratios = tuple((s.value, c / total_letters) for s, c in sorted_counts)
        known_scripts = [(s, c / total_letters) for s, c in sorted_counts if s is not ScriptType.UNKNOWN]
        notes: list[str] = []

        if not known_scripts:
            return ScriptDetection(
                script=ScriptType.UNKNOWN,
                script_confidence=0.0,
                language_hints=(),
                script_ratios=ratios,
                candidate_engines=_SCRIPT_CANDIDATE_ENGINES[ScriptType.UNKNOWN],
                route_notes=("Only unsupported/unknown Unicode script characters detected.",),
            )

        top_script, top_ratio = known_scripts[0]
        secondary_scripts = [
            (s, r) for s, r in known_scripts[1:] if r >= self.min_secondary_ratio
        ]

        if secondary_scripts and top_ratio < self.dominant_threshold:
            hints_list: list[str] = []
            for script, _ in [known_scripts[0], *secondary_scripts]:
                for lang in _SCRIPT_LANGUAGE_HINTS.get(script, ()):
                    if lang not in hints_list:
                        hints_list.append(lang)
            if (
                ScriptType.DEVANAGARI in {s for s, _ in known_scripts}
                and ScriptType.LATIN in {s for s, _ in known_scripts}
            ) or self._has_hinglish_hint(text):
                if "hinglish" not in hints_list:
                    hints_list.append("hinglish")
            combined_ratio = sum(r for _, r in known_scripts)
            notes.append(
                "Mixed script detected; route to multi-script comparison rather than forcing one language."
            )
            return ScriptDetection(
                script=ScriptType.MIXED,
                script_confidence=round(min(1.0, combined_ratio), 4),
                language_hints=tuple(hints_list),
                script_ratios=ratios,
                candidate_engines=_SCRIPT_CANDIDATE_ENGINES[ScriptType.MIXED],
                route_notes=tuple(notes),
            )

        hints = list(_SCRIPT_LANGUAGE_HINTS.get(top_script, ()))
        if top_script is ScriptType.LATIN and self._has_hinglish_hint(text):
            hints.append("hinglish")
            notes.append("Romanized Hinglish hint tokens present; preserve original Latin script.")

        return ScriptDetection(
            script=top_script,
            script_confidence=round(top_ratio, 4),
            language_hints=tuple(hints),
            script_ratios=ratios,
            candidate_engines=_SCRIPT_CANDIDATE_ENGINES[top_script],
            route_notes=tuple(notes),
        )

    def route_lines(
        self,
        lines: Sequence[str],
        requested_languages: Sequence[str] = (),
    ) -> ScriptRoutingResult:
        """Route each line and compute document-level script routing summary."""
        req_langs = tuple(lang.strip().lower() for lang in requested_languages if lang.strip())
        line_routes = tuple(
            LineScriptRoute(line_index=idx, text=line, detection=self.detect_text(line))
            for idx, line in enumerate(lines)
        )

        combined_text = "\n".join(lines)
        doc_detection = self.detect_text(combined_text)

        line_scripts = {
            lr.detection.script
            for lr in line_routes
            if lr.detection.script is not ScriptType.UNKNOWN
        }
        if ScriptType.MIXED in line_scripts or len(line_scripts) > 1:
            document_script = ScriptType.MIXED
            # Confidence reflects proportion of line routes with a known script.
            known_lines = sum(
                1 for lr in line_routes if lr.detection.script is not ScriptType.UNKNOWN
            )
            document_script_confidence = (
                round(known_lines / len(line_routes), 4) if line_routes else 0.0
            )
        else:
            document_script = doc_detection.script
            document_script_confidence = doc_detection.script_confidence

        packs: list[str] = []
        for lang in req_langs:
            if lang not in packs:
                packs.append(lang)
        for lang in doc_detection.language_hints:
            if lang not in packs:
                packs.append(lang)
        for lr in line_routes:
            for lang in lr.detection.language_hints:
                if lang not in packs:
                    packs.append(lang)

        return ScriptRoutingResult(
            document_script=document_script,
            document_script_confidence=document_script_confidence,
            line_routes=line_routes,
            requested_languages=req_langs,
            candidate_language_packs=tuple(packs),
        )

    def infer_hint_from_languages(self, requested_languages: Sequence[str]) -> ScriptType:
        """Pre-recognition script hint derived strictly from requested language codes."""
        scripts: set[ScriptType] = set()
        for raw_lang in requested_languages:
            lang = raw_lang.strip().lower()
            if lang in {"hi", "hin", "mr", "mar", "mai", "devanagari"}:
                scripts.add(ScriptType.DEVANAGARI)
            elif lang in {"en", "eng", "hinglish", "latin"}:
                scripts.add(ScriptType.LATIN)
            elif lang in {"ta", "tam", "tamil"}:
                scripts.add(ScriptType.TAMIL)
            elif lang in {"te", "tel", "telugu"}:
                scripts.add(ScriptType.TELUGU)

        if not scripts:
            return ScriptType.UNKNOWN
        if len(scripts) > 1:
            return ScriptType.MIXED
        return next(iter(scripts))
