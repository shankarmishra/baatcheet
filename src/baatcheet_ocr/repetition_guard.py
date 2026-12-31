"""Repetition-loop guard, Devanagari hard-pair auditor, and OCR metrics.

Designed for Baatcheet-DocGraph v1 hybrid routing:
- Detects autoregressive VLM repetition loops on faded thermal receipts or
  noisy crops and recommends immediate fallback to the PP-OCRv5 CTC line engine.
- Normalizes Devanagari NFC / halant / nukta representations non-destructively
  (never mutates immutable raw_text).
- Audits classic Devanagari look-alike confusions (बा↔वा, घ↔ध, म↔भ, द↔ध, ड↔ड़,
  ढ↔ढ़) and conjuncts (क्ष, त्र, ज्ञ, त्त, श्र) plus dense matras (ि ी ु ू े ै ं).
- Pure-Python deterministic CER, WER, Exact-Line, chrF++, and Field-EM scorers.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

# Precomposed nukta codepoints normalized canonically to decomposed base+nukta
# when comparing or folded uniformly under NFC + explicit table so comparisons
# match regardless of font/IME encoding choice.
_NUKTA_CANONICAL_MAP: dict[str, str] = {
    "\u0958": "\u0915\u093c",  # क़
    "\u0959": "\u0916\u093c",  # ख़
    "\u095a": "\u0917\u093c",  # ग़
    "\u095b": "\u091c\u093c",  # ज़
    "\u095c": "\u0921\u093c",  # ड़
    "\u095d": "\u0922\u093c",  # ढ़
    "\u095e": "\u092b\u093c",  # फ़
    "\u095f": "\u092f\u093c",  # य़
}

_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")
_MULTI_HALANT_RE = re.compile(r"\u094d{2,}")
_MULTI_NUKTA_RE = re.compile(r"\u093c{2,}")
_WHITESPACE_RE = re.compile(r"\s+")
_PUNCT_BORDER_RE = re.compile(r"^[\s।,.;:!?'\"()\[\]{}\-–—]+|[\s।,.;:!?'\"()\[\]{}\-–—]+$")

# Classic Devanagari visually confusable character/syllable pairs.
DEVANAGARI_HARD_PAIRS: tuple[tuple[str, str], ...] = (
    ("बा", "वा"),
    ("ब", "व"),
    ("घ", "ध"),
    ("म", "भ"),
    ("द", "ध"),
    ("ड", "ड़"),
    ("ढ", "ढ़"),
    ("ज", "ज़"),
    ("फ", "फ़"),
    ("क", "क़"),
    ("ख", "ख़"),
    ("ग", "ग़"),
    ("प", "य"),
    ("ट", "ठ"),
)

DEVANAGARI_CONJUNCTS: tuple[str, ...] = (
    "क्ष",
    "त्र",
    "ज्ञ",
    "त्त",
    "श्र",
    "द्ध",
    "क्त",
    "प्र",
    "क्र",
    "स्थ",
)

DEVANAGARI_MATRAS: tuple[str, ...] = (
    "\u093f",  # ि
    "\u0940",  # ी
    "\u0941",  # ु
    "\u0942",  # ू
    "\u0947",  # े
    "\u0948",  # ै
    "\u0902",  # ं
    "\u0901",  # ँ
    "\u0943",  # ृ
)

_NUKTA_SIGN = "\u093c"
_HALANT_SIGN = "\u094d"
_SEPARATOR_CHARS = set("-_=*#.~|/\\—–•·")


def normalize_devanagari(
    text: str,
    *,
    strip_zero_width: bool = True,
    collapse_whitespace: bool = True,
    canonical_nukta: bool = True,
    casefold_latin: bool = False,
) -> str:
    """Non-destructive NFC + halant + nukta normalizer for Devanagari/HI+EN text."""
    if not text:
        return ""
    out = unicodedata.normalize("NFC", text)
    if canonical_nukta:
        out = "".join(_NUKTA_CANONICAL_MAP.get(ch, ch) for ch in out)
    if strip_zero_width:
        out = _ZERO_WIDTH_RE.sub("", out)
    out = _MULTI_HALANT_RE.sub(_HALANT_SIGN, out)
    out = _MULTI_NUKTA_RE.sub(_NUKTA_SIGN, out)
    if collapse_whitespace:
        out = _WHITESPACE_RE.sub(" ", out).strip()
    if casefold_latin:
        out = out.lower()
    return out


def _canonical_pair_key(a: str, b: str) -> str:
    na = normalize_devanagari(a)
    nb = normalize_devanagari(b)
    return f"{na}<->{nb}"


_NORMALIZED_HARD_PAIR_SET: frozenset[tuple[str, str]] = frozenset(
    (normalize_devanagari(a), normalize_devanagari(b)) for a, b in DEVANAGARI_HARD_PAIRS
) | frozenset(
    (normalize_devanagari(b), normalize_devanagari(a)) for a, b in DEVANAGARI_HARD_PAIRS
)


@dataclass(frozen=True)
class RepeatedSpan:
    """Detected repetition anomaly inside an autoregressive VLM output."""

    kind: str  # "word_ngram_cycle" | "char_ngram_cycle" | "char_run" | "diversity_collapse"
    pattern: str
    repeat_count: int
    start: int
    end: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "pattern": self.pattern,
            "repeat_count": self.repeat_count,
            "start": self.start,
            "end": self.end,
        }


@dataclass(frozen=True)
class RepetitionGuardReport:
    """Outcome of scanning OCR/VLM text for repetition loops."""

    is_looping: bool
    recommended_fallback: str | None
    severity: str  # "none" | "low" | "high" | "critical"
    reasons: tuple[str, ...]
    repeated_spans: tuple[RepeatedSpan, ...]
    unique_token_ratio: float
    max_consecutive_ngram_repeats: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_looping": self.is_looping,
            "recommended_fallback": self.recommended_fallback,
            "severity": self.severity,
            "reasons": list(self.reasons),
            "repeated_spans": [s.to_dict() for s in self.repeated_spans],
            "unique_token_ratio": round(self.unique_token_ratio, 4),
            "max_consecutive_ngram_repeats": self.max_consecutive_ngram_repeats,
        }


def _find_word_ngram_cycles(
    tokens: Sequence[str],
    *,
    max_ngram: int,
    min_repeats: int,
) -> list[RepeatedSpan]:
    spans: list[RepeatedSpan] = []
    n_tok = len(tokens)
    seen_ranges: list[tuple[int, int]] = []
    for n in range(1, min(max_ngram, n_tok // min_repeats) + 1):
        i = 0
        while i + n * min_repeats <= n_tok:
            pat = tokens[i : i + n]
            reps = 1
            while i + (reps + 1) * n <= n_tok and tokens[i + reps * n : i + (reps + 1) * n] == pat:
                reps += 1
            if reps >= min_repeats:
                end = i + reps * n
                # Skip sub-spans already covered by a wider/earlier loop.
                if not any(s <= i and end <= e for s, e in seen_ranges):
                    seen_ranges.append((i, end))
                    spans.append(
                        RepeatedSpan(
                            kind="word_ngram_cycle",
                            pattern=" ".join(pat),
                            repeat_count=reps,
                            start=i,
                            end=end,
                        )
                    )
                i = end
            else:
                i += 1
    return spans


def _find_char_ngram_cycles(
    compact: str,
    *,
    min_period: int = 2,
    max_period: int = 24,
    min_repeats: int = 4,
    min_covered_chars: int = 12,
) -> list[RepeatedSpan]:
    spans: list[RepeatedSpan] = []
    n = len(compact)
    if n < min_period * min_repeats:
        return spans
    i = 0
    while i < n:
        matched = False
        for p in range(min_period, min(max_period, (n - i) // min_repeats) + 1):
            pat = compact[i : i + p]
            if not pat or all(ch in _SEPARATOR_CHARS for ch in pat):
                continue
            reps = 1
            while i + (reps + 1) * p <= n and compact[i + reps * p : i + (reps + 1) * p] == pat:
                reps += 1
            if reps >= min_repeats and reps * p >= min_covered_chars:
                spans.append(
                    RepeatedSpan(
                        kind="char_ngram_cycle",
                        pattern=pat,
                        repeat_count=reps,
                        start=i,
                        end=i + reps * p,
                    )
                )
                i += reps * p
                matched = True
                break
        if not matched:
            i += 1
    return spans


def _find_char_runs(text: str, *, min_run: int = 8) -> list[RepeatedSpan]:
    spans: list[RepeatedSpan] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        j = i + 1
        while j < n and text[j] == ch:
            j += 1
        length = j - i
        if length >= min_run and not ch.isspace():
            # Allow long receipt divider rules made of dashes/underscores/equals up to 48 chars.
            if ch in _SEPARATOR_CHARS and length <= 48:
                i = j
                continue
            spans.append(
                RepeatedSpan(
                    kind="char_run",
                    pattern=ch,
                    repeat_count=length,
                    start=i,
                    end=j,
                )
            )
        i = j
    return spans


def detect_repetition_loop(
    text: str,
    *,
    max_word_ngram: int = 8,
    min_word_repeats: int = 3,
    min_char_run: int = 8,
    low_diversity_min_tokens: int = 18,
    low_diversity_threshold: float = 0.28,
    fallback_engine: str = "pp_ocrv5_ctc",
) -> RepetitionGuardReport:
    """Detect autoregressive VLM repetition loops and signal CTC fallback.

    Specifically tuned to avoid false positives on valid thermal receipt rules
    (e.g. ``------------------------``) while catching word/line cycles,
    spaceless Devanagari/currency loops, single-character runaways, and token
    diversity collapse.
    """
    norm = normalize_devanagari(text)
    if not norm:
        return RepetitionGuardReport(
            is_looping=False,
            recommended_fallback=None,
            severity="none",
            reasons=(),
            repeated_spans=(),
            unique_token_ratio=1.0,
            max_consecutive_ngram_repeats=1,
        )

    # Filter pure separator tokens before word-cycle / diversity analysis.
    raw_tokens = norm.split()
    content_tokens = [t for t in raw_tokens if not all(ch in _SEPARATOR_CHARS for ch in t)]
    unique_ratio = (
        len(set(content_tokens)) / len(content_tokens) if content_tokens else 1.0
    )

    spans: list[RepeatedSpan] = []
    reasons: list[str] = []

    # 1. Word n-gram consecutive cycles (use tighter threshold for 1-gram vs multi-gram).
    word_spans = _find_word_ngram_cycles(
        content_tokens,
        max_ngram=max_word_ngram,
        min_repeats=min_word_repeats,
    )
    # Require >=4 repeats for single identical short digits/tokens to avoid normal bill rows like "1 1 1".
    filtered_word_spans = [
        s
        for s in word_spans
        if not (len(s.pattern.split()) == 1 and s.repeat_count < 4 and len(s.pattern) <= 2)
    ]
    if filtered_word_spans:
        spans.extend(filtered_word_spans)
        top = max(filtered_word_spans, key=lambda s: s.repeat_count)
        reasons.append(
            f"Word n-gram cycle detected: '{top.pattern}' repeated {top.repeat_count}x consecutively."
        )

    # 2. Compact (spaceless) character n-gram cycles (catches Devanagari & ₹10.00₹10.00 loops).
    compact = re.sub(r"\s+", "", norm)
    char_cycles = _find_char_ngram_cycles(compact)
    if char_cycles:
        spans.extend(char_cycles)
        top = max(char_cycles, key=lambda s: s.repeat_count)
        reasons.append(
            f"Character n-gram cycle detected: '{top.pattern}' repeated {top.repeat_count}x."
        )

    # 3. Single-character runaway runs.
    char_runs = _find_char_runs(norm, min_run=min_char_run)
    if char_runs:
        spans.extend(char_runs)
        top = max(char_runs, key=lambda s: s.repeat_count)
        reasons.append(
            f"Single-character runaway run detected: '{top.pattern}' x{top.repeat_count}."
        )

    # 4. Token-diversity collapse on long sequences.
    if len(content_tokens) >= low_diversity_min_tokens and unique_ratio < low_diversity_threshold:
        spans.append(
            RepeatedSpan(
                kind="diversity_collapse",
                pattern="<low_unique_ratio>",
                repeat_count=len(content_tokens),
                start=0,
                end=len(content_tokens),
            )
        )
        reasons.append(
            f"Token diversity collapse: unique_token_ratio={unique_ratio:.3f} across {len(content_tokens)} tokens."
        )

    max_rep = max((s.repeat_count for s in spans if s.kind != "diversity_collapse"), default=1)
    is_looping = bool(reasons)
    if not is_looping:
        severity = "none"
    elif len(reasons) >= 2 or max_rep >= 6:
        severity = "critical"
    elif max_rep >= 4:
        severity = "high"
    else:
        severity = "low"

    return RepetitionGuardReport(
        is_looping=is_looping,
        recommended_fallback=fallback_engine if is_looping else None,
        severity=severity,
        reasons=tuple(reasons),
        repeated_spans=tuple(spans),
        unique_token_ratio=unique_ratio,
        max_consecutive_ngram_repeats=max_rep,
    )


def _levenshtein_distance(seq_a: Sequence[Any], seq_b: Sequence[Any]) -> int:
    n, m = len(seq_a), len(seq_b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    curr = [0] * (m + 1)
    for i in range(1, n + 1):
        curr[0] = i
        a_i = seq_a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if a_i == seq_b[j - 1] else 1
            curr[j] = min(
                prev[j] + 1,      # deletion
                curr[j - 1] + 1,  # insertion
                prev[j - 1] + cost,  # substitution
            )
        prev, curr = curr, prev
    return prev[m]


def _levenshtein_ops(ref: str, hyp: str) -> list[tuple[str, str, str]]:
    """Return minimal edit operations (op, ref_ch, hyp_ch) between strings."""
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        ri = ref[i - 1]
        for j in range(1, m + 1):
            hj = hyp[j - 1]
            cost = 0 if ri == hj else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)

    ops: list[tuple[str, str, str]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (0 if ref[i - 1] == hyp[j - 1] else 1):
            op = "eq" if ref[i - 1] == hyp[j - 1] else "sub"
            ops.append((op, ref[i - 1], hyp[j - 1]))
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(("del", ref[i - 1], ""))
            i -= 1
        else:
            ops.append(("ins", "", hyp[j - 1]))
            j -= 1
    ops.reverse()
    return ops


@dataclass(frozen=True)
class ConfusionAuditReport:
    """Devanagari look-alike confusion, nukta, conjunct, and matra audit."""

    hard_pair_confusions: dict[str, int]
    character_confusion_matrix: dict[str, int]
    nukta_errors: int
    conjunct_ref_counts: dict[str, int]
    conjunct_preserved_counts: dict[str, int]
    matra_ref_count: int
    matra_error_count: int

    @property
    def conjunct_recall(self) -> float | None:
        total = sum(self.conjunct_ref_counts.values())
        if total == 0:
            return None
        return sum(self.conjunct_preserved_counts.values()) / total

    @property
    def matra_accuracy(self) -> float | None:
        if self.matra_ref_count == 0:
            return None
        return max(0.0, 1.0 - self.matra_error_count / self.matra_ref_count)

    def to_dict(self) -> dict[str, Any]:
        return {
            "hard_pair_confusions": dict(sorted(self.hard_pair_confusions.items())),
            "character_confusion_matrix": dict(sorted(self.character_confusion_matrix.items())),
            "nukta_errors": self.nukta_errors,
            "conjunct_ref_counts": dict(sorted(self.conjunct_ref_counts.items())),
            "conjunct_preserved_counts": dict(sorted(self.conjunct_preserved_counts.items())),
            "conjunct_recall": (
                round(self.conjunct_recall, 4) if self.conjunct_recall is not None else None
            ),
            "matra_ref_count": self.matra_ref_count,
            "matra_error_count": self.matra_error_count,
            "matra_accuracy": (
                round(self.matra_accuracy, 4) if self.matra_accuracy is not None else None
            ),
        }


def audit_devanagari_confusions(
    reference: str,
    hypothesis: str,
    *,
    normalize: bool = True,
) -> ConfusionAuditReport:
    """Audit Devanagari hard look-alikes, nukta drops, conjuncts, and matras."""
    ref = normalize_devanagari(reference) if normalize else reference
    hyp = normalize_devanagari(hypothesis) if normalize else hypothesis

    ops = _levenshtein_ops(ref, hyp)
    hard_pairs: Counter[str] = Counter()
    char_matrix: Counter[str] = Counter()
    nukta_errors = 0
    matra_ref = sum(1 for ch in ref if ch in DEVANAGARI_MATRAS)
    matra_errs = 0

    for op, r_ch, h_ch in ops:
        if op == "eq":
            continue
        if op == "sub":
            char_matrix[f"{r_ch}->{h_ch}"] += 1
            if (r_ch, h_ch) in _NORMALIZED_HARD_PAIR_SET:
                hard_pairs[f"{r_ch}->{h_ch}"] += 1
            if r_ch in DEVANAGARI_MATRAS or h_ch in DEVANAGARI_MATRAS:
                matra_errs += 1
            if r_ch == _NUKTA_SIGN or h_ch == _NUKTA_SIGN:
                nukta_errors += 1
        elif op == "del":
            if r_ch == _NUKTA_SIGN:
                nukta_errors += 1
                char_matrix[f"{_NUKTA_SIGN}->∅"] += 1
            if r_ch in DEVANAGARI_MATRAS:
                matra_errs += 1
        elif op == "ins":
            if h_ch == _NUKTA_SIGN:
                nukta_errors += 1
                char_matrix[f"∅->{_NUKTA_SIGN}"] += 1

    # Also detect syllable-level hard pair swaps like बा↔वा and nukta ड↔ड़ / ढ↔ढ़.
    for a, b in DEVANAGARI_HARD_PAIRS:
        na, nb = normalize_devanagari(a), normalize_devanagari(b)
        if len(na) == 1 and len(nb) == 1:
            continue
        if na == nb:
            continue
        ref_a = ref.count(na)
        hyp_a = hyp.count(na)
        ref_b = ref.count(nb)
        hyp_b = hyp.count(nb)
        if ref_a > hyp_a and hyp_b > ref_b:
            swaps = min(ref_a - hyp_a, hyp_b - ref_b)
            hard_pairs[f"{na}->{nb}"] += swaps
        if ref_b > hyp_b and hyp_a > ref_a:
            swaps = min(ref_b - hyp_b, hyp_a - ref_a)
            hard_pairs[f"{nb}->{na}"] += swaps

    conj_ref: dict[str, int] = {}
    conj_ok: dict[str, int] = {}
    for conj in DEVANAGARI_CONJUNCTS:
        nconj = normalize_devanagari(conj)
        c_ref = ref.count(nconj)
        if c_ref > 0:
            conj_ref[conj] = c_ref
            conj_ok[conj] = min(c_ref, hyp.count(nconj))

    return ConfusionAuditReport(
        hard_pair_confusions=dict(hard_pairs),
        character_confusion_matrix=dict(char_matrix),
        nukta_errors=nukta_errors,
        conjunct_ref_counts=conj_ref,
        conjunct_preserved_counts=conj_ok,
        matra_ref_count=matra_ref,
        matra_error_count=matra_errs,
    )


def compute_cer(reference: str, hypothesis: str, *, normalize: bool = True) -> float:
    """Character Error Rate (edit distance / len(reference))."""
    ref = normalize_devanagari(reference) if normalize else reference
    hyp = normalize_devanagari(hypothesis) if normalize else hypothesis
    if not ref:
        return 0.0 if not hyp else 1.0
    return _levenshtein_distance(ref, hyp) / len(ref)


def compute_wer(reference: str, hypothesis: str, *, normalize: bool = True) -> float:
    """Word Error Rate (word edit distance / len(reference words))."""
    ref = normalize_devanagari(reference) if normalize else reference
    hyp = normalize_devanagari(hypothesis) if normalize else hypothesis
    ref_words = ref.split()
    hyp_words = hyp.split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    return _levenshtein_distance(ref_words, hyp_words) / len(ref_words)


def compute_exact_line(reference: str, hypothesis: str, *, normalize: bool = True) -> bool:
    """Exact line match after optional non-destructive Devanagari normalization."""
    ref = normalize_devanagari(reference) if normalize else reference
    hyp = normalize_devanagari(hypothesis) if normalize else hypothesis
    return ref == hyp


def _ngrams(seq: Sequence[Any], n: int) -> Counter[tuple[Any, ...]]:
    if len(seq) < n:
        return Counter()
    return Counter(tuple(seq[i : i + n]) for i in range(len(seq) - n + 1))


def compute_chrf_pp(
    reference: str,
    hypothesis: str,
    *,
    char_order: int = 6,
    word_order: int = 2,
    beta: float = 2.0,
    normalize: bool = True,
) -> float:
    """Pure-Python chrF++ (Popović 2017) on [0.0, 100.0] scale."""
    ref = normalize_devanagari(reference) if normalize else reference
    hyp = normalize_devanagari(hypothesis) if normalize else hypothesis
    if not ref and not hyp:
        return 100.0
    if not ref or not hyp:
        return 0.0

    ref_chars = list(ref.replace(" ", ""))
    hyp_chars = list(hyp.replace(" ", ""))
    ref_words = [_PUNCT_BORDER_RE.sub("", w) for w in ref.split()]
    ref_words = [w for w in ref_words if w]
    hyp_words = [_PUNCT_BORDER_RE.sub("", w) for w in hyp.split()]
    hyp_words = [w for w in hyp_words if w]

    beta_sq = beta * beta
    f_scores: list[float] = []

    def _order_fbeta(ref_seq: Sequence[Any], hyp_seq: Sequence[Any], order: int) -> None:
        for n in range(1, order + 1):
            r_ng = _ngrams(ref_seq, n)
            h_ng = _ngrams(hyp_seq, n)
            if not r_ng:
                continue
            overlap = sum((r_ng & h_ng).values())
            r_tot = sum(r_ng.values())
            h_tot = sum(h_ng.values())
            prec = overlap / h_tot if h_tot > 0 else 0.0
            rec = overlap / r_tot if r_tot > 0 else 0.0
            denom = beta_sq * prec + rec
            f_val = (1.0 + beta_sq) * prec * rec / denom if denom > 0 else 0.0
            f_scores.append(f_val)

    _order_fbeta(ref_chars, hyp_chars, char_order)
    _order_fbeta(ref_words, hyp_words, word_order)
    if not f_scores:
        return 0.0
    return 100.0 * (sum(f_scores) / len(f_scores))


def compute_field_em(
    gold_fields: Mapping[str, str],
    pred_fields: Mapping[str, str],
    *,
    normalize: bool = True,
) -> dict[str, Any]:
    """Compute Exact Match (EM) over structured key-value fields."""
    if not gold_fields:
        return {"field_em": None, "matched": 0, "total": 0, "per_field": {}}
    per_field: dict[str, dict[str, Any]] = {}
    matched = 0
    for key, gold_val in gold_fields.items():
        pred_val = pred_fields.get(key, "")
        g_norm = normalize_devanagari(str(gold_val)) if normalize else str(gold_val)
        p_norm = normalize_devanagari(str(pred_val)) if normalize else str(pred_val)
        ok = g_norm == p_norm
        if ok:
            matched += 1
        per_field[key] = {"gold": g_norm, "pred": p_norm, "exact_match": ok}
    return {
        "field_em": matched / len(gold_fields),
        "matched": matched,
        "total": len(gold_fields),
        "per_field": per_field,
    }


def evaluate_predictions(
    pairs: Sequence[tuple[str, str]],
    *,
    normalize: bool = True,
) -> dict[str, Any]:
    """Aggregate CER, WER, chrF++, Exact-Line, Repetition-Loop Rate, & Confusions."""
    if not pairs:
        return {
            "count": 0,
            "cer": None,
            "wer": None,
            "chrf_pp": None,
            "exact_line_rate": None,
            "repetition_loop_rate": None,
            "hard_pair_confusions": {},
            "nukta_errors": 0,
            "conjunct_recall": None,
            "matra_accuracy": None,
        }

    total_char_dist = 0
    total_ref_chars = 0
    total_word_dist = 0
    total_ref_words = 0
    chrf_sum = 0.0
    exact_hits = 0
    loop_hits = 0

    agg_hard: Counter[str] = Counter()
    agg_char_mat: Counter[str] = Counter()
    agg_nukta = 0
    agg_conj_ref: Counter[str] = Counter()
    agg_conj_ok: Counter[str] = Counter()
    agg_matra_ref = 0
    agg_matra_err = 0

    for ref_raw, hyp_raw in pairs:
        ref = normalize_devanagari(ref_raw) if normalize else ref_raw
        hyp = normalize_devanagari(hyp_raw) if normalize else hyp_raw
        total_char_dist += _levenshtein_distance(ref, hyp)
        total_ref_chars += max(1, len(ref))
        r_words = ref.split()
        h_words = hyp.split()
        total_word_dist += _levenshtein_distance(r_words, h_words)
        total_ref_words += max(1, len(r_words))
        chrf_sum += compute_chrf_pp(ref, hyp, normalize=False)
        if ref == hyp:
            exact_hits += 1
        if detect_repetition_loop(hyp_raw).is_looping:
            loop_hits += 1
        audit = audit_devanagari_confusions(ref, hyp, normalize=False)
        agg_hard.update(audit.hard_pair_confusions)
        agg_char_mat.update(audit.character_confusion_matrix)
        agg_nukta += audit.nukta_errors
        agg_conj_ref.update(audit.conjunct_ref_counts)
        agg_conj_ok.update(audit.conjunct_preserved_counts)
        agg_matra_ref += audit.matra_ref_count
        agg_matra_err += audit.matra_error_count

    n = len(pairs)
    conj_total = sum(agg_conj_ref.values())
    return {
        "count": n,
        "cer": total_char_dist / total_ref_chars,
        "wer": total_word_dist / total_ref_words,
        "chrf_pp": chrf_sum / n,
        "exact_line_rate": exact_hits / n,
        "repetition_loop_rate": loop_hits / n,
        "hard_pair_confusions": dict(sorted(agg_hard.items())),
        "top_character_confusions": dict(agg_char_mat.most_common(25)),
        "nukta_errors": agg_nukta,
        "conjunct_recall": (sum(agg_conj_ok.values()) / conj_total) if conj_total else None,
        "matra_accuracy": (
            max(0.0, 1.0 - agg_matra_err / agg_matra_ref) if agg_matra_ref else None
        ),
    }
