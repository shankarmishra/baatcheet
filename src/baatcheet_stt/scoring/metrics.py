"""Clean-room deterministic STT scoring metrics per SPEC §4.5 and Vol 1 §5."""

from __future__ import annotations

from collections import Counter
from typing import Any, Sequence

from baatcheet_stt.scoring.normalizer import (
    NEGATION_TOKENS,
    normalize_text,
    tokenize,
)

SlotInput = Sequence[Sequence[str | Sequence[str]]]
_INF = 10**9


def levenshtein_distance(ref: Sequence[Any], hyp: Sequence[Any]) -> int:
    """Compute exact DP Levenshtein edit distance between two sequences."""
    n = len(ref)
    m = len(hyp)
    if n == 0:
        return m
    if m == 0:
        return n

    prev = list(range(m + 1))
    for i, r_tok in enumerate(ref, 1):
        curr = [i]
        for j, h_tok in enumerate(hyp, 1):
            cost = 0 if r_tok == h_tok else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[m]


def edit_row(variant_tokens: Sequence[str], hyp_suffix: Sequence[str]) -> list[int]:
    """Vol 1 §5 DP row: Levenshtein distance from variant_tokens to every prefix of hyp_suffix."""
    prev = list(range(len(hyp_suffix) + 1))
    for i, a in enumerate(variant_tokens, 1):
        curr = [i]
        for j, b in enumerate(hyp_suffix, 1):
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (a != b)))
        prev = curr
    return prev


def wer(ref: str | None, hyp: str | None) -> float:
    """Compute word error rate with SPEC §4.5 silence edge case."""
    ref_tokens = tokenize("" if ref is None else ref)
    hyp_tokens = tokenize("" if hyp is None else hyp)
    if not ref_tokens:
        return 0.0 if not hyp_tokens else 1.0
    return levenshtein_distance(ref_tokens, hyp_tokens) / len(ref_tokens)


def cer(ref: str | None, hyp: str | None) -> float:
    """Compute character error rate over normalized text with silence edge case."""
    norm_ref = normalize_text("" if ref is None else ref)
    norm_hyp = normalize_text("" if hyp is None else hyp)
    if not norm_ref:
        return 0.0 if not norm_hyp else 1.0
    return levenshtein_distance(norm_ref, norm_hyp) / len(norm_ref)


def normalize_slots(slots: SlotInput) -> list[list[list[str]]]:
    """Convert List[List[str]] or List[List[List[str]]] into normalized token-list slots."""
    normalized: list[list[list[str]]] = []
    for slot in slots:
        norm_variants: list[list[str]] = []
        for variant in slot:
            if isinstance(variant, str):
                norm_variants.append(tokenize(variant))
            else:
                norm_variants.append(tokenize(" ".join(str(t) for t in variant)))
        if not norm_variants:
            norm_variants.append([])
        normalized.append(norm_variants)
    return normalized


def _normalize_hyp_tokens(hyp: str | Sequence[str] | None) -> list[str]:
    if hyp is None:
        return []
    if isinstance(hyp, str):
        return tokenize(hyp)
    return tokenize(" ".join("" if t is None else str(t) for t in hyp))


def oi_wer_details(slots: SlotInput, hyp: str | Sequence[str] | None) -> tuple[int, int]:
    """Vol 1 §5 slot-variant lattice DP returning (min_errors, ref_word_count)."""
    norm_slots = normalize_slots(slots)
    hyp_tokens = _normalize_hyp_tokens(hyp)
    ref_words = sum(len(s[0]) for s in norm_slots)
    if ref_words == 0:
        return (0 if not hyp_tokens else len(hyp_tokens)), 0

    n = len(hyp_tokens)
    best = list(range(n + 1))
    for variants in norm_slots:
        cur = [_INF] * (n + 1)
        for k in range(n + 1):
            base_cost = best[k]
            if base_cost >= _INF:
                continue
            hyp_tail = hyp_tokens[k:]
            for v in variants:
                for d, cost in enumerate(edit_row(v, hyp_tail)):
                    cand = base_cost + cost
                    if cand < cur[k + d]:
                        cur[k + d] = cand
        best = cur
    return best[n], ref_words


def oi_wer(slots: SlotInput, hyp: str | Sequence[str] | None) -> float:
    """Compute Option-Invariant WER (OI-WER) over slot-variant lattice."""
    errors, ref_words = oi_wer_details(slots, hyp)
    if ref_words == 0:
        return 0.0 if errors == 0 else 1.0
    return errors / ref_words


def word_accuracy_pct(wer_value: float) -> float:
    """Convert WER rate to bounded accuracy percentage."""
    return round(max(0.0, (1.0 - wer_value) * 100.0), 4)


def oi_word_accuracy_pct(oi_wer_value: float) -> float:
    """Convert OI-WER rate to bounded accuracy percentage."""
    return round(max(0.0, (1.0 - oi_wer_value) * 100.0), 4)


def char_accuracy_pct(cer_value: float) -> float:
    """Convert CER rate to bounded accuracy percentage."""
    return round(max(0.0, (1.0 - cer_value) * 100.0), 4)


def _resolve_ref_text(record: dict[str, Any]) -> str:
    lang_mix = str(record.get("lang_mix") or "").strip().lower()
    status = str(record.get("verification_status") or "").strip().lower()
    corrected = record.get("corrected_transcript")
    if corrected is not None:
        corrected_str = str(corrected).strip()
        if corrected_str != "":
            return corrected_str
        if lang_mix == "silence" or status == "corrected":
            return ""
    elif lang_mix == "silence":
        return ""
    return str(record.get("text") or "").strip()


def _resolve_slots(record: dict[str, Any], ref_text: str) -> list[list[list[str]]]:
    ref_tokens = tokenize(ref_text)
    if not ref_tokens:
        return []
    raw_variants = record.get("variants")
    if isinstance(raw_variants, list) and raw_variants:
        valid_shape = True
        for slot in raw_variants:
            if not isinstance(slot, (list, tuple)) or len(slot) == 0:
                valid_shape = False
                break
            for alt in slot:
                if isinstance(alt, str):
                    if not normalize_text(alt):
                        valid_shape = False
                        break
                elif isinstance(alt, (list, tuple)):
                    if not tokenize(" ".join("" if t is None else str(t) for t in alt)):
                        valid_shape = False
                        break
                else:
                    if not normalize_text(str(alt)):
                        valid_shape = False
                        break
            if not valid_shape:
                break
        if valid_shape:
            candidate_slots = normalize_slots(raw_variants)
            if oi_wer(candidate_slots, ref_text) == 0.0:
                return candidate_slots
    return [[[tok]] for tok in ref_tokens]


def _extract_entity_text(ent: Any) -> str:
    if ent is None:
        return ""
    if isinstance(ent, str):
        return ent
    if isinstance(ent, dict):
        val = ent.get("text")
        if val is None:
            val = ent.get("value")
        if val is None:
            val = ent.get("surface")
        return "" if val is None else str(val)
    return str(ent)


def _contains_subsequence(seq: Sequence[str], subseq: Sequence[str]) -> bool:
    if not subseq:
        return False
    m = len(subseq)
    for idx in range(len(seq) - m + 1):
        if list(seq[idx : idx + m]) == list(subseq):
            return True
    return False


def _hyp_str(hyp_by_id: dict[str, Any], utt_id: str) -> str:
    val = hyp_by_id.get(utt_id)
    return "" if val is None else str(val)


def negation_recall_pct(
    records: Sequence[dict[str, Any]],
    hyp_by_id: dict[str, Any],
) -> float | None:
    """Compute recall percentage of negation tokens (`नहीं`, `मत`, `not`, `no`)."""
    total_neg = 0
    matched_neg = 0
    for rec in records:
        utt_id = str(rec.get("id", ""))
        ref_tokens = tokenize(_resolve_ref_text(rec))
        hyp_tokens = tokenize(_hyp_str(hyp_by_id, utt_id))
        ref_counts = Counter(tok for tok in ref_tokens if tok in NEGATION_TOKENS)
        hyp_counts = Counter(tok for tok in hyp_tokens if tok in NEGATION_TOKENS)
        for tok, count in ref_counts.items():
            total_neg += count
            matched_neg += min(count, hyp_counts.get(tok, 0))
    if total_neg == 0:
        return None
    return round((matched_neg / total_neg) * 100.0, 4)


def entity_accuracy_pct(
    records: Sequence[dict[str, Any]],
    hyp_by_id: dict[str, Any],
) -> float | None:
    """Compute exact normalized match percentage for annotated entities."""
    total_entities = 0
    matched_entities = 0
    for rec in records:
        utt_id = str(rec.get("id", ""))
        entities = rec.get("entities") or []
        if not entities:
            continue
        hyp_tokens = tokenize(_hyp_str(hyp_by_id, utt_id))
        for ent in entities:
            ent_tokens = tokenize(_extract_entity_text(ent))
            if not ent_tokens:
                continue
            total_entities += 1
            if _contains_subsequence(hyp_tokens, ent_tokens):
                matched_entities += 1
    if total_entities == 0:
        return None
    return round((matched_entities / total_entities) * 100.0, 4)


def silence_hallucination_rate_pct(
    records: Sequence[dict[str, Any]],
    hyp_by_id: dict[str, Any],
) -> float | None:
    """Compute percentage of silence/empty-ref clips where hypothesis outputs text."""
    total_silence = 0
    hallucinated = 0
    for rec in records:
        utt_id = str(rec.get("id", ""))
        ref_tokens = tokenize(_resolve_ref_text(rec))
        is_silence = str(rec.get("lang_mix") or "").strip().lower() == "silence" or len(ref_tokens) == 0
        if not is_silence:
            continue
        total_silence += 1
        hyp_tokens = tokenize(_hyp_str(hyp_by_id, utt_id))
        if len(hyp_tokens) > 0:
            hallucinated += 1
    if total_silence == 0:
        return None
    return round((hallucinated / total_silence) * 100.0, 4)


def _aggregate_records(
    records: Sequence[dict[str, Any]],
    hyp_by_id: dict[str, str],
) -> dict[str, Any]:
    if not records:
        return {
            "count": 0,
            "wer": None,
            "oi_wer": None,
            "cer": None,
            "word_accuracy_pct": None,
            "oi_word_accuracy_pct": None,
            "char_accuracy_pct": None,
            "negation_recall_pct": None,
            "entity_accuracy_pct": None,
            "silence_hallucination_rate_pct": None,
            "total_ref_words": 0,
            "total_oi_ref_words": 0,
            "total_ref_chars": 0,
        }

    total_wer_err = 0
    total_ref_words = 0
    total_hyp_words = 0
    total_oi_err = 0
    total_oi_ref_words = 0
    total_cer_err = 0
    total_ref_chars = 0
    total_hyp_chars = 0
    silence_oi_hallucinations = 0
    silence_clips = 0

    for rec in records:
        utt_id = str(rec.get("id", ""))
        ref_text = _resolve_ref_text(rec)
        hyp_text = _hyp_str(hyp_by_id, utt_id)

        ref_tokens = tokenize(ref_text)
        hyp_tokens = tokenize(hyp_text)
        total_ref_words += len(ref_tokens)
        total_hyp_words += len(hyp_tokens)
        total_wer_err += levenshtein_distance(ref_tokens, hyp_tokens)

        norm_ref = normalize_text(ref_text)
        norm_hyp = normalize_text(hyp_text)
        total_ref_chars += len(norm_ref)
        total_hyp_chars += len(norm_hyp)
        total_cer_err += levenshtein_distance(norm_ref, norm_hyp)

        slots = _resolve_slots(rec, ref_text)
        oi_err, oi_words = oi_wer_details(slots, hyp_tokens)
        total_oi_ref_words += oi_words
        if oi_words == 0:
            silence_clips += 1
            if hyp_tokens:
                silence_oi_hallucinations += 1
        else:
            total_oi_err += oi_err

    if total_ref_words == 0:
        corpus_wer = 0.0 if total_hyp_words == 0 else 1.0
    else:
        corpus_wer = total_wer_err / total_ref_words

    if total_oi_ref_words == 0:
        corpus_oi_wer = 0.0 if silence_oi_hallucinations == 0 and total_hyp_words == 0 else 1.0
    else:
        corpus_oi_wer = (total_oi_err + silence_oi_hallucinations) / total_oi_ref_words

    if total_ref_chars == 0:
        corpus_cer = 0.0 if total_hyp_chars == 0 else 1.0
    else:
        corpus_cer = total_cer_err / total_ref_chars

    return {
        "count": len(records),
        "wer": round(corpus_wer, 6),
        "oi_wer": round(corpus_oi_wer, 6),
        "cer": round(corpus_cer, 6),
        "word_accuracy_pct": word_accuracy_pct(corpus_wer),
        "oi_word_accuracy_pct": oi_word_accuracy_pct(corpus_oi_wer),
        "char_accuracy_pct": char_accuracy_pct(corpus_cer),
        "negation_recall_pct": negation_recall_pct(records, hyp_by_id),
        "entity_accuracy_pct": entity_accuracy_pct(records, hyp_by_id),
        "silence_hallucination_rate_pct": silence_hallucination_rate_pct(records, hyp_by_id),
        "total_ref_words": total_ref_words,
        "total_oi_ref_words": total_oi_ref_words,
        "total_ref_chars": total_ref_chars,
    }


def slice_metrics(
    records: Sequence[dict[str, Any]],
    hyp_by_id: dict[str, str],
) -> dict[str, dict[str, Any]]:
    """Group records by every tag in `slices` and score each slice."""
    by_slice: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        for tag in rec.get("slices") or []:
            tag_str = str(tag).strip()
            if tag_str:
                by_slice.setdefault(tag_str, []).append(rec)

    return {
        tag: _aggregate_records(slice_recs, hyp_by_id)
        for tag, slice_recs in sorted(by_slice.items())
    }


def evaluate_corpus(
    records: Sequence[dict[str, Any]],
    hyp_by_id: dict[str, str],
) -> dict[str, Any]:
    """Evaluate full corpus + per-slice metrics + per-utterance OI-WER counts."""
    summary = _aggregate_records(records, hyp_by_id)
    summary["slices"] = slice_metrics(records, hyp_by_id)

    per_utterance: list[dict[str, Any]] = []
    for rec in records:
        utt_id = str(rec.get("id", ""))
        ref_text = _resolve_ref_text(rec)
        hyp_text = _hyp_str(hyp_by_id, utt_id)
        slots = _resolve_slots(rec, ref_text)
        oi_err, oi_words = oi_wer_details(slots, hyp_text)
        per_utterance.append(
            {
                "id": utt_id,
                "speaker": str(rec.get("speaker") or f"__spk_{utt_id}"),
                "oi_errors": oi_err,
                "oi_words": oi_words,
                "wer": round(wer(ref_text, hyp_text), 6),
                "oi_wer": round(oi_wer(slots, hyp_text), 6),
                "cer": round(cer(ref_text, hyp_text), 6),
            }
        )
    summary["per_utterance"] = per_utterance
    return summary
