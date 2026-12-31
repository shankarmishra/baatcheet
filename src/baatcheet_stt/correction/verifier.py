"""Hinglish transcript verifier and deterministic one-by-one repair suggester.

Evaluates IndicConformer and Qwen3-ASR transcripts (from adapters or manifest
`model_transcripts`) using canonical OI-WER/WER normalization and Hinglish
accuracy rules from SPEC.md §4.4 & §4.5.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any
import unicodedata

from baatcheet_stt.correction.stt_adapters import (
    SttModelAdapter,
    make_adapter_result,
)
from baatcheet_stt.correction.text_utils import (
    build_slots_from_text,
    cer,
    check_entities_preserved,
    check_negation_preserved,
    extract_negations,
    has_nukta_nfd_mismatch,
    levenshtein_distance,
    normalize_text,
    oi_wer,
    tokenize,
    wer,
)

# Clean-room Devanagari consonant -> coarse Latin skeleton map for cross-script matching
_DEVA_CONSONANT_SKELETON: dict[str, str] = {
    "क": "k", "ख": "k", "ग": "g", "घ": "g", "ङ": "n",
    "च": "c", "छ": "c", "ज": "j", "झ": "j", "ञ": "n",
    "ट": "t", "ठ": "t", "ड": "d", "ढ": "d", "ण": "n",
    "त": "t", "थ": "t", "द": "d", "ध": "d", "न": "n",
    "प": "p", "फ": "f", "ब": "b", "भ": "b", "म": "m",
    "य": "y", "र": "r", "ल": "l", "ळ": "l", "व": "v",
    "श": "s", "ष": "s", "स": "s", "ह": "h",
    "ं": "n", "ँ": "n", "ः": "h",
}

_LATIN_SOFT_C_RE = re.compile(r"c(?=[eiy])")


def _phonetic_skeleton(token: str) -> str:
    """Coarse cross-script consonant skeleton for comparing Latin vs Devanagari words."""
    norm = normalize_text(token)
    if not norm:
        return ""
    if all("a" <= ch <= "z" or ch.isdigit() for ch in norm):
        s = norm.replace("ph", "f").replace("th", "t").replace("dh", "d")
        s = s.replace("sh", "s").replace("ch", "c").replace("ck", "k")
        s = s.replace("qu", "k").replace("w", "v").replace("z", "j")
        s = _LATIN_SOFT_C_RE.sub("s", s).replace("c", "k")
        out = [ch for ch in s if ch not in "aeiou" or ch.isdigit()]
        # Collapse consecutive duplicate consonants
        dedup: list[str] = []
        for ch in out:
            if not dedup or dedup[-1] != ch:
                dedup.append(ch)
        return "".join(dedup) or norm

    out_deva: list[str] = []
    for ch in norm:
        if ch in _DEVA_CONSONANT_SKELETON:
            mapped = _DEVA_CONSONANT_SKELETON[ch]
            if not out_deva or out_deva[-1] != mapped:
                out_deva.append(mapped)
        elif ch.isdigit():
            out_deva.append(ch)
    return "".join(out_deva) or norm


def cross_script_similarity(text_a: str, text_b: str) -> float:
    """Compute token similarity [0.0, 1.0] allowing Latin <-> Devanagari cognates."""
    toks_a = tokenize(text_a)
    toks_b = tokenize(text_b)
    if not toks_a and not toks_b:
        return 1.0
    if not toks_a or not toks_b:
        return 0.0

    # First check exact normalized WER similarity
    exact_sim = max(0.0, 1.0 - wer(toks_a, toks_b))
    skel_a = [_phonetic_skeleton(t) for t in toks_a]
    skel_b = [_phonetic_skeleton(t) for t in toks_b]
    dist = levenshtein_distance(skel_a, skel_b)
    max_len = max(len(skel_a), len(skel_b))
    skel_sim = max(0.0, 1.0 - (dist / max_len))
    return max(exact_sim, skel_sim)


@dataclass
class VerificationResult:
    """Structured outcome of verifying one clip against STT models and Hinglish rules."""

    clip_id: str
    is_accurate: bool
    reference_text: str
    before_oi_wer: float | None
    after_oi_wer: float | None
    issues: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    suggested_transcript: str | None = None
    model_results: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def before_accuracy_pct(self) -> float | None:
        if self.before_oi_wer is None:
            return None
        return round(max(0.0, (1.0 - self.before_oi_wer) * 100.0), 4)

    @property
    def after_accuracy_pct(self) -> float | None:
        if self.after_oi_wer is None:
            return None
        return round(max(0.0, (1.0 - self.after_oi_wer) * 100.0), 4)


def _resolve_reference_text(record: dict[str, Any]) -> str:
    """Resolve current reference transcript from manifest record."""
    lang_mix = str(record.get("lang_mix") or "").strip().lower()
    ver_status = str(record.get("verification_status") or "").strip().lower()
    corrected = record.get("corrected_transcript")
    if corrected is not None:
        corrected_str = str(corrected).strip()
        if corrected_str != "":
            return corrected_str
        if lang_mix == "silence" or ver_status == "corrected":
            return ""
    elif lang_mix == "silence":
        return ""
    return str(record.get("text", "") or "").strip()


def _resolve_slots(record: dict[str, Any], ref_text: str) -> list[list[str]]:
    """Return consistent variant slots for ref_text, ignoring stale variants."""
    raw_variants = record.get("variants")
    norm_ref = normalize_text(ref_text)
    if not norm_ref:
        return []
    if isinstance(raw_variants, list) and raw_variants:
        candidate_slots: list[list[str]] = []
        valid_shape = True
        for slot in raw_variants:
            if not isinstance(slot, list) or not slot:
                valid_shape = False
                break
            str_slot = [str(v) for v in slot]
            if any(not normalize_text(v) for v in str_slot):
                valid_shape = False
                break
            candidate_slots.append(str_slot)
        if valid_shape and oi_wer(candidate_slots, ref_text) == 0.0:
            # Also ensure first elements align with ref_text length closely
            head_text = " ".join(s[0] for s in candidate_slots if s)
            if normalize_text(head_text) == norm_ref:
                return candidate_slots
    return build_slots_from_text(ref_text)


def _passes_chars_per_sec(text: str, duration: float) -> bool:
    if duration <= 0.0 or not text.strip():
        return True
    cps = len(text.strip()) / duration
    return 4.0 <= cps <= 30.0


def verify_clip(
    record: dict[str, Any],
    *,
    adapters: dict[str, SttModelAdapter] | None = None,
    clip_error_threshold: float = 0.05,
    use_manifest_transcripts_fallback: bool = True,
) -> VerificationResult:
    """Verify a single clip using IndicConformer & Qwen3-ASR plus Hinglish rules."""
    clip_id = str(record.get("id") or "")
    ref_text = _resolve_reference_text(record)
    lang_mix = str(record.get("lang_mix") or "").strip().lower()
    duration = float(record.get("duration") or 0.0)
    entities = list(record.get("entities") or [])
    slots = _resolve_slots(record, ref_text)
    norm_ref = normalize_text(ref_text)
    # Only explicit silence clips (or pure-noise clips with empty reference) enforce empty transcripts;
    # noisy speech clips (`lang_mix == "noise"` with non-empty reference text) are verified normally.
    is_silence = (lang_mix == "silence") or (lang_mix == "noise" and norm_ref == "")

    manifest_transcripts = record.get("model_transcripts")
    if not isinstance(manifest_transcripts, dict):
        manifest_transcripts = {}

    model_results: dict[str, dict[str, Any]] = {}
    for model_key in ("indicconformer", "qwen3_asr"):
        adapter_out: dict[str, Any] | None = None
        if adapters and model_key in adapters:
            adapter_out = adapters[model_key].transcribe(
                str(record.get("audio_filepath") or ""),
                language_hint="hi",
            )

        if adapter_out is not None and adapter_out.get("transcript") is not None:
            raw_out = adapter_out
        elif (
            use_manifest_transcripts_fallback
            and model_key in manifest_transcripts
            and manifest_transcripts[model_key] is not None
        ):
            detail = "Evaluated pre-populated manifest model_transcripts entry."
            if adapter_out is not None:
                detail = (
                    f"{adapter_out.get('detail', '')} "
                    f"(fell back to manifest model_transcripts entry for offline scoring)"
                ).strip()
            raw_out = make_adapter_result(
                model=model_key,
                transcript=str(manifest_transcripts[model_key]),
                measurement_status="dry_run_stub",
                detail=detail,
                confidence=None,
            )
        elif adapter_out is not None:
            raw_out = adapter_out
        else:
            raw_out = make_adapter_result(
                model=model_key,
                transcript=None,
                measurement_status="runtime_unavailable_local_cpu",
                detail="No adapter or manifest model_transcripts entry provided.",
                confidence=None,
            )

        hyp_text = raw_out.get("transcript")
        entry: dict[str, Any] = {
            "model": model_key,
            "transcript": hyp_text,
            "measurement_status": raw_out["measurement_status"],
            "detail": raw_out["detail"],
            "confidence": raw_out.get("confidence"),
            "oi_wer": None,
            "wer": None,
            "cer": None,
            "negation_ok": None,
            "missing_negations": [],
            "entities_ok": None,
            "missing_entities": [],
            "hallucination_on_silence": False,
            "empty_non_silence": False,
            "script_switch_only": False,
            "is_accurate": None,
        }

        if hyp_text is not None:
            hyp_str = str(hyp_text).strip()
            m_oi = oi_wer(slots, hyp_str)
            m_w = wer(ref_text, hyp_str)
            m_c = cer(ref_text, hyp_str)
            neg_ok, missing_neg = check_negation_preserved(ref_text, hyp_str)
            ent_ok, missing_ent = check_entities_preserved(entities, hyp_str)
            halluc = is_silence and bool(normalize_text(hyp_str))
            empty_non_sil = (not is_silence) and (normalize_text(hyp_str) == "")
            script_switch = (
                (not is_silence)
                and (m_oi <= clip_error_threshold)
                and (m_w > clip_error_threshold)
            )
            m_acc = (
                (m_oi <= clip_error_threshold)
                and neg_ok
                and ent_ok
                and (not halluc)
                and (not empty_non_sil)
            )
            entry.update(
                {
                    "transcript": hyp_str,
                    "oi_wer": round(m_oi, 6),
                    "wer": round(m_w, 6),
                    "cer": round(m_c, 6),
                    "negation_ok": neg_ok,
                    "missing_negations": missing_neg,
                    "entities_ok": ent_ok,
                    "missing_entities": missing_ent,
                    "hallucination_on_silence": halluc,
                    "empty_non_silence": empty_non_sil,
                    "script_switch_only": script_switch,
                    "is_accurate": m_acc,
                }
            )
        model_results[model_key] = entry

    issues: list[str] = []
    notes: list[str] = []
    evaluated_keys = [
        k for k in ("qwen3_asr", "indicconformer") if model_results[k]["transcript"] is not None
    ]

    # Case 1: Silence / noise clip
    if is_silence:
        raw_text_non_empty = lang_mix == "silence" and bool(
            normalize_text(str(record.get("text") or ""))
        )
        if not evaluated_keys:
            issues.append("unmeasured_no_model_transcripts")
            notes.append("no_model_transcript_available")
            if norm_ref != "" or raw_text_non_empty:
                issues.append("non_empty_silence_reference")
            return VerificationResult(
                clip_id=clip_id,
                is_accurate=False,
                reference_text=ref_text,
                before_oi_wer=None,
                after_oi_wer=None,
                issues=issues,
                notes=notes,
                suggested_transcript=None,
                model_results=model_results,
            )
        for k in evaluated_keys:
            if model_results[k]["hallucination_on_silence"]:
                notes.append(f"{k}_silence_hallucination")
        if norm_ref != "" or raw_text_non_empty:
            issues.append("non_empty_silence_reference")
            return VerificationResult(
                clip_id=clip_id,
                is_accurate=False,
                reference_text=ref_text,
                before_oi_wer=1.0,
                after_oi_wer=0.0,
                issues=issues,
                notes=notes,
                suggested_transcript="",
                model_results=model_results,
            )
        return VerificationResult(
            clip_id=clip_id,
            is_accurate=True,
            reference_text=ref_text,
            before_oi_wer=0.0,
            after_oi_wer=0.0,
            issues=issues,
            notes=notes,
            suggested_transcript=None,
            model_results=model_results,
        )

    # Case 2: Empty non-silence reference
    if norm_ref == "":
        issues.append("empty_non_silence_reference")
        candidate: str | None = None
        for k in ("qwen3_asr", "indicconformer"):
            t = model_results[k]["transcript"]
            if t and normalize_text(t):
                candidate = t
                break
        return VerificationResult(
            clip_id=clip_id,
            is_accurate=False,
            reference_text=ref_text,
            before_oi_wer=1.0,
            after_oi_wer=0.0 if candidate is not None else 1.0,
            issues=issues,
            notes=notes,
            suggested_transcript=candidate,
            model_results=model_results,
        )

    # Check reference NFC/nukta/whitespace hygiene
    nfc_cleaned = " ".join(unicodedata.normalize("NFC", ref_text).split())
    nukta_or_ws_issue = has_nukta_nfd_mismatch(ref_text) or (nfc_cleaned != ref_text)

    # Case 3: No model transcripts available (offline CPU without manifest model_transcripts)
    if not evaluated_keys:
        issues.append("unmeasured_no_model_transcripts")
        notes.append("no_model_transcript_available")
        if duration > 0 and not _passes_chars_per_sec(ref_text, duration):
            issues.append("speaking_rate_out_of_range")
        if nukta_or_ws_issue:
            issues.append("reference_unicode_whitespace_normalization")
        return VerificationResult(
            clip_id=clip_id,
            is_accurate=False,
            reference_text=ref_text,
            before_oi_wer=None,
            after_oi_wer=None,
            issues=issues,
            notes=notes,
            suggested_transcript=None,
            model_results=model_results,
        )

    # Case 4: Model transcripts evaluated against reference
    best_oi_wer = min(float(model_results[k]["oi_wer"]) for k in evaluated_keys)
    any_model_accurate = any(bool(model_results[k]["is_accurate"]) for k in evaluated_keys)
    speaking_rate_ok = True
    if duration > 0 and not _passes_chars_per_sec(ref_text, duration):
        speaking_rate_ok = False
        issues.append("speaking_rate_out_of_range")

    # Detect if reference is missing a negation that BOTH models (or sole model) agree on
    ref_neg = extract_negations(ref_text)
    model_negs = {k: extract_negations(model_results[k]["transcript"]) for k in evaluated_keys}
    consensus_missing_neg = False
    if len(evaluated_keys) == 2:
        shared_neg_tokens = set(model_negs["qwen3_asr"]) & set(model_negs["indicconformer"])
        for tok in shared_neg_tokens:
            min_count = min(model_negs["qwen3_asr"][tok], model_negs["indicconformer"][tok])
            if ref_neg.get(tok, 0) < min_count:
                consensus_missing_neg = True
                break

    # Cross-model agreement check when both models produced transcripts
    models_agree = False
    if len(evaluated_keys) == 2:
        qw_t = str(model_results["qwen3_asr"]["transcript"])
        ic_t = str(model_results["indicconformer"]["transcript"])
        sim = cross_script_similarity(qw_t, ic_t)
        models_agree = sim >= 0.70

    for k in evaluated_keys:
        res = model_results[k]
        if res["script_switch_only"]:
            notes.append(f"{k}_script_switch_within_oi_wer")
        if res["negation_ok"] is False:
            issues.append(f"{k}_dropped_negation:{','.join(res['missing_negations'])}")
        if res["entities_ok"] is False:
            issues.append(f"{k}_missing_entity:{','.join(res['missing_entities'])}")
        if float(res["oi_wer"]) > clip_error_threshold:
            issues.append(f"{k}_oi_wer_above_threshold:{res['oi_wer']:.4f}")

    if consensus_missing_neg:
        issues.append("reference_missing_consensus_negation")

    if any_model_accurate and speaking_rate_ok and not consensus_missing_neg and not nukta_or_ws_issue:
        return VerificationResult(
            clip_id=clip_id,
            is_accurate=True,
            reference_text=ref_text,
            before_oi_wer=best_oi_wer,
            after_oi_wer=best_oi_wer,
            issues=issues,
            notes=notes,
            suggested_transcript=None,
            model_results=model_results,
        )

    if any_model_accurate and speaking_rate_ok and not consensus_missing_neg and nukta_or_ws_issue:
        issues.append("reference_unicode_whitespace_normalization")
        return VerificationResult(
            clip_id=clip_id,
            is_accurate=False,
            reference_text=ref_text,
            before_oi_wer=best_oi_wer,
            after_oi_wer=best_oi_wer,
            issues=issues,
            notes=notes,
            suggested_transcript=nfc_cleaned,
            model_results=model_results,
        )

    # Inaccurate: pick deterministic repair candidate
    suggested: str | None = None
    if len(evaluated_keys) == 2:
        qw_t = str(model_results["qwen3_asr"]["transcript"])
        ic_t = str(model_results["indicconformer"]["transcript"])
        if models_agree or consensus_missing_neg:
            # Prefer mixed-script Qwen3-ASR if non-empty and valid rate, else IndicConformer
            for cand in (qw_t, ic_t):
                if normalize_text(cand) and _passes_chars_per_sec(cand, duration):
                    suggested = " ".join(unicodedata.normalize("NFC", cand).split())
                    break
            if suggested is None and normalize_text(qw_t):
                suggested = " ".join(unicodedata.normalize("NFC", qw_t).split())
        else:
            issues.append("cross_model_disagreement_needs_review")
    else:
        sole_key = evaluated_keys[0]
        sole_t = str(model_results[sole_key]["transcript"])
        neg_preserved, _ = check_negation_preserved(ref_text, sole_t)
        if normalize_text(sole_t) and neg_preserved and _passes_chars_per_sec(sole_t, duration):
            suggested = " ".join(unicodedata.normalize("NFC", sole_t).split())
        elif normalize_text(sole_t) and not ref_neg and extract_negations(sole_t):
            suggested = " ".join(unicodedata.normalize("NFC", sole_t).split())
        else:
            issues.append(f"{sole_key}_candidate_rejected_by_rulebook")

    after_err = best_oi_wer
    if suggested is not None:
        repaired_slots = build_slots_from_text(suggested)
        repaired_errs = [
            oi_wer(repaired_slots, str(model_results[k]["transcript"]))
            for k in evaluated_keys
        ]
        after_err = min(repaired_errs)

    return VerificationResult(
        clip_id=clip_id,
        is_accurate=False,
        reference_text=ref_text,
        before_oi_wer=best_oi_wer,
        after_oi_wer=after_err,
        issues=issues,
        notes=notes,
        suggested_transcript=suggested,
        model_results=model_results,
    )
