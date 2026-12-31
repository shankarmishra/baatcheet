"""Honest, deterministic error breakdown for IndicConformer-Mai on Maithili benchmark.

Reads `data/manifests/maithili_benchmark.jsonl` and writes
`reports/maithili_error_analysis.json`.

Measures:
  (a) Raw exact WER/CER (macro mean matching benchmark_maithili_stt.py + micro corpus)
      and pure Unicode (pre-nukta-fold) baseline.
  (b) NFC + nukta-fold + collapsed identical doubled-matra WER/CER
      (e.g. `दानाावला` -> `दानावला`, `स्लोवेनििया` -> `स्लोवेनिया`), plus mixed
      `िी`/`ीि` matra-stacking reported separately.
  (c) Space-insensitive CER, Maithili postposition-attached WER (`मे`, `के`, `केँ`,
      `सँ`, `सभक`, `सभ`, `कऽ`, `सनक`, `वला`), and exact word-boundary merge/split
      decomposition showing how much of the 48.92% WER is purely spacing vs real errors.
  (d) Top 15 real word substitution pairs (plus top 15 non-spacing char substitutions
      and top boundary merge/split pairs).

Zero fabricated numbers — computed strictly from real manifest outputs.
"""

from __future__ import annotations

import json
import re
import sys
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from baatcheet_stt.scoring.metrics import cer, levenshtein_distance, wer
from baatcheet_stt.scoring.normalizer import normalize_text, tokenize

IN_MANIFEST = REPO_ROOT / "data" / "manifests" / "maithili_benchmark.jsonl"
OUT_REPORT = REPO_ROOT / "reports" / "maithili_error_analysis.json"

# Identical consecutive Devanagari vowel signs / nasal signs (e.g. ाा, िि, ीी, ँँ, ंं)
_DOUBLED_SAME_MATRA_RE = re.compile(r"([\u093e-\u094c\u0901\u0902\u0903\u094d])\1+")
# Stacked conflicting i/ii vowel signs emitted by CTC stutter (e.g. नहिी -> नहि)
_STACKED_I_MATRA_RE = re.compile(r"\u093f\u0940+|\u0940\u093f+")
# Common Devanagari matra/sign range for counting CTC double-emissions
_ANY_MATRA_RUN_RE = re.compile(r"[\u093e-\u094c\u0901\u0902]{2,}")

# High-frequency Maithili enclitics / postpositions often written attached or spaced
MAITHILI_CLITICS = frozenset({
    "मे",
    "के",
    "केँ",
    "सँ",
    "सभ",
    "सभक",
    "कऽ",
    "सनक",
    "वला",
    "पर",
    "लेल",
    "सहि",
    "धरि",
})

# Classical Maithili panchama-varna halant conjuncts -> modern anusvara `ं`
# (e.g. `सङ्ग` -> `संग`, `आन्दोलन` -> `आंदोलन`, `मन्त्रालय` -> `मंत्रालय`)
_PANCHAMA_TO_ANUSVARA_RE = re.compile(r"[ङञणनम]\u094d(?=[क-ह])")


def _raw_unicode_clean(text: str) -> str:
    """Minimal punctuation strip WITHOUT NFC/nukta folding (pure raw baseline)."""
    if not text:
        return ""
    kept: list[str] = []
    for ch in text:
        if ch.isspace():
            kept.append(" ")
            continue
        cat = unicodedata.category(ch)
        if cat[0] in ("L", "M", "N"):
            kept.append(ch.lower() if "A" <= ch <= "Z" else ch)
    return " ".join("".join(kept).split())


def _collapse_doubled_matras(text: str, collapse_stacked_i: bool = False) -> str:
    out = _DOUBLED_SAME_MATRA_RE.sub(r"\1", text)
    if collapse_stacked_i:
        out = _STACKED_I_MATRA_RE.sub("\u093f", out)
    return out


def _attach_maithili_clitics(tokens: list[str]) -> list[str]:
    if not tokens:
        return []
    merged: list[str] = [tokens[0]]
    for tok in tokens[1:]:
        if tok in MAITHILI_CLITICS:
            merged[-1] = merged[-1] + tok
        else:
            merged.append(tok)
    return merged


def _align_ops(ref: Sequence[str], hyp: Sequence[str]) -> list[tuple[str, str, str]]:
    """Backtrace minimum Levenshtein edit operations: (op, ref_tok, hyp_tok)."""
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        ri = ref[i - 1]
        row = dp[i]
        prev = dp[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ri == hyp[j - 1] else 1
            row[j] = min(prev[j] + 1, row[j - 1] + 1, prev[j - 1] + cost)

    ops: list[tuple[str, str, str]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ref[i - 1] == hyp[j - 1] and dp[i][j] == dp[i - 1][j - 1]:
            ops.append(("ok", ref[i - 1], hyp[j - 1]))
            i -= 1
            j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            ops.append(("sub", ref[i - 1], hyp[j - 1]))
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


def _score_pair_set(pairs: list[tuple[str, str]], token_mode: bool = True) -> dict[str, float | int]:
    macro_rates: list[float] = []
    tot_err = 0
    tot_ref = 0
    for r, h in pairs:
        rs = r.split() if token_mode else list(r)
        hs = h.split() if token_mode else list(h)
        if not rs:
            rate = 0.0 if not hs else 1.0
            err = len(hs)
        else:
            err = levenshtein_distance(rs, hs)
            rate = err / len(rs)
        macro_rates.append(rate)
        tot_err += err
        tot_ref += len(rs)
    macro = sum(macro_rates) / max(len(macro_rates), 1)
    micro = tot_err / max(tot_ref, 1)
    return {
        "macro_rate": round(macro, 4),
        "macro_acc_pct": round(max(0.0, (1.0 - macro) * 100.0), 2),
        "micro_rate": round(micro, 4),
        "micro_acc_pct": round(max(0.0, (1.0 - micro) * 100.0), 2),
        "total_edits": tot_err,
        "total_ref_units": tot_ref,
    }


def _align_boundary_aware(ref_toks: list[str], hyp_toks: list[str]) -> tuple[int, int, list[dict[str, str]]]:
    """Count exact word-boundary merges/splits where concatenated strings match verbatim.

    Returns (boundary_only_edits, remaining_non_boundary_edits, examples).
    Uses DP alignment to group contiguous non-ok spans; if joining all ref tokens
    and all hyp tokens in an error span gives identical string, all edits in that
    span are pure whitespace/compound boundary errors.
    """
    ops = _align_ops(ref_toks, hyp_toks)
    boundary_edits = 0
    other_edits = 0
    examples: list[dict[str, str]] = []

    i = 0
    while i < len(ops):
        if ops[i][0] == "ok":
            i += 1
            continue
        r_span: list[str] = []
        h_span: list[str] = []
        span_edits = 0
        while i < len(ops) and ops[i][0] != "ok":
            op, rt, ht = ops[i]
            if rt:
                r_span.append(rt)
            if ht:
                h_span.append(ht)
            span_edits += 1
            i += 1
        if r_span and h_span and "".join(r_span) == "".join(h_span):
            boundary_edits += span_edits
            examples.append({
                "kind": "merge" if len(r_span) > len(h_span) else "split",
                "ref": " ".join(r_span),
                "hyp": " ".join(h_span),
            })
        else:
            other_edits += span_edits

    return boundary_edits, other_edits, examples


def _count_char_edits_breakdown(ref: str, hyp: str) -> Counter[str]:
    ops = _align_ops(list(ref), list(hyp))
    c: Counter[str] = Counter()
    for op, rc, hc in ops:
        if op == "ok":
            continue
        if op == "ins" and hc == " ":
            c["space_ins"] += 1
        elif op == "del" and rc == " ":
            c["space_del"] += 1
        elif op == "sub":
            c["char_sub"] += 1
        elif op == "ins":
            c["char_ins"] += 1
        elif op == "del":
            c["char_del"] += 1
    return c


def _normalized_compound_wer_pairs(ref_toks: list[str], hyp_toks: list[str]) -> tuple[int, int]:
    """Boundary-aware compound WER: exact merge/split spans cost 0 edits."""
    _, other_edits, _ = _align_boundary_aware(ref_toks, hyp_toks)
    return other_edits, len(ref_toks)


def _greedy_postposition_pairs(pairs: list[tuple[str, str]]) -> list[tuple[str, str]]:
    out = []
    for r, h in pairs:
        rt = " ".join(_attach_maithili_clitics(r.split()))
        ht = " ".join(_attach_maithili_clitics(h.split()))
        out.append((rt, ht))
    return out


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if not IN_MANIFEST.is_file():
        print(f"ERROR: Missing {IN_MANIFEST}", flush=True)
        return 1

    records = [
        json.loads(line)
        for line in IN_MANIFEST.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not records:
        print("ERROR: Empty manifest", flush=True)
        return 1

    # Sanity-check against repo's exact wer()/cer() helpers
    repo_wers = [wer(r["ref"], r["hyp"]) for r in records]
    repo_cers = [cer(r["ref"], r["hyp"]) for r in records]

    raw_uni_pairs = [(_raw_unicode_clean(r["ref"]), _raw_unicode_clean(r["hyp"])) for r in records]
    nfc_pairs = [(normalize_text(r["ref"]), normalize_text(r["hyp"])) for r in records]
    dmatra_pairs = [
        (_collapse_doubled_matras(rn, False), _collapse_doubled_matras(hn, False))
        for rn, hn in nfc_pairs
    ]
    dmatra_stacki_pairs = [
        (_collapse_doubled_matras(rn, True), _collapse_doubled_matras(hn, True))
        for rn, hn in nfc_pairs
    ]
    nospace_nfc_pairs = [(rn.replace(" ", ""), hn.replace(" ", "")) for rn, hn in nfc_pairs]
    nospace_dmatra_pairs = [(rn.replace(" ", ""), hn.replace(" ", "")) for rn, hn in dmatra_pairs]
    nospace_stacki_pairs = [(rn.replace(" ", ""), hn.replace(" ", "")) for rn, hn in dmatra_stacki_pairs]
    clitic_nfc_pairs = _greedy_postposition_pairs(nfc_pairs)
    clitic_dmatra_pairs = _greedy_postposition_pairs(dmatra_pairs)
    # Orthographic diagnostic: also normalize panchama-varna conjuncts (`ङ्/न्/ण्/म्` + halant) -> anusvara `ं`
    # kept strictly separate from raw/NFC metrics so real acoustic error is never hidden.
    ortho_pairs = [
        (_PANCHAMA_TO_ANUSVARA_RE.sub("ं", rd), _PANCHAMA_TO_ANUSVARA_RE.sub("ं", hd))
        for rd, hd in dmatra_pairs
    ]
    ortho_clitic_pairs = _greedy_postposition_pairs(ortho_pairs)

    # Boundary-aware word error decomposition (strictly on NFC+nukta AND +doubled-matra)
    tot_word_edits_nfc = 0
    tot_boundary_edits_nfc = 0
    tot_other_edits_nfc = 0
    tot_ref_words = 0
    boundary_examples_nfc: Counter[tuple[str, str, str]] = Counter()

    tot_word_edits_dm = 0
    tot_boundary_edits_dm = 0
    tot_other_edits_dm = 0

    word_subs_nfc: Counter[tuple[str, str]] = Counter()
    word_subs_dm: Counter[tuple[str, str]] = Counter()
    word_subs_clitic: Counter[tuple[str, str]] = Counter()
    word_subs_ortho_clitic: Counter[tuple[str, str]] = Counter()
    word_dels_nfc: Counter[str] = Counter()
    word_inss_nfc: Counter[str] = Counter()
    char_subs_nfc: Counter[tuple[str, str]] = Counter()
    char_edit_totals: Counter[str] = Counter()
    doubled_matra_hyp_hits: Counter[str] = Counter()
    doubled_matra_ref_hits: Counter[str] = Counter()

    compound_macro_nfc = []
    compound_macro_dm = []

    for rec, (rn, hn), (rd, hd), (rcn, hcn), (roc, hoc) in zip(
        records, nfc_pairs, dmatra_pairs, clitic_nfc_pairs, ortho_clitic_pairs
    ):
        rt, ht = rn.split(), hn.split()
        rdt, hdt = rd.split(), hd.split()
        tot_ref_words += len(rt)

        # Count CTC doubled/stacked matras in hyp vs ref
        for m in _ANY_MATRA_RUN_RE.findall(rec["hyp"]):
            if len(set(m)) == 1 or m in ("िी", "ीि"):
                doubled_matra_hyp_hits[m] += 1
        for m in _ANY_MATRA_RUN_RE.findall(rec["ref"]):
            if len(set(m)) == 1 or m in ("िी", "ीि"):
                doubled_matra_ref_hits[m] += 1

        # NFC+nukta boundary decomposition
        be, oe, exs = _align_boundary_aware(rt, ht)
        tot_boundary_edits_nfc += be
        tot_other_edits_nfc += oe
        tot_word_edits_nfc += be + oe
        compound_macro_nfc.append(oe / len(rt) if rt else (0.0 if not ht else 1.0))
        for ex in exs:
            boundary_examples_nfc[(ex["kind"], ex["ref"], ex["hyp"])] += 1

        # Doubled-matra collapsed boundary decomposition
        bed, oed, _ = _align_boundary_aware(rdt, hdt)
        tot_boundary_edits_dm += bed
        tot_other_edits_dm += oed
        tot_word_edits_dm += bed + oed
        compound_macro_dm.append(oed / len(rdt) if rdt else (0.0 if not hdt else 1.0))

        # Word substitutions / ins / del
        for op, rtok, htok in _align_ops(rt, ht):
            if op == "sub":
                word_subs_nfc[(rtok, htok)] += 1
            elif op == "del":
                word_dels_nfc[rtok] += 1
            elif op == "ins":
                word_inss_nfc[htok] += 1

        for op, rtok, htok in _align_ops(rdt, hdt):
            if op == "sub":
                word_subs_dm[(rtok, htok)] += 1

        # Clean clitic-attached alignment (eliminates merge-shift artifacts like देश -> निर्यातसँ)
        for op, rtok, htok in _align_ops(rcn.split(), hcn.split()):
            if op == "sub":
                word_subs_clitic[(rtok, htok)] += 1

        for op, rtok, htok in _align_ops(roc.split(), hoc.split()):
            if op == "sub":
                word_subs_ortho_clitic[(rtok, htok)] += 1

        # Char edits breakdown (on space-stripped for pure non-spacing subs too)
        char_edit_totals.update(_count_char_edits_breakdown(rn, hn))
        for op, rc, hc in _align_ops(list(rn.replace(" ", "")), list(hn.replace(" ", ""))):
            if op == "sub":
                char_subs_nfc[(rc, hc)] += 1

    # Also compute pure *non-boundary* word subs (filter out pairs that are identical to a single token merge)
    # e.g. sub pairs where r and h differ in spacing? In single-token subs both have no spaces;
    # detect partial-clitic / matra-only subs
    def _tag_sub(r_tok: str, h_tok: str) -> str:
        if _collapse_doubled_matras(r_tok, False) == _collapse_doubled_matras(h_tok, False):
            return "doubled_same_matra"
        if _collapse_doubled_matras(r_tok, True) == _collapse_doubled_matras(h_tok, True):
            return "stacked_i_matra"
        if r_tok.replace("ँ", "ं") == h_tok.replace("ँ", "ं"):
            return "nasal_chandrabindu_anusvara"
        if r_tok.replace("ि", "ी") == h_tok.replace("ि", "ी"):
            return "i_ii_length"
        if r_tok.replace("ु", "ू") == h_tok.replace("ु", "ू"):
            return "u_uu_length"
        if any(r_tok.endswith(c) and h_tok == r_tok[:-len(c)] for c in MAITHILI_CLITICS) or any(
            h_tok.endswith(c) and r_tok == h_tok[:-len(c)] for c in MAITHILI_CLITICS
        ):
            return "clitic_split_or_merge"
        if h_tok.startswith(r_tok) or r_tok.startswith(h_tok):
            return "prefix_or_suffix_boundary_shift"
        return "lexical_or_phonetic"

    sub_category_counts: Counter[str] = Counter()
    for (rtok, htok), cnt in word_subs_nfc.items():
        sub_category_counts[_tag_sub(rtok, htok)] += cnt

    top_15_word_subs = [
        {"ref": r, "hyp": h, "count": cnt, "category": _tag_sub(r, h)}
        for (r, h), cnt in word_subs_nfc.most_common(15)
    ]
    top_15_word_subs_dmatra = [
        {"ref": r, "hyp": h, "count": cnt, "category": _tag_sub(r, h)}
        for (r, h), cnt in word_subs_dm.most_common(15)
    ]
    top_15_word_subs_clitic = [
        {"ref": r, "hyp": h, "count": cnt, "category": _tag_sub(r, h)}
        for (r, h), cnt in word_subs_clitic.most_common(15)
    ]
    top_15_word_subs_ortho_clitic = [
        {"ref": r, "hyp": h, "count": cnt, "category": _tag_sub(r, h)}
        for (r, h), cnt in word_subs_ortho_clitic.most_common(15)
    ]
    ortho_wer_scores = _score_pair_set(ortho_pairs, token_mode=True)
    ortho_cer_scores = _score_pair_set(ortho_pairs, token_mode=False)
    ortho_clitic_wer = _score_pair_set(ortho_clitic_pairs, token_mode=True)
    nospace_ortho_cer = _score_pair_set(
        [(r.replace(" ", ""), h.replace(" ", "")) for r, h in ortho_pairs],
        token_mode=False,
    )
    top_15_char_subs = [
        {
            "ref_char": r,
            "hyp_char": h,
            "ref_cp": f"U+{ord(r):04X}",
            "hyp_cp": f"U+{ord(h):04X}",
            "count": cnt,
        }
        for (r, h), cnt in char_subs_nfc.most_common(15)
    ]
    top_15_boundary_spans = [
        {"kind": k, "ref": r, "hyp": h, "count": cnt}
        for (k, r, h), cnt in boundary_examples_nfc.most_common(15)
    ]

    # Build report
    raw_wer_macro = round(sum(repo_wers) / len(repo_wers), 4)
    raw_cer_macro = round(sum(repo_cers) / len(repo_cers), 4)
    nfc_wer_scores = _score_pair_set(nfc_pairs, token_mode=True)
    nfc_cer_scores = _score_pair_set(nfc_pairs, token_mode=False)
    dm_wer_scores = _score_pair_set(dmatra_pairs, token_mode=True)
    dm_cer_scores = _score_pair_set(dmatra_pairs, token_mode=False)
    dms_wer_scores = _score_pair_set(dmatra_stacki_pairs, token_mode=True)
    dms_cer_scores = _score_pair_set(dmatra_stacki_pairs, token_mode=False)
    ns_nfc_cer = _score_pair_set(nospace_nfc_pairs, token_mode=False)
    ns_dm_cer = _score_pair_set(nospace_dmatra_pairs, token_mode=False)
    ns_dms_cer = _score_pair_set(nospace_stacki_pairs, token_mode=False)
    clitic_nfc_wer = _score_pair_set(clitic_nfc_pairs, token_mode=True)
    clitic_dm_wer = _score_pair_set(clitic_dmatra_pairs, token_mode=True)

    boundary_share_of_nfc_edits_pct = round(
        100.0 * tot_boundary_edits_nfc / max(tot_word_edits_nfc, 1), 2
    )
    boundary_share_of_dm_edits_pct = round(
        100.0 * tot_boundary_edits_dm / max(tot_word_edits_dm, 1), 2
    )
    wer_points_from_exact_spacing_micro = round(
        (tot_boundary_edits_nfc / max(tot_ref_words, 1)) * 100.0, 2
    )
    wer_points_from_dmatra_and_spacing_micro = round(
        ((tot_word_edits_nfc - tot_other_edits_dm) / max(tot_ref_words, 1)) * 100.0, 2
    )

    total_space_char_edits = char_edit_totals["space_ins"] + char_edit_totals["space_del"]
    total_all_char_edits = sum(char_edit_totals.values())

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "manifest": str(IN_MANIFEST.relative_to(REPO_ROOT)).replace("\\", "/"),
        "model": "IndicConformer-Mai 120M int8 ONNX (MIT)",
        "dataset": "Firoj112/maithili_syspin_female_tts_22050 (shard 0)",
        "license": "CC-BY-4.0",
        "clips": len(records),
        "total_ref_words": tot_ref_words,
        "a_raw_exact": {
            "repo_metrics_macro_wer": raw_wer_macro,
            "repo_metrics_macro_word_acc_pct": round(max(0.0, (1.0 - raw_wer_macro) * 100.0), 2),
            "repo_metrics_macro_cer": raw_cer_macro,
            "repo_metrics_macro_char_acc_pct": round(max(0.0, (1.0 - raw_cer_macro) * 100.0), 2),
            "pre_nfc_raw_unicode_wer": _score_pair_set(raw_uni_pairs, token_mode=True),
            "pre_nfc_raw_unicode_cer": _score_pair_set(raw_uni_pairs, token_mode=False),
            "nfc_nukta_wer": nfc_wer_scores,
            "nfc_nukta_cer": nfc_cer_scores,
        },
        "b_nfc_and_doubled_matra": {
            "nfc_plus_collapsed_same_matra_wer": dm_wer_scores,
            "nfc_plus_collapsed_same_matra_cer": dm_cer_scores,
            "nfc_plus_collapsed_same_matra_and_stacked_i_wer": dms_wer_scores,
            "nfc_plus_collapsed_same_matra_and_stacked_i_cer": dms_cer_scores,
            "ctc_doubled_matra_occurrences_in_hyp": dict(doubled_matra_hyp_hits.most_common()),
            "ctc_doubled_matra_occurrences_in_ref": dict(doubled_matra_ref_hits.most_common()),
            "total_doubled_matra_in_hyp": sum(doubled_matra_hyp_hits.values()),
            "total_doubled_matra_in_ref": sum(doubled_matra_ref_hits.values()),
        },
        "c_spacing_and_compound_analysis": {
            "space_insensitive_cer_nfc_nukta": ns_nfc_cer,
            "space_insensitive_cer_collapsed_same_matra": ns_dm_cer,
            "space_insensitive_cer_collapsed_same_and_stacked_i": ns_dms_cer,
            "maithili_clitic_attached_wer_nfc": clitic_nfc_wer,
            "maithili_clitic_attached_wer_collapsed_same_matra": clitic_dm_wer,
            "diagnostic_panchama_to_anusvara_plus_dmatra_wer": ortho_wer_scores,
            "diagnostic_panchama_to_anusvara_plus_dmatra_cer": ortho_cer_scores,
            "diagnostic_panchama_to_anusvara_plus_dmatra_nospace_cer": nospace_ortho_cer,
            "diagnostic_panchama_plus_clitic_wer": ortho_clitic_wer,
            "exact_boundary_aware_compound_wer_nfc": {
                "macro_rate": round(sum(compound_macro_nfc) / len(compound_macro_nfc), 4),
                "macro_acc_pct": round(max(0.0, (1.0 - sum(compound_macro_nfc) / len(compound_macro_nfc)) * 100.0), 2),
                "micro_rate": round(tot_other_edits_nfc / max(tot_ref_words, 1), 4),
                "micro_acc_pct": round(max(0.0, (1.0 - tot_other_edits_nfc / max(tot_ref_words, 1)) * 100.0), 2),
                "total_word_edits": tot_word_edits_nfc,
                "exact_boundary_only_edits": tot_boundary_edits_nfc,
                "non_boundary_edits": tot_other_edits_nfc,
                "boundary_share_of_all_word_edits_pct": boundary_share_of_nfc_edits_pct,
                "wer_points_purely_from_exact_spacing_micro": wer_points_from_exact_spacing_micro,
            },
            "exact_boundary_aware_compound_wer_collapsed_same_matra": {
                "macro_rate": round(sum(compound_macro_dm) / len(compound_macro_dm), 4),
                "macro_acc_pct": round(max(0.0, (1.0 - sum(compound_macro_dm) / len(compound_macro_dm)) * 100.0), 2),
                "micro_rate": round(tot_other_edits_dm / max(tot_ref_words, 1), 4),
                "micro_acc_pct": round(max(0.0, (1.0 - tot_other_edits_dm / max(tot_ref_words, 1)) * 100.0), 2),
                "total_word_edits": tot_word_edits_dm,
                "exact_boundary_only_edits": tot_boundary_edits_dm,
                "non_boundary_edits": tot_other_edits_dm,
                "boundary_share_of_all_word_edits_pct": boundary_share_of_dm_edits_pct,
                "wer_points_from_dmatra_and_exact_spacing_micro": wer_points_from_dmatra_and_spacing_micro,
            },
            "char_edit_counts_nfc": {
                **dict(char_edit_totals),
                "total_char_edits": total_all_char_edits,
                "space_edits_share_pct": round(
                    100.0 * total_space_char_edits / max(total_all_char_edits, 1), 2
                ),
            },
            "top_15_exact_boundary_merge_split_spans": top_15_boundary_spans,
        },
        "d_substitutions": {
            "word_sub_categories_nfc": dict(sub_category_counts.most_common()),
            "total_word_substitutions_nfc": sum(word_subs_nfc.values()),
            "total_word_deletions_nfc": sum(word_dels_nfc.values()),
            "total_word_insertions_nfc": sum(word_inss_nfc.values()),
            "top_15_word_substitutions_nfc": top_15_word_subs,
            "top_15_word_substitutions_collapsed_same_matra": top_15_word_subs_dmatra,
            "top_15_word_substitutions_clitic_attached": top_15_word_subs_clitic,
            "top_15_word_substitutions_ortho_and_clitic": top_15_word_subs_ortho_clitic,
            "top_15_non_spacing_char_substitutions_nfc": top_15_char_subs,
        },
    }

    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    OUT_REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Wrote {OUT_REPORT}")
    print(f"  Clips: {len(records)} | Ref words: {tot_ref_words}")
    print(f"  (a) Raw repo WER={raw_wer_macro:.4f} (micro={nfc_wer_scores['micro_rate']:.4f}) | CER={raw_cer_macro:.4f} (micro={nfc_cer_scores['micro_rate']:.4f})")
    print(f"  (a) Pre-NFC unicode WER={report['a_raw_exact']['pre_nfc_raw_unicode_wer']['macro_rate']:.4f} | CER={report['a_raw_exact']['pre_nfc_raw_unicode_cer']['macro_rate']:.4f}")
    print(f"  (b) NFC+collapsed_same_matra WER={dm_wer_scores['macro_rate']:.4f} (micro={dm_wer_scores['micro_rate']:.4f}) | CER={dm_cer_scores['macro_rate']:.4f} (micro={dm_cer_scores['micro_rate']:.4f})")
    print(f"  (b) +stacked_i WER={dms_wer_scores['macro_rate']:.4f} (micro={dms_wer_scores['micro_rate']:.4f}) | CER={dms_cer_scores['macro_rate']:.4f}")
    print(f"  (b) Doubled matra runs: hyp={sum(doubled_matra_hyp_hits.values())} vs ref={sum(doubled_matra_ref_hits.values())}")
    print(f"  (c) Space-insensitive CER: nfc={ns_nfc_cer['macro_rate']:.4f} | dmatra={ns_dm_cer['macro_rate']:.4f} | dmatra+stacki={ns_dms_cer['macro_rate']:.4f}")
    print(f"  (c) Clitic-attached WER: nfc={clitic_nfc_wer['macro_rate']:.4f} | dmatra={clitic_dm_wer['macro_rate']:.4f} | +panchama->anusvara={ortho_clitic_wer['macro_rate']:.4f}")
    print(f"  (c) Diagnostic panchama->anusvara+dmatra: WER={ortho_wer_scores['macro_rate']:.4f} | CER={ortho_cer_scores['macro_rate']:.4f} | nospace_CER={nospace_ortho_cer['macro_rate']:.4f}")
    print(f"  (c) Exact boundary-aware compound WER (NFC): macro={report['c_spacing_and_compound_analysis']['exact_boundary_aware_compound_wer_nfc']['macro_rate']:.4f} micro={report['c_spacing_and_compound_analysis']['exact_boundary_aware_compound_wer_nfc']['micro_rate']:.4f} | exact spacing={tot_boundary_edits_nfc}/{tot_word_edits_nfc} edits ({boundary_share_of_nfc_edits_pct}% of all word errors, {wer_points_from_exact_spacing_micro} WER pts)")
    print(f"  (c) Exact boundary-aware compound WER (dmatra): macro={report['c_spacing_and_compound_analysis']['exact_boundary_aware_compound_wer_collapsed_same_matra']['macro_rate']:.4f} micro={report['c_spacing_and_compound_analysis']['exact_boundary_aware_compound_wer_collapsed_same_matra']['micro_rate']:.4f} | exact spacing={tot_boundary_edits_dm}/{tot_word_edits_dm} edits ({boundary_share_of_dm_edits_pct}%)")
    print(f"  (c) Char space edits: {total_space_char_edits}/{total_all_char_edits} ({report['c_spacing_and_compound_analysis']['char_edit_counts_nfc']['space_edits_share_pct']}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
