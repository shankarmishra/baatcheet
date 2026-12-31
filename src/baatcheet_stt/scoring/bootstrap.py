"""Speaker-clustered paired bootstrap 95% confidence interval (SPEC §4.5, Vol 1 §5)."""

from __future__ import annotations

import random
from typing import Any, Iterable


def paired_bootstrap(
    rows: Iterable[tuple[str, int | float, int | float, int | float]],
    reps: int = 10000,
    seed: int = 7,
) -> tuple[float, float]:
    """Compute speaker-clustered paired bootstrap 95% CI for OI-WER(A) - OI-WER(B).

    Each row is `(speaker, errA, errB, words)`.
    Resamples speakers (not clips) with replacement `reps` times using `seed`.
    Returns `(ci_low, ci_high)` at the 2.5th and 97.5th percentiles.
    If the entire interval is > 0, model B has significantly fewer errors than model A.
    """
    if reps <= 0:
        raise ValueError("reps must be positive")

    by_speaker: dict[str, list[float]] = {}
    for speaker, err_a, err_b, words in rows:
        bucket = by_speaker.setdefault(str(speaker), [0.0, 0.0, 0.0])
        bucket[0] += float(err_a)
        bucket[1] += float(err_b)
        bucket[2] += float(words)

    groups = [vals for vals in by_speaker.values() if vals[2] > 0.0]
    if not groups:
        return 0.0, 0.0

    rng = random.Random(seed)
    n_groups = len(groups)
    diffs: list[float] = []
    for _ in range(reps):
        sum_diff = 0.0
        sum_words = 0.0
        for _ in range(n_groups):
            err_a, err_b, words = groups[rng.randrange(n_groups)]
            sum_diff += err_a - err_b
            sum_words += words
        diffs.append(sum_diff / sum_words if sum_words > 0.0 else 0.0)

    diffs.sort()
    low_idx = min(len(diffs) - 1, int(0.025 * reps))
    high_idx = min(len(diffs) - 1, int(0.975 * reps))
    return round(diffs[low_idx], 6), round(diffs[high_idx], 6)


def paired_bootstrap_summary(
    per_utt_a: list[dict[str, Any]],
    per_utt_b: list[dict[str, Any]],
    reps: int = 10000,
    seed: int = 7,
) -> dict[str, Any]:
    """Build a structured 95% CI summary comparing model A (baseline) vs model B (candidate)."""
    b_by_id = {str(item["id"]): item for item in per_utt_b}
    rows: list[tuple[str, int, int, int]] = []
    total_err_a = 0
    total_err_b = 0
    total_words = 0

    for item_a in per_utt_a:
        utt_id = str(item_a["id"])
        item_b = b_by_id.get(utt_id)
        if item_b is None:
            continue
        words = int(item_a.get("oi_words", 0))
        if words <= 0:
            continue
        err_a = int(item_a.get("oi_errors", 0))
        err_b = int(item_b.get("oi_errors", 0))
        speaker = str(item_a.get("speaker") or f"__spk_{utt_id}")
        rows.append((speaker, err_a, err_b, words))
        total_err_a += err_a
        total_err_b += err_b
        total_words += words

    if not rows or total_words == 0:
        return {
            "status": "unmeasured",
            "reps": reps,
            "seed": seed,
            "ci_low": None,
            "ci_high": None,
            "observed_diff_oi_wer": None,
            "b_significantly_better_than_a": None,
        }

    ci_low, ci_high = paired_bootstrap(rows, reps=reps, seed=seed)
    observed = round((total_err_a - total_err_b) / total_words, 6)
    return {
        "status": "measured",
        "reps": reps,
        "seed": seed,
        "num_utterances": len(rows),
        "num_speakers": len({r[0] for r in rows}),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "observed_diff_oi_wer": observed,
        "b_significantly_better_than_a": ci_low > 0.0,
    }
