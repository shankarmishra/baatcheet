"""Clean-room deterministic scoring engine for Baatcheet-STT."""

from baatcheet_stt.scoring.bootstrap import paired_bootstrap, paired_bootstrap_summary
from baatcheet_stt.scoring.metrics import (
    cer,
    char_accuracy_pct,
    edit_row,
    entity_accuracy_pct,
    evaluate_corpus,
    levenshtein_distance,
    negation_recall_pct,
    normalize_slots,
    oi_wer,
    oi_wer_details,
    oi_word_accuracy_pct,
    silence_hallucination_rate_pct,
    slice_metrics,
    wer,
    word_accuracy_pct,
)
from baatcheet_stt.scoring.normalizer import (
    NEGATION_TOKENS,
    fold_nukta,
    normalize_text,
    tokenize,
)

__all__ = [
    "NEGATION_TOKENS",
    "cer",
    "char_accuracy_pct",
    "edit_row",
    "entity_accuracy_pct",
    "evaluate_corpus",
    "fold_nukta",
    "levenshtein_distance",
    "negation_recall_pct",
    "normalize_slots",
    "normalize_text",
    "oi_wer",
    "oi_wer_details",
    "oi_word_accuracy_pct",
    "paired_bootstrap",
    "paired_bootstrap_summary",
    "silence_hallucination_rate_pct",
    "slice_metrics",
    "tokenize",
    "wer",
    "word_accuracy_pct",
]
