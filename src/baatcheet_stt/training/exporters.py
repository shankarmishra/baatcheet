"""Fine-tuning manifest exporters for Qwen3-ASR and AI4Bharat NeMo IndicConformer (SPEC §4.6)."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Sequence

from baatcheet_stt.scoring.normalizer import normalize_text, tokenize
from baatcheet_stt.training.splitter import (
    load_jsonl,
    resolve_ground_truth,
    write_jsonl,
)

_DEVANAGARI_WORD_RE = re.compile(r"[\u0900-\u097f]+")


def _is_stale_text_deva(
    status: str,
    resolved: str,
    text_deva: str,
    text_verbatim: str,
) -> bool:
    if status != "corrected" or not text_deva:
        return False
    norm_deva = normalize_text(text_deva)
    norm_resolved = normalize_text(resolved)
    norm_verbatim = normalize_text(text_verbatim)
    if (
        norm_verbatim
        and (norm_deva == norm_verbatim or norm_deva in norm_verbatim)
        and norm_resolved != norm_deva
    ):
        return True
    deva_tokens = set(tokenize(text_deva))
    for tok in tokenize(resolved):
        if _DEVANAGARI_WORD_RE.search(tok) and tok not in deva_tokens:
            return True
    return False


def _is_eligible_for_export(record: dict[str, Any]) -> bool:
    status = str(record.get("verification_status") or "").strip().lower()
    if status == "rejected":
        return False
    lic = str(record.get("license") or "").strip().upper()
    if lic == "TEST-FIXTURE-ONLY":
        return False
    return True


def export_qwen3_asr(
    records: Sequence[dict[str, Any]],
    output_path: Path,
    language_prefix: str = "Hindi",
) -> dict[str, Any]:
    """Export Qwen3-ASR training/dev JSONL (`language Hindi<asr_text>...`)."""
    if language_prefix not in ("Hindi", "None"):
        raise ValueError(f"Unsupported Qwen3-ASR language_prefix: {language_prefix!r}")

    exported: list[dict[str, Any]] = []
    skipped = 0
    for rec in records:
        if not _is_eligible_for_export(rec):
            skipped += 1
            continue
        audio_path = str(rec.get("audio_filepath") or "").strip()
        if not audio_path:
            skipped += 1
            continue
        text = resolve_ground_truth(rec)
        exported.append(
            {
                "audio": audio_path,
                "text": f"language {language_prefix}<asr_text>{text}",
            }
        )

    sha256 = write_jsonl(output_path, exported)
    return {
        "path": str(output_path),
        "count": len(exported),
        "skipped": skipped,
        "sha256": sha256,
        "language_prefix": language_prefix,
    }


def export_indicconformer_nemo(
    records: Sequence[dict[str, Any]],
    output_path: Path,
    use_text_deva: bool = True,
) -> dict[str, Any]:
    """Export NeMo CTC JSONL (`indicconformer_*.json`), excluding empty/silence clips."""
    exported: list[dict[str, Any]] = []
    skipped_silence_or_empty = 0
    skipped_ineligible = 0

    for rec in records:
        if not _is_eligible_for_export(rec):
            skipped_ineligible += 1
            continue
        lang_mix = str(rec.get("lang_mix") or "").strip().lower()
        status = str(rec.get("verification_status") or "").strip().lower()
        resolved = resolve_ground_truth(rec)
        text_deva = str(rec.get("text_deva") or "").strip()
        text_verbatim = str(rec.get("text_verbatim") or "").strip()
        if _is_stale_text_deva(status, resolved, text_deva, text_verbatim):
            text_deva = ""
        text_val = text_deva if (use_text_deva and text_deva) else resolved
        if lang_mix == "silence" or not resolved or not text_val:
            skipped_silence_or_empty += 1
            continue
        audio_path = str(rec.get("audio_filepath") or "").strip()
        if not audio_path:
            skipped_ineligible += 1
            continue
        duration = float(rec.get("duration") or 0.0)
        if duration <= 0.0:
            skipped_ineligible += 1
            continue
        exported.append(
            {
                "audio_filepath": audio_path,
                "duration": round(duration, 4),
                "text": text_val,
            }
        )

    sha256 = write_jsonl(output_path, exported)
    return {
        "path": str(output_path),
        "count": len(exported),
        "skipped_silence_or_empty": skipped_silence_or_empty,
        "skipped_ineligible": skipped_ineligible,
        "sha256": sha256,
    }


def export_all_splits(
    train_manifest: Path,
    dev_manifest: Path,
    exports_dir: Path,
    language_prefix: str = "Hindi",
    use_text_deva: bool = True,
) -> dict[str, Any]:
    """Export train/dev manifests for both Qwen3-ASR and IndicConformer."""
    train_records = load_jsonl(train_manifest)
    dev_records = load_jsonl(dev_manifest)
    exports_dir.mkdir(parents=True, exist_ok=True)

    return {
        "qwen3_asr_train": export_qwen3_asr(
            train_records,
            exports_dir / "qwen3_asr_train.jsonl",
            language_prefix=language_prefix,
        ),
        "qwen3_asr_dev": export_qwen3_asr(
            dev_records,
            exports_dir / "qwen3_asr_dev.jsonl",
            language_prefix=language_prefix,
        ),
        "indicconformer_train": export_indicconformer_nemo(
            train_records,
            exports_dir / "indicconformer_train.json",
            use_text_deva=use_text_deva,
        ),
        "indicconformer_dev": export_indicconformer_nemo(
            dev_records,
            exports_dir / "indicconformer_dev.json",
            use_text_deva=use_text_deva,
        ),
    }
