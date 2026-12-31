"""Windows-safe atomic manifest persistence, schema validation, and deduplication."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Iterable
import unicodedata

from .license_policy import validate_manifest_record_license

_NUKTA_FOLD_MAP = str.maketrans(
    {
        "\u0958": "\u0915",  # क़ -> क
        "\u0959": "\u0916",  # ख़ -> ख
        "\u095a": "\u0917",  # ग़ -> ग
        "\u095b": "\u091c",  # ज़ -> ज
        "\u095c": "\u0921",  # ड़ -> ड
        "\u095d": "\u0922",  # ढ़ -> ढ
        "\u095e": "\u092b",  # फ़ -> फ
        "\u095f": "\u092f",  # य़ -> य
        "\u0931": "\u0930",  # ऱ -> र
        "\u0934": "\u0933",  # ऴ -> ळ
        "\u0929": "\u0928",  # ऩ -> न
    }
)
_DIGIT_COMMA_RE = re.compile(r"(?<=\d),(?=\d)")
_DECIMAL_PROTECT_TOKEN = "\ue000"
_DIGIT_DOT_RE = re.compile(r"(?<=\d)\.(?=\d)")
_HYPHEN_SLASH_RE = re.compile(r"[-/\u2010\u2013\u2014\\]+")
_WHITESPACE_RE = re.compile(r"\s+")

VALID_VERIFICATION_STATUSES: frozenset[str] = frozenset(
    {"pending", "verified", "corrected", "rejected"}
)

REQUIRED_MANIFEST_FIELDS: tuple[str, ...] = (
    "id",
    "audio_filepath",
    "duration",
    "sample_rate",
    "channels",
    "bit_depth",
    "audio_sha256",
    "text",
    "speaker",
    "session",
    "source_id",
    "license",
    "verification_status",
)


def normalize_for_dedup(text: str) -> str:
    """Canonical text normalization matching Vol 1 §5 for duplicate utterance detection."""
    if not text:
        return ""
    s = unicodedata.normalize("NFC", text)
    s = s.translate(_NUKTA_FOLD_MAP).replace("\u093c", "")
    s = unicodedata.normalize("NFC", s)
    s = _DIGIT_COMMA_RE.sub("", s)
    s = _DIGIT_DOT_RE.sub(_DECIMAL_PROTECT_TOKEN, s)
    s = _HYPHEN_SLASH_RE.sub(" ", s)
    cleaned_chars: list[str] = []
    for ch in s:
        if ch == _DECIMAL_PROTECT_TOKEN:
            cleaned_chars.append(".")
            continue
        if ch.isspace():
            cleaned_chars.append(" ")
            continue
        cat = unicodedata.category(ch)
        if cat[0] in ("L", "M", "N"):
            if "A" <= ch <= "Z":
                cleaned_chars.append(chr(ord(ch) + 32))
            else:
                cleaned_chars.append(ch)
    return " ".join("".join(cleaned_chars).split())


def atomic_write_text(path: str | Path, content: str) -> Path:
    """Atomically write UTF-8 text on Windows/POSIX using NamedTemporaryFile + fsync + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
        return target
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def atomic_write_json(path: str | Path, payload: Any, *, indent: int = 2) -> Path:
    """Atomically write a JSON object or array."""
    serialized = json.dumps(payload, ensure_ascii=False, indent=indent) + "\n"
    return atomic_write_text(path, serialized)


def atomic_write_jsonl(path: str | Path, records: Iterable[dict[str, Any]]) -> Path:
    """Atomically write a sequence of dicts to a UTF-8 JSONL file."""
    lines = [json.dumps(rec, ensure_ascii=False) for rec in records]
    content = ("\n".join(lines) + "\n") if lines else ""
    return atomic_write_text(path, content)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read a UTF-8 JSONL file if it exists; return [] if missing or empty."""
    target = Path(path)
    if not target.exists():
        return []
    records: list[dict[str, Any]] = []
    with target.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                item = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSONL at {target}:{line_no}: {exc}") from exc
            if not isinstance(item, dict):
                raise ValueError(f"JSONL row at {target}:{line_no} must be a JSON object")
            records.append(item)
    return records


def build_manifest_record(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize a raw dict into the canonical Baatcheet-STT manifest schema."""
    text = str(raw.get("text") or "").strip()
    corrected = raw.get("corrected_transcript")
    if corrected is not None:
        corrected = str(corrected).strip()

    duration = float(raw.get("duration") or 0.0)
    chars_per_sec = raw.get("chars_per_sec")
    if chars_per_sec is None:
        chars_per_sec = round(len(text) / duration, 4) if duration > 0.0 and text else 0.0

    status = str(raw.get("verification_status") or "pending").strip().lower()
    if status not in VALID_VERIFICATION_STATUSES:
        status = "pending"

    model_transcripts = raw.get("model_transcripts")
    if not isinstance(model_transcripts, dict):
        model_transcripts = {"indicconformer": None, "qwen3_asr": None}
    else:
        model_transcripts = {
            "indicconformer": model_transcripts.get("indicconformer"),
            "qwen3_asr": model_transcripts.get("qwen3_asr"),
        }

    record: dict[str, Any] = {
        "id": str(raw["id"]),
        "audio_filepath": str(raw["audio_filepath"]).replace("\\", "/"),
        "duration": round(duration, 4),
        "sample_rate": int(raw.get("sample_rate") or 16000),
        "channels": int(raw.get("channels") or 1),
        "bit_depth": int(raw.get("bit_depth") or 16),
        "audio_sha256": str(raw.get("audio_sha256") or ""),
        "text": text,
        "text_deva": str(raw.get("text_deva") or ""),
        "text_verbatim": str(raw.get("text_verbatim") or text),
        "variants": raw.get("variants") if isinstance(raw.get("variants"), list) else [],
        "speaker": str(raw.get("speaker") or "spk_unknown"),
        "session": str(raw.get("session") or "ses_unknown"),
        "region": str(raw.get("region") or "unknown"),
        "age_band": str(raw.get("age_band") or "unknown"),
        "device": str(raw.get("device") or "unknown"),
        "channel": str(raw.get("channel") or "unknown"),
        "snr_db": float(raw.get("snr_db")) if raw.get("snr_db") is not None else None,
        "clipping_ratio": round(float(raw.get("clipping_ratio") or 0.0), 6),
        "speech_ratio": round(float(raw.get("speech_ratio") or 0.0), 4),
        "chars_per_sec": round(float(chars_per_sec), 4),
        "lang_mix": str(raw.get("lang_mix") or "hi-en"),
        "slices": list(raw.get("slices") or []),
        "entities": (
            dict(raw["entities"])
            if isinstance(raw.get("entities"), dict)
            else list(raw.get("entities") or [])
        ),
        "source_id": str(raw["source_id"]),
        "license": str(raw["license"]),
        "consent_id": raw.get("consent_id"),
        "tts_ready": bool(raw.get("tts_ready", False)),
        "tts_source_sample_rate": int(raw.get("tts_source_sample_rate") or raw.get("sample_rate") or 16000),
        "split": str(raw.get("split") or "unassigned"),
        "model_transcripts": model_transcripts,
        "corrected_transcript": corrected,
        "verification_status": status,
    }
    if "lineage" in raw and isinstance(raw["lineage"], dict):
        record["lineage"] = raw["lineage"]
    sidecar_path = raw.get("consent_sidecar_path")
    if isinstance(sidecar_path, (str, Path)) and str(sidecar_path).strip():
        record["consent_sidecar_path"] = str(sidecar_path)
    return record


def _resolve_manifest_text(record: dict[str, Any]) -> str:
    """Resolve canonical transcript matching _resolve_ref_text / resolve_ground_truth."""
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


def deduplicate_records(
    records: Iterable[dict[str, Any]],
    *,
    existing_hashes: set[str] | None = None,
    existing_speaker_texts: set[tuple[str, str]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deduplicate records by audio_sha256 and (speaker, normalized_text)."""
    seen_hashes: set[str] = set(existing_hashes or set())
    seen_pairs: set[tuple[str, str]] = set(existing_speaker_texts or set())
    kept: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    for rec in records:
        sha = str(rec.get("audio_sha256") or "").strip()
        speaker = str(rec.get("speaker") or "").strip()
        norm_text = normalize_for_dedup(_resolve_manifest_text(rec))

        if sha and sha in seen_hashes:
            rejected.append({**rec, "rejection_reason": "duplicate_audio_sha256"})
            continue

        pair = (speaker, norm_text)
        if speaker and norm_text and pair in seen_pairs:
            rejected.append({**rec, "rejection_reason": "duplicate_speaker_normalized_text"})
            continue

        if sha:
            seen_hashes.add(sha)
        if speaker and norm_text:
            seen_pairs.add(pair)
        kept.append(rec)

    return kept, rejected


def write_curated_and_rejected_manifests(
    curated_records: Iterable[dict[str, Any]],
    rejected_records: Iterable[dict[str, Any]],
    *,
    curated_path: str | Path,
    rejected_path: str | Path,
    require_consent_sidecar: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Validate license + dedup before atomically writing curated and rejected manifests."""
    final_curated: list[dict[str, Any]] = []
    final_rejected: list[dict[str, Any]] = list(rejected_records)

    for raw in curated_records:
        if str(raw.get("verification_status") or "").strip().lower() == "rejected":
            final_rejected.append(
                {
                    **raw,
                    "verification_status": "rejected",
                    "rejection_reason": raw.get("rejection_reason") or "verification_status_rejected",
                }
            )
            continue

        has_sidecar_path = bool(str(raw.get("consent_sidecar_path") or "").strip())
        decision = validate_manifest_record_license(
            raw,
            require_consent_sidecar=require_consent_sidecar or has_sidecar_path,
            allow_test_fixture=False,
        )
        if not decision.allowed:
            final_rejected.append(
                {
                    **raw,
                    "verification_status": "rejected",
                    "rejection_reason": decision.reason,
                }
            )
            continue
        normalized_rec = build_manifest_record({**raw, "license": decision.canonical_license})
        final_curated.append(normalized_rec)

    deduped, dup_rejected = deduplicate_records(final_curated)
    final_rejected.extend(dup_rejected)

    atomic_write_jsonl(curated_path, deduped)
    atomic_write_jsonl(rejected_path, final_rejected)
    return deduped, final_rejected
