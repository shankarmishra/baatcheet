"""Speaker-, session-, and normalized-text-disjoint dataset splitter (SPEC §4.5)."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import tempfile
from typing import Any, Sequence

from baatcheet_stt.scoring.normalizer import normalize_text

DEFAULT_SPLIT_RATIOS: dict[str, float] = {
    "train": 0.70,
    "dev": 0.10,
    "benchmark": 0.10,
    "sealed": 0.10,
}

_SPLIT_PRIORITY = ("sealed", "benchmark", "dev", "train")


def resolve_ground_truth(record: dict[str, Any]) -> str:
    """Resolve canonical ground-truth transcript (`corrected_transcript` if present, else `text`)."""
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


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load non-empty JSONL lines from disk."""
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records


def atomic_write_text(path: Path, content: str) -> None:
    """Windows-safe atomic write using temp file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def write_jsonl(path: Path, records: Sequence[dict[str, Any]]) -> str:
    """Atomically write JSONL records and return SHA-256 hex digest of the file."""
    lines = [json.dumps(rec, ensure_ascii=False) for rec in records]
    payload = ("\n".join(lines) + "\n") if lines else ""
    atomic_write_text(path, payload)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _build_connected_components(records: Sequence[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Group clips into connected components sharing `speaker` OR `session`."""
    n = len(records)
    if n == 0:
        return []

    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    speaker_first: dict[str, int] = {}
    session_first: dict[str, int] = {}

    for idx, rec in enumerate(records):
        spk = str(rec.get("speaker") or "").strip()
        ses = str(rec.get("session") or "").strip()
        if spk:
            if spk in speaker_first:
                union(speaker_first[spk], idx)
            else:
                speaker_first[spk] = idx
        if ses:
            if ses in session_first:
                union(session_first[ses], idx)
            else:
                session_first[ses] = idx

    groups: dict[int, list[dict[str, Any]]] = {}
    for idx, rec in enumerate(records):
        root = find(idx)
        groups.setdefault(root, []).append(rec)

    components = list(groups.values())
    components.sort(key=lambda comp: (str(comp[0].get("id", "")), len(comp)))
    return components


def _assign_components_to_splits(
    components: list[list[dict[str, Any]]],
    ratios: dict[str, float],
    seed: int,
) -> dict[str, list[dict[str, Any]]]:
    active_splits = [name for name, ratio in ratios.items() if ratio > 0.0]
    if not active_splits:
        raise ValueError("At least one split must have a positive ratio")
    if len(components) < len(active_splits):
        raise ValueError(
            f"Insufficient speaker/session connected components ({len(components)}) "
            f"for {len(active_splits)} active splits ({active_splits})."
        )

    rng = random.Random(seed)
    shuffled = list(components)
    rng.shuffle(shuffled)
    shuffled.sort(key=len, reverse=True)

    total_clips = sum(len(c) for c in shuffled)
    total_ratio = sum(ratios[s] for s in active_splits)
    targets = {s: total_clips * (ratios[s] / total_ratio) for s in active_splits}

    assigned: dict[str, list[dict[str, Any]]] = {s: [] for s in active_splits}
    counts = {s: 0 for s in active_splits}
    empty_splits = set(active_splits)

    for idx, comp in enumerate(shuffled):
        remaining = len(shuffled) - idx
        if remaining == len(empty_splits):
            chosen = max(
                empty_splits,
                key=lambda s: (targets[s], ratios[s], s),
            )
        else:
            chosen = max(
                active_splits,
                key=lambda s: (
                    (targets[s] - counts[s]) / max(1.0, targets[s]),
                    1 if s in empty_splits else 0,
                    ratios[s],
                    s,
                ),
            )
        assigned[chosen].extend(comp)
        counts[chosen] += len(comp)
        empty_splits.discard(chosen)

    return assigned


def verify_split_leakage(splits: dict[str, Sequence[dict[str, Any]]]) -> dict[str, Any]:
    """Verify zero speaker, session, and normalized-text overlap across all split pairs."""
    split_names = list(splits.keys())
    speakers_by_split: dict[str, set[str]] = {}
    sessions_by_split: dict[str, set[str]] = {}
    texts_by_split: dict[str, set[str]] = {}

    for name, recs in splits.items():
        speakers_by_split[name] = {
            str(r.get("speaker")).strip()
            for r in recs
            if str(r.get("speaker") or "").strip()
        }
        sessions_by_split[name] = {
            str(r.get("session")).strip()
            for r in recs
            if str(r.get("session") or "").strip()
        }
        texts_by_split[name] = {
            norm
            for r in recs
            if (norm := normalize_text(resolve_ground_truth(r)))
        }

    speaker_overlap_count = 0
    session_overlap_count = 0
    text_overlap_count = 0
    pair_details: list[dict[str, Any]] = []

    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            a, b = split_names[i], split_names[j]
            spk_ov = sorted(speakers_by_split[a] & speakers_by_split[b])
            ses_ov = sorted(sessions_by_split[a] & sessions_by_split[b])
            txt_ov = sorted(texts_by_split[a] & texts_by_split[b])
            speaker_overlap_count += len(spk_ov)
            session_overlap_count += len(ses_ov)
            text_overlap_count += len(txt_ov)
            pair_details.append(
                {
                    "pair": [a, b],
                    "speaker_overlap": len(spk_ov),
                    "session_overlap": len(ses_ov),
                    "normalized_text_overlap": len(txt_ov),
                }
            )

    return {
        "speaker_overlap": speaker_overlap_count,
        "session_overlap": session_overlap_count,
        "normalized_text_overlap": text_overlap_count,
        "all_pairs_verified": (
            speaker_overlap_count == 0
            and session_overlap_count == 0
            and text_overlap_count == 0
        ),
        "pairs": pair_details,
    }


def split_records(
    records: Sequence[dict[str, Any]],
    ratios: dict[str, float] | None = None,
    seed: int = 7,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Split manifest records into speaker/session/text-disjoint buckets."""
    effective_ratios = dict(ratios or DEFAULT_SPLIT_RATIOS)
    eligible: list[dict[str, Any]] = []
    excluded_rejected = 0
    excluded_test_fixture = 0

    for rec in records:
        if str(rec.get("verification_status") or "").strip().lower() == "rejected":
            excluded_rejected += 1
            continue
        if str(rec.get("license") or "").strip().upper() == "TEST-FIXTURE-ONLY":
            excluded_test_fixture += 1
            continue
        eligible.append(dict(rec))

    components = _build_connected_components(eligible)
    raw_splits = _assign_components_to_splits(components, effective_ratios, seed=seed)

    # Enforce zero normalized-text overlap across all split pairs, preserving held-out sets first.
    priority_order = [s for s in _SPLIT_PRIORITY if s in raw_splits] + [
        s for s in raw_splits if s not in _SPLIT_PRIORITY
    ]
    seen_texts: dict[str, str] = {}
    deduped_ids: list[str] = []
    final_splits: dict[str, list[dict[str, Any]]] = {s: [] for s in raw_splits}

    for split_name in priority_order:
        for rec in raw_splits[split_name]:
            norm = normalize_text(resolve_ground_truth(rec))
            if norm and norm in seen_texts and seen_texts[norm] != split_name:
                deduped_ids.append(str(rec.get("id", "")))
                continue
            if norm:
                seen_texts[norm] = split_name
            updated = dict(rec)
            updated["split"] = split_name
            final_splits[split_name].append(updated)

    empty_active_splits = [
        name
        for name, recs in final_splits.items()
        if effective_ratios.get(name, 0.0) > 0.0 and len(recs) == 0
    ]
    if empty_active_splits:
        raise ValueError(
            "Active split(s) became empty after cross-split normalized-text deduplication: "
            + ", ".join(empty_active_splits)
        )

    leakage = verify_split_leakage(final_splits)
    if not leakage["all_pairs_verified"]:
        raise RuntimeError(f"Split leakage check failed: {leakage}")

    meta = {
        "seed": seed,
        "ratios": effective_ratios,
        "component_count": len(components),
        "excluded_counts": {
            "rejected": excluded_rejected,
            "test_fixture_only": excluded_test_fixture,
            "text_overlap_deduped": len(deduped_ids),
        },
        "deduped_text_overlap_ids": deduped_ids,
        "leakage_checks": leakage,
    }
    return final_splits, meta


def split_manifest(
    input_manifest: Path,
    output_dir: Path,
    ratios: dict[str, float] | None = None,
    seed: int = 7,
) -> dict[str, Any]:
    """Load manifest JSONL, split deterministically, and write split JSONLs + split_lock.json."""
    records = load_jsonl(input_manifest)
    final_splits, meta = split_records(records, ratios=ratios, seed=seed)

    output_dir.mkdir(parents=True, exist_ok=True)
    splits_meta: dict[str, Any] = {}
    for split_name, recs in final_splits.items():
        split_path = output_dir / f"{split_name}.jsonl"
        digest = write_jsonl(split_path, recs)
        splits_meta[split_name] = {
            "path": str(split_path),
            "count": len(recs),
            "sha256": digest,
            "speakers": sorted(
                {str(r.get("speaker")).strip() for r in recs if str(r.get("speaker") or "").strip()}
            ),
            "sessions": sorted(
                {str(r.get("session")).strip() for r in recs if str(r.get("session") or "").strip()}
            ),
        }

    lock_payload = {
        "schema_version": "1.0",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "input_manifest": str(input_manifest),
        "input_sha256": _sha256_file(input_manifest) if input_manifest.exists() else None,
        "seed": meta["seed"],
        "ratios": meta["ratios"],
        "component_count": meta["component_count"],
        "excluded_counts": meta["excluded_counts"],
        "deduped_text_overlap_ids": meta["deduped_text_overlap_ids"],
        "splits": splits_meta,
        "leakage_checks": meta["leakage_checks"],
    }

    lock_path = output_dir / "split_lock.json"
    atomic_write_text(lock_path, json.dumps(lock_payload, indent=2, ensure_ascii=False) + "\n")
    lock_payload["split_lock_path"] = str(lock_path)
    return lock_payload
