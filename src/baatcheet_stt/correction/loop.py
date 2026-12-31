"""Iterative batch transcript testing and one-by-one correction loop.

Implements SPEC.md §4.4:
- Evaluates IndicConformer and Qwen3-ASR transcripts clip-by-clip.
- Repairs inaccurate transcripts deterministically, updating BOTH
  `corrected_transcript` and `text`, preserving prior `text` in `text_verbatim`,
  recomputing `chars_per_sec`, and rebuilding `variants`.
- Persists `corrected_manifest.jsonl` immediately after every clip using
  Windows-safe atomic `os.replace`, appends to `correction_log.jsonl`, and
  maintains resumable `loop_state.json`.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any

from baatcheet_stt.correction.stt_adapters import (
    IndicConformerAdapter,
    Qwen3ASRAdapter,
    SttModelAdapter,
)
from baatcheet_stt.correction.text_utils import rebuild_variants
from baatcheet_stt.correction.verifier import VerificationResult, verify_clip


@dataclass
class LoopConfig:
    """Configuration for the iterative transcript testing & correction loop."""

    batch_size: int = 10
    max_iterations: int = 5
    max_clips: int = 50
    target_accuracy_pct: float = 95.0
    plateau_rounds: int = 2
    min_improvement_pct: float = 0.5
    clip_error_threshold: float = 0.05
    use_live_adapters: bool = False
    use_manifest_transcripts_fallback: bool = True

    def __post_init__(self) -> None:
        if self.batch_size <= 0:
            raise ValueError("batch_size must be >= 1")
        if self.max_iterations <= 0:
            raise ValueError("max_iterations must be >= 1")
        if self.max_clips < 0:
            raise ValueError("max_clips must be >= 0")
        if self.plateau_rounds <= 0:
            raise ValueError("plateau_rounds must be >= 1")


def atomic_write_text(path: Path, content: str) -> None:
    """Write text to path atomically via NamedTemporaryFile + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(path.parent),
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
            newline="\n",
        ) as tmp_file:
            tmp_path = tmp_file.name
            tmp_file.write(content)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise


def append_jsonl_line(path: Path, payload: dict[str, Any]) -> None:
    """Append a single JSONL line and fsync to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(payload, ensure_ascii=False) + "\n"
    with open(path, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(line)
        fh.flush()
        os.fsync(fh.fileno())


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL manifest file into a list of dictionaries."""
    records: list[dict[str, Any]] = []
    if not path.is_file():
        return records
    with open(path, "r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, 1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Expected JSON object on line {line_no} of {path}")
            records.append(obj)
    return records


def _read_correction_log_tolerant(log_file: Path) -> list[dict[str, Any]]:
    """Read correction_log.jsonl, recovering if ONLY the final non-empty line was truncated mid-write."""
    if not log_file.is_file():
        return []
    with open(log_file, "r", encoding="utf-8") as fh:
        raw_lines = fh.readlines()

    non_empty = [
        (line_no, raw_line.strip())
        for line_no, raw_line in enumerate(raw_lines, 1)
        if raw_line.strip()
    ]
    if not non_empty:
        return []

    events: list[dict[str, Any]] = []
    truncated_trailing = False
    last_idx = len(non_empty) - 1
    for idx, (line_no, stripped) in enumerate(non_empty):
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            if idx < last_idx:
                raise ValueError(f"Invalid JSON on line {line_no} of {log_file}: {exc}") from exc
            truncated_trailing = True
            break
        if not isinstance(obj, dict):
            raise ValueError(f"Expected JSON object on line {line_no} of {log_file}")
        events.append(obj)

    if truncated_trailing:
        atomic_write_text(log_file, serialize_jsonl(events))

    return events


def serialize_jsonl(records: list[dict[str, Any]]) -> str:
    """Serialize manifest records as UTF-8 JSONL."""
    if not records:
        return ""
    return "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _compute_dataset_accuracy_pct(records: list[dict[str, Any]]) -> float | None:
    """Compute percentage of non-rejected records that are verified or corrected."""
    active = [r for r in records if r.get("verification_status") != "rejected"]
    if not active:
        return None
    accurate = sum(
        1 for r in active if r.get("verification_status") in {"verified", "corrected"}
    )
    return round((accurate / len(active)) * 100.0, 4)


def _merge_resume_records(
    input_records: list[dict[str, Any]],
    output_records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Overlay previously persisted output_records onto input_records by clip id."""
    if not output_records:
        return [dict(r) for r in input_records]
    if not input_records:
        return [dict(r) for r in output_records]

    out_by_id = {str(r.get("id")): dict(r) for r in output_records if r.get("id") is not None}
    merged: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for rec in input_records:
        cid = str(rec.get("id")) if rec.get("id") is not None else ""
        if cid and cid in out_by_id:
            merged.append(out_by_id[cid])
            seen_ids.add(cid)
        else:
            merged.append(dict(rec))
            if cid:
                seen_ids.add(cid)
    for rec in output_records:
        cid = str(rec.get("id")) if rec.get("id") is not None else ""
        if cid and cid not in seen_ids:
            merged.append(dict(rec))
            seen_ids.add(cid)
    return merged


_DEVA_CHAR_RE = re.compile(r"[\u0900-\u097f]")


def _sync_text_deva(record: dict[str, Any], prev_text: str, new_text: str) -> None:
    """Keep text_deva aligned whenever record['text'] changes."""
    if prev_text == new_text:
        return
    if new_text == "" or _DEVA_CHAR_RE.search(new_text):
        if record.get("text_deva") or _DEVA_CHAR_RE.search(new_text) or "text_deva" in record:
            record["text_deva"] = new_text
    elif record.get("text_deva"):
        record["text_deva"] = ""


def _event_initial_is_accurate(ev: dict[str, Any]) -> bool:
    """Determine pre-correction accuracy from a committed correction_log event."""
    if "initial_is_accurate" in ev and ev["initial_is_accurate"] is not None:
        return bool(ev["initial_is_accurate"])
    if "is_accurate_before" in ev and ev["is_accurate_before"] is not None:
        return bool(ev["is_accurate_before"])
    return ev.get("action") == "verified"


def _apply_clip_outcome(
    record: dict[str, Any],
    result: VerificationResult,
) -> tuple[str, str, str]:
    """Mutate a single manifest record based on VerificationResult.

    Returns (action, previous_text, updated_text).
    """
    prev_text = str(record.get("text", "") or "")
    # Update model_transcripts with any non-None transcripts produced
    existing_mt = record.get("model_transcripts")
    mt: dict[str, Any] = dict(existing_mt) if isinstance(existing_mt, dict) else {}
    for model_key, m_res in result.model_results.items():
        if m_res.get("transcript") is not None:
            mt[model_key] = m_res["transcript"]
    if mt:
        record["model_transcripts"] = mt

    has_evaluated_model = any(
        m_res.get("transcript") is not None for m_res in result.model_results.values()
    )
    if not has_evaluated_model:
        if not record.get("verification_status"):
            record["verification_status"] = "pending"
        return "unmeasured_pending", prev_text, prev_text

    if not result.is_accurate and result.suggested_transcript is not None:
        if not record.get("text_verbatim"):
            record["text_verbatim"] = prev_text
        updated_text = result.suggested_transcript
        record["corrected_transcript"] = updated_text
        record["text"] = updated_text
        _sync_text_deva(record, prev_text, updated_text)
        duration = float(record.get("duration") or 0.0)
        record["chars_per_sec"] = (
            round(len(updated_text) / duration, 4) if duration > 0.0 else 0.0
        )
        record["variants"] = rebuild_variants(updated_text, record.get("variants"))
        record["verification_status"] = "corrected"
        return "corrected", prev_text, updated_text

    if result.is_accurate:
        ref_text = result.reference_text
        if prev_text != ref_text and not record.get("text_verbatim"):
            record["text_verbatim"] = prev_text
        record["corrected_transcript"] = ref_text
        record["text"] = ref_text
        _sync_text_deva(record, prev_text, ref_text)
        if prev_text != ref_text:
            duration = float(record.get("duration") or 0.0)
            record["chars_per_sec"] = (
                round(len(ref_text) / duration, 4) if duration > 0.0 else 0.0
            )
            record["variants"] = rebuild_variants(ref_text, record.get("variants"))
        record["verification_status"] = "verified"
        return "verified", prev_text, ref_text

    if not record.get("verification_status"):
        record["verification_status"] = "pending"
    return "unrepaired_pending", prev_text, prev_text


def run_correction_loop(
    *,
    input_manifest: Path,
    output_manifest: Path,
    log_file: Path,
    state_file: Path,
    config: LoopConfig | None = None,
    adapters: dict[str, SttModelAdapter] | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Run the iterative transcript verification and one-by-one correction loop."""
    cfg = config or LoopConfig()

    if adapters is None and cfg.use_live_adapters:
        adapters = {
            "indicconformer": IndicConformerAdapter(),
            "qwen3_asr": Qwen3ASRAdapter(),
        }

    prior_state: dict[str, Any] = {}
    if resume and state_file.is_file():
        with open(state_file, "r", encoding="utf-8") as fh:
            loaded = json.load(fh)
            if isinstance(loaded, dict):
                prior_state = loaded

    logged_events: list[dict[str, Any]] = []
    logged_by_id: dict[str, dict[str, Any]] = {}
    if resume:
        input_records = read_jsonl(input_manifest) if input_manifest.is_file() else []
        output_records = read_jsonl(output_manifest) if output_manifest.is_file() else []
        if not input_records and not output_records and not input_manifest.is_file() and not output_manifest.is_file():
            raise FileNotFoundError(
                f"Neither input manifest ({input_manifest}) nor output manifest ({output_manifest}) exists for --resume."
            )
        records = _merge_resume_records(input_records, output_records)
        if log_file.is_file():
            for ev in _read_correction_log_tolerant(log_file):
                ev_cid = str(ev.get("clip_id") or "")
                if ev_cid and ev_cid not in logged_by_id:
                    logged_by_id[ev_cid] = ev
                    logged_events.append(ev)
        else:
            atomic_write_text(log_file, "")

        # Crash-safe reconciliation across input_manifest, corrected_manifest.jsonl,
        # correction_log.jsonl, and loop_state.json:
        # 1) If a clip was pending in input_manifest, mutated in corrected_manifest.jsonl
        #    (or marked in prior_state["processed_ids"]), but NOT committed to correction_log.jsonl,
        #    revert it to its input_manifest record so it is re-processed & logged cleanly.
        # 2) If a clip WAS committed to correction_log.jsonl (e.g. crash before loop_state.json
        #    or before corrected_manifest.jsonl), fast-forward records and counters from the log.
        input_by_id = {
            str(r.get("id") or f"__row_{idx}"): r
            for idx, r in enumerate(input_records)
        }
        prior_processed_set = {str(cid) for cid in prior_state.get("processed_ids", [])}
        manifest_reconciled = False
        for idx, rec in enumerate(records):
            cid = str(rec.get("id") or f"__row_{idx}")
            if cid in logged_by_id:
                ev = logged_by_id[cid]
                ev_action = ev.get("action")
                if ev_action in {"verified", "corrected"} and rec.get("verification_status") not in {
                    "verified",
                    "corrected",
                    "rejected",
                }:
                    updated_txt = str(ev.get("updated_text", "") or "")
                    prev_txt = str(rec.get("text", "") or "")
                    if prev_txt != updated_txt and not rec.get("text_verbatim"):
                        rec["text_verbatim"] = prev_txt
                    rec["corrected_transcript"] = updated_txt
                    rec["text"] = updated_txt
                    _sync_text_deva(rec, prev_txt, updated_txt)
                    duration = float(rec.get("duration") or 0.0)
                    rec["chars_per_sec"] = (
                        round(len(updated_txt) / duration, 4) if duration > 0.0 else 0.0
                    )
                    rec["variants"] = rebuild_variants(updated_txt, rec.get("variants"))
                    rec["verification_status"] = ev_action
                    manifest_reconciled = True
            else:
                in_rec = input_by_id.get(cid)
                in_status = str(in_rec.get("verification_status") or "pending") if in_rec else None
                cur_status = str(rec.get("verification_status") or "pending")
                crashed_before_log = (
                    (in_rec is not None and in_status not in {"verified", "corrected", "rejected"} and cur_status in {"verified", "corrected"})
                    or (cid in prior_processed_set and in_rec is not None and in_status not in {"verified", "corrected", "rejected"})
                )
                if crashed_before_log and in_rec is not None:
                    records[idx] = dict(in_rec)
                    manifest_reconciled = True

        if not output_manifest.is_file() or manifest_reconciled:
            atomic_write_text(output_manifest, serialize_jsonl(records))
    else:
        if not input_manifest.is_file():
            raise FileNotFoundError(f"Input manifest not found: {input_manifest}")
        records = read_jsonl(input_manifest)
        # Fresh run: reset log_file and output_manifest
        log_file.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(log_file, "")
        atomic_write_text(output_manifest, serialize_jsonl(records))

    if resume:
        processed_ids = [str(ev["clip_id"]) for ev in logged_events]
        processed_set = set(processed_ids)
        logged_set = set(processed_ids)
        clips_corrected = sum(1 for ev in logged_events if ev.get("action") == "corrected")
        clips_verified = sum(1 for ev in logged_events if ev.get("action") == "verified")
        unrepaired_pending_count = sum(
            1 for ev in logged_events if ev.get("action") == "unrepaired_pending"
        )
        clips_processed = len(processed_ids)
        max_logged_iter = max(
            (int(ev.get("iteration", 0)) for ev in logged_events),
            default=0,
        )
        iterations_completed = max(
            int(prior_state.get("iterations_completed", 0)) if logged_events else 0,
            max_logged_iter,
        )
    else:
        processed_ids = []
        processed_set = set()
        logged_set = set()
        iterations_completed = 0
        clips_corrected = 0
        clips_verified = 0
        unrepaired_pending_count = 0
        clips_processed = 0

    pre_verified_external_count = sum(
        1
        for idx, r in enumerate(records)
        if r.get("verification_status") in {"verified", "corrected"}
        and str(r.get("id") or f"__row_{idx}") not in processed_set
    )
    logged_accurate_before_count = sum(
        1 for ev in logged_events if _event_initial_is_accurate(ev)
    ) if resume else 0
    initial_accurate_before_count = pre_verified_external_count + logged_accurate_before_count
    evaluated_total = pre_verified_external_count + clips_processed
    initial_accuracy_pct: float | None = (
        round((initial_accurate_before_count / evaluated_total) * 100.0, 4)
        if evaluated_total > 0
        else None
    )

    def _pending_indices() -> list[int]:
        out: list[int] = []
        for idx, rec in enumerate(records):
            status = str(rec.get("verification_status") or "pending")
            cid = str(rec.get("id") or f"__row_{idx}")
            if status in {"verified", "corrected", "rejected"}:
                continue
            if cid in processed_set:
                continue
            out.append(idx)
        return out

    def _build_state(
        *,
        status: str,
        stop_reason: str | None,
        final_acc: float | None,
        init_acc: float | None,
    ) -> dict[str, Any]:
        return {
            "status": status,
            "stop_reason": stop_reason,
            "iterations_completed": iterations_completed,
            "clips_processed": clips_processed,
            "clips_corrected": clips_corrected,
            "clips_verified": clips_verified,
            "unrepaired_pending_count": unrepaired_pending_count,
            "processed_ids": list(processed_ids),
            "initial_accuracy_pct": init_acc,
            "final_accuracy_pct": final_acc,
            "accuracy_pct": final_acc,
            "batch_size": cfg.batch_size,
            "max_iterations": cfg.max_iterations,
            "max_clips": cfg.max_clips,
            "target_accuracy_pct": cfg.target_accuracy_pct,
            "plateau_rounds": cfg.plateau_rounds,
            "min_improvement_pct": cfg.min_improvement_pct,
            "updated_at": _utc_now_iso(),
        }

    # Handle 0 pending clips cleanly without ZeroDivisionError
    pending = _pending_indices()
    if not pending:
        acc = _compute_dataset_accuracy_pct(records)
        if initial_accuracy_pct is None:
            evaluated_total = pre_verified_external_count + clips_processed
            if logged_events and evaluated_total > 0:
                initial_accuracy_pct = round(
                    (initial_accurate_before_count / evaluated_total) * 100.0, 4
                )
            else:
                initial_accuracy_pct = acc
        if not output_manifest.is_file():
            atomic_write_text(output_manifest, serialize_jsonl(records))
        if not log_file.is_file():
            atomic_write_text(log_file, "")
        final_state = _build_state(
            status="completed",
            stop_reason="all_clips_verified",
            final_acc=acc,
            init_acc=initial_accuracy_pct,
        )
        atomic_write_text(state_file, json.dumps(final_state, indent=2, ensure_ascii=False) + "\n")
        return final_state

    if clips_processed >= cfg.max_clips:
        acc = _compute_dataset_accuracy_pct(records)
        if initial_accuracy_pct is None:
            initial_accuracy_pct = acc
        final_state = _build_state(
            status="completed",
            stop_reason="max_clips_reached",
            final_acc=acc,
            init_acc=initial_accuracy_pct,
        )
        atomic_write_text(state_file, json.dumps(final_state, indent=2, ensure_ascii=False) + "\n")
        return final_state

    iterations_this_run = 0
    no_improve_streak = 0
    prev_round_acc = _compute_dataset_accuracy_pct(records) or 0.0
    stop_reason: str = "all_clips_verified"

    while True:
        pending = _pending_indices()
        if not pending:
            stop_reason = "all_clips_verified"
            break
        if clips_processed >= cfg.max_clips:
            stop_reason = "max_clips_reached"
            break
        if iterations_this_run >= cfg.max_iterations:
            stop_reason = "max_iterations_reached"
            break

        budget = cfg.max_clips - clips_processed
        take = min(cfg.batch_size, budget, len(pending))
        batch_indices = pending[:take]

        iterations_completed += 1
        iterations_this_run += 1

        for idx in batch_indices:
            rec = records[idx]
            cid = str(rec.get("id") or f"__row_{idx}")
            res = verify_clip(
                rec,
                adapters=adapters,
                clip_error_threshold=cfg.clip_error_threshold,
                use_manifest_transcripts_fallback=cfg.use_manifest_transcripts_fallback,
            )

            if res.is_accurate:
                initial_accurate_before_count += 1

            action, prev_text, updated_text = _apply_clip_outcome(rec, res)
            if action == "corrected":
                clips_corrected += 1
            elif action == "verified":
                clips_verified += 1
            elif action == "unrepaired_pending":
                unrepaired_pending_count += 1

            if cid not in processed_set:
                processed_set.add(cid)
                processed_ids.append(cid)
            clips_processed += 1

            # Update running initial/final accuracy snapshots
            active_count = sum(
                1 for r in records if r.get("verification_status") != "rejected"
            )
            evaluated_total = pre_verified_external_count + clips_processed
            if evaluated_total > 0:
                initial_accuracy_pct = round(
                    (initial_accurate_before_count / evaluated_total) * 100.0, 4
                )

            current_acc = _compute_dataset_accuracy_pct(records)

            # Immediately persist corrected_manifest.jsonl atomically
            atomic_write_text(output_manifest, serialize_jsonl(records))

            # Append audit event to correction_log.jsonl (idempotent guard against duplicates)
            if cid not in logged_set:
                log_event = {
                    "timestamp": _utc_now_iso(),
                    "iteration": iterations_completed,
                    "clip_id": cid,
                    "action": action,
                    "is_accurate_before": res.is_accurate,
                    "initial_is_accurate": res.is_accurate,
                    "previous_text": prev_text,
                    "updated_text": updated_text,
                    "before_oi_wer": res.before_oi_wer,
                    "after_oi_wer": res.after_oi_wer,
                    "issues": res.issues,
                    "notes": res.notes,
                    "model_results": res.model_results,
                }
                append_jsonl_line(log_file, log_event)
                logged_set.add(cid)

            # Persist loop_state.json checkpoint for crash safety
            checkpoint_state = _build_state(
                status="running",
                stop_reason=None,
                final_acc=current_acc,
                init_acc=initial_accuracy_pct,
            )
            checkpoint_state["active_clips"] = active_count
            atomic_write_text(
                state_file, json.dumps(checkpoint_state, indent=2, ensure_ascii=False) + "\n"
            )

        current_acc = _compute_dataset_accuracy_pct(records)
        round_acc_val = current_acc if current_acc is not None else 0.0
        improvement = round_acc_val - prev_round_acc
        if improvement < cfg.min_improvement_pct:
            no_improve_streak += 1
        else:
            no_improve_streak = 0
        prev_round_acc = round_acc_val

        remaining_pending = _pending_indices()

        if current_acc is not None and current_acc >= cfg.target_accuracy_pct:
            stop_reason = "target_accuracy_reached"
            break
        if no_improve_streak >= cfg.plateau_rounds:
            stop_reason = "plateau_reached"
            break
        if not remaining_pending:
            stop_reason = "all_clips_verified"
            break
        if clips_processed >= cfg.max_clips:
            stop_reason = "max_clips_reached"
            break
        if iterations_this_run >= cfg.max_iterations:
            stop_reason = "max_iterations_reached"
            break

    final_acc = _compute_dataset_accuracy_pct(records)
    if initial_accuracy_pct is None:
        initial_accuracy_pct = final_acc

    final_state = _build_state(
        status="completed",
        stop_reason=stop_reason,
        final_acc=final_acc,
        init_acc=initial_accuracy_pct,
    )
    atomic_write_text(state_file, json.dumps(final_state, indent=2, ensure_ascii=False) + "\n")
    return final_state
