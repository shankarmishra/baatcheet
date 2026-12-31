"""Cloud GPU & local CPU evaluation entrypoint for Baatcheet-STT (private)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))
os.environ.setdefault("PYTHONPATH", str(_SRC_DIR))

from baatcheet_stt.scoring import evaluate_corpus, oi_wer, paired_bootstrap_summary, wer  # noqa: E402
from baatcheet_stt.training.reporting import (  # noqa: E402
    MEASURED_STATUSES,
    assert_private_only,
    build_accuracy_report,
    build_stage_metrics_block,
    write_accuracy_reports,
)
from baatcheet_stt.training.splitter import load_jsonl, write_jsonl  # noqa: E402


def _per_utterance_path(report_dir: Path, split_name: str, model_key: str, stage: str) -> Path:
    safe_split = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in split_name)
    return report_dir / f"per_utterance_{safe_split}_{model_key}_{stage}.jsonl"


def _resolve_hf_token() -> str | None:
    for var in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        val = os.environ.get(var, "").strip()
        if val:
            return val
    hf_home = os.environ.get("HF_HOME", "").strip()
    candidates: list[Path] = []
    if hf_home:
        candidates.append(Path(hf_home) / "token")
    candidates.append(Path.home() / ".cache" / "huggingface" / "token")
    for token_path in candidates:
        try:
            if token_path.is_file():
                val = token_path.read_text(encoding="utf-8", errors="replace").strip()
                if val:
                    return val
        except OSError:
            continue
    return None


def _run_indicconformer_inference(
    records: list[dict[str, Any]],
    model_ref: str,
) -> tuple[str, dict[str, str], str]:
    """Run IndicConformer inference or return explicit measurement_status + detail."""
    is_local_checkpoint = Path(model_ref).exists()
    if not is_local_checkpoint and not _resolve_hf_token():
        return (
            "auth_required_gated",
            {},
            f"HF_TOKEN for Shankar1162 is required to access gated {model_ref}.",
        )

    try:
        import nemo.collections.asr as nemo_asr  # type: ignore[import-not-found]
        import torch
    except Exception as exc:  # noqa: BLE001
        return (
            "runtime_unavailable_local_cpu",
            {},
            f"NeMo ASR runtime unavailable: {exc}",
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        if is_local_checkpoint:
            model = nemo_asr.models.ASRModel.restore_from(model_ref, map_location=device)
        else:
            model = nemo_asr.models.ASRModel.from_pretrained(model_ref, map_location=device)
        if hasattr(model, "cur_decoder"):
            model.cur_decoder = "ctc"

        audio_paths = [str(r["audio_filepath"]) for r in records]
        preds = model.transcribe(audio_paths, batch_size=1, language_id="hi")
        if isinstance(preds, tuple):
            preds = preds[0]
        hyp_by_id = {
            str(rec.get("id", "")): str(pred)
            for rec, pred in zip(records, preds)
        }
        status = "measured_cloud_gpu" if device == "cuda" else "measured_local_cpu"
        return status, hyp_by_id, f"Evaluated {len(records)} clips on {device} via NeMo."
    except Exception as exc:  # noqa: BLE001
        err_msg = f"{type(exc).__name__}: {exc}"
        low = err_msg.lower()
        if "401" in low or "403" in low or "gated" in low or "unauthorized" in low:
            return (
                "auth_required_gated",
                {},
                f"Gated HF auth failure for '{model_ref}': {err_msg}",
            )
        return (
            "runtime_unavailable_local_cpu",
            {},
            f"IndicConformer inference failed on {device}: {err_msg}",
        )


def _run_qwen3_inference(
    records: list[dict[str, Any]],
    model_ref: str,
) -> tuple[str, dict[str, str], str]:
    """Run Qwen3-ASR inference or return explicit measurement_status + detail."""
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        return (
            "runtime_unavailable_local_cpu",
            {},
            f"PyTorch unavailable: {exc}",
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        from qwen_asr import Qwen3ASRModel  # type: ignore[import-not-found]
    except Exception as exc:  # noqa: BLE001
        return (
            "runtime_unavailable_local_cpu",
            {},
            f"qwen_asr package unavailable on {device}: {exc}",
        )

    try:
        if device == "cuda":
            major, _ = torch.cuda.get_device_capability(0)
            dtype = torch.bfloat16 if major >= 8 else torch.float16
        else:
            dtype = torch.float32
        model = Qwen3ASRModel.from_pretrained(model_ref, dtype=dtype, device_map=device)
        hyp_by_id: dict[str, str] = {}
        for rec in records:
            lang_mix = str(rec.get("lang_mix") or "").lower()
            # Avoid forcing Hindi decoding on English / code-mixed clips (was 48.21% on fleurs_en_us!).
            lang_arg = "Hindi" if lang_mix in ("hi", "hi_deva") else None
            results = model.transcribe(audio=str(rec["audio_filepath"]), language=lang_arg)
            text = results[0].text if results else ""
            hyp_by_id[str(rec.get("id", ""))] = str(text)
        status = "measured_cloud_gpu" if device == "cuda" else "measured_local_cpu"
        return status, hyp_by_id, f"Evaluated {len(records)} clips on {device} via qwen_asr."
    except Exception as exc:  # noqa: BLE001
        return (
            "runtime_unavailable_local_cpu",
            {},
            f"Qwen3-ASR inference failed on {device}: {exc}",
        )


def _run_dry_run_check(cloud_dir: Path, manifest_path: Path) -> dict[str, Any]:
    """Verify scorer invariants and private-only compliance without fabricating scores."""
    assert_private_only([cloud_dir])
    sample_slots = [["मुझे"], ["meeting", "मीटिंग"], ["cancel", "कैंसिल"], ["करनी"], ["है"]]
    sample_oi = oi_wer(sample_slots, "मुझे मीटिंग कैसल करनी")
    sample_w = wer("मुझे meeting cancel करनी है", "मुझे मीटिंग कैसल करनी")
    if abs(sample_oi - 0.4) > 1e-6 or abs(sample_w - 0.6) > 1e-6:
        raise AssertionError(f"Scorer sanity mismatch: oi_wer={sample_oi}, wer={sample_w}")

    manifest_count = len(load_jsonl(manifest_path)) if manifest_path.exists() else 0
    return {
        "status": "passed",
        "measurement_status": "dry_run_stub",
        "manifest_path": str(manifest_path),
        "manifest_count": manifest_count,
        "scorer_smoke": {"oi_wer": sample_oi, "wer": sample_w},
        "private_ownership_verified": True,
        "models": {
            "indicconformer": build_stage_metrics_block(
                measurement_status="dry_run_stub",
                detail="Dry-run verification only; numeric accuracy fields intentionally null.",
            ),
            "qwen3_asr": build_stage_metrics_block(
                measurement_status="dry_run_stub",
                detail="Dry-run verification only; numeric accuracy fields intentionally null.",
            ),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate Baatcheet-STT baseline & post-FT models")
    parser.add_argument("--manifest", type=Path, default=Path("data/manifests/benchmark.jsonl"))
    parser.add_argument("--split-name", default="benchmark")
    parser.add_argument("--stage", choices=("baseline", "post_finetune", "both"), default="both")
    parser.add_argument(
        "--indicconformer-model",
        default="ai4bharat/indicconformer_stt_hi_hybrid_ctc_rnnt_large",
    )
    parser.add_argument("--qwen3-model", default="Qwen/Qwen3-ASR-1.7B")
    parser.add_argument("--report-dir", type=Path, default=Path("reports"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--write-report", action="store_true")
    args = parser.parse_args(argv)

    cloud_dir = Path(__file__).resolve().parent
    assert_private_only([cloud_dir])

    if args.dry_run:
        summary = _run_dry_run_check(cloud_dir, args.manifest)
        if args.write_report:
            split_sha = (
                hashlib.sha256(args.manifest.read_bytes()).hexdigest()
                if args.manifest.exists()
                else None
            )
            for model_key in ("indicconformer", "qwen3_asr"):
                for stage_key in ("baseline", "post_finetune"):
                    _per_utterance_path(args.report_dir, args.split_name, model_key, stage_key).unlink(
                        missing_ok=True
                    )
            stub_block = build_stage_metrics_block(
                measurement_status="dry_run_stub",
                detail="Dry-run stub execution; unmeasured.",
            )
            report = build_accuracy_report(
                split_name=args.split_name,
                split_sha256=split_sha,
                indicconformer_baseline=stub_block,
                qwen3_baseline=stub_block,
                indicconformer_post_ft=stub_block,
                qwen3_post_ft=stub_block,
            )
            write_accuracy_reports(report, args.report_dir)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    records = load_jsonl(args.manifest)
    split_sha = (
        hashlib.sha256(args.manifest.read_bytes()).hexdigest()
        if args.manifest.exists()
        else None
    )

    existing_report_path = args.report_dir / "accuracy_report.json"
    existing_report: dict[str, Any] = {}
    same_split_and_sha = False
    if existing_report_path.exists():
        loaded_existing = json.loads(existing_report_path.read_text(encoding="utf-8"))
        if (
            isinstance(loaded_existing, dict)
            and loaded_existing.get("split_name") == args.split_name
            and split_sha is not None
            and loaded_existing.get("split_sha256") == split_sha
        ):
            existing_report = loaded_existing
            same_split_and_sha = True

    indic_base_block = existing_report.get("models", {}).get("indicconformer", {}).get("baseline")
    qwen_base_block = existing_report.get("models", {}).get("qwen3_asr", {}).get("baseline")
    indic_post_block = existing_report.get("models", {}).get("indicconformer", {}).get("post_finetune")
    qwen_post_block = existing_report.get("models", {}).get("qwen3_asr", {}).get("post_finetune")

    indic_base_per_utt: list[dict[str, Any]] = []
    qwen_base_per_utt: list[dict[str, Any]] = []
    indic_post_per_utt: list[dict[str, Any]] = []
    qwen_post_per_utt: list[dict[str, Any]] = []

    indic_base_utt_path = _per_utterance_path(args.report_dir, args.split_name, "indicconformer", "baseline")
    qwen_base_utt_path = _per_utterance_path(args.report_dir, args.split_name, "qwen3_asr", "baseline")
    indic_post_utt_path = _per_utterance_path(args.report_dir, args.split_name, "indicconformer", "post_finetune")
    qwen_post_utt_path = _per_utterance_path(args.report_dir, args.split_name, "qwen3_asr", "post_finetune")

    if args.stage in ("baseline", "both"):
        st, hyps, detail = _run_indicconformer_inference(records, args.indicconformer_model)
        eval_res = evaluate_corpus(records, hyps) if st in MEASURED_STATUSES else None
        if eval_res:
            indic_base_per_utt = eval_res["per_utterance"]
            write_jsonl(indic_base_utt_path, indic_base_per_utt)
        else:
            indic_base_utt_path.unlink(missing_ok=True)
        indic_base_block = build_stage_metrics_block(
            st, eval_res, detail=detail, model_path=args.indicconformer_model
        )

        st_q, hyps_q, detail_q = _run_qwen3_inference(records, args.qwen3_model)
        eval_q = evaluate_corpus(records, hyps_q) if st_q in MEASURED_STATUSES else None
        if eval_q:
            qwen_base_per_utt = eval_q["per_utterance"]
            write_jsonl(qwen_base_utt_path, qwen_base_per_utt)
        else:
            qwen_base_utt_path.unlink(missing_ok=True)
        qwen_base_block = build_stage_metrics_block(
            st_q, eval_q, detail=detail_q, model_path=args.qwen3_model
        )
    else:
        if (
            same_split_and_sha
            and isinstance(indic_base_block, dict)
            and indic_base_block.get("measurement_status") in MEASURED_STATUSES
            and indic_base_utt_path.exists()
        ):
            indic_base_per_utt = load_jsonl(indic_base_utt_path)
        if (
            same_split_and_sha
            and isinstance(qwen_base_block, dict)
            and qwen_base_block.get("measurement_status") in MEASURED_STATUSES
            and qwen_base_utt_path.exists()
        ):
            qwen_base_per_utt = load_jsonl(qwen_base_utt_path)

    if args.stage in ("post_finetune", "both"):
        indic_ft_ref = (
            args.indicconformer_model
            if args.stage == "post_finetune"
            else "checkpoints/baatcheet_indicconformer_private.nemo"
        )
        if Path(indic_ft_ref).exists():
            st, hyps, detail = _run_indicconformer_inference(records, indic_ft_ref)
            eval_res = evaluate_corpus(records, hyps) if st in MEASURED_STATUSES else None
            if eval_res:
                indic_post_per_utt = eval_res["per_utterance"]
                write_jsonl(indic_post_utt_path, indic_post_per_utt)
            else:
                indic_post_utt_path.unlink(missing_ok=True)
            indic_post_block = build_stage_metrics_block(
                st,
                eval_res,
                detail=detail,
                command="bash scripts/cloud/finetune_indicconformer.sh",
                model_path=indic_ft_ref,
            )
        elif (
            args.stage == "post_finetune"
            and args.indicconformer_model == "ai4bharat/indicconformer_stt_hi_hybrid_ctc_rnnt_large"
            and same_split_and_sha
            and isinstance(indic_post_block, dict)
            and indic_post_block.get("measurement_status") in MEASURED_STATUSES
        ):
            if indic_post_utt_path.exists():
                indic_post_per_utt = load_jsonl(indic_post_utt_path)
        else:
            indic_post_utt_path.unlink(missing_ok=True)
            indic_post_block = build_stage_metrics_block(
                "runtime_unavailable_local_cpu",
                detail=f"Post-FT checkpoint not found at {indic_ft_ref}; run scripts/cloud/finetune_indicconformer.sh on Cloud GPU.",
                command="bash scripts/cloud/finetune_indicconformer.sh",
                model_path=indic_ft_ref,
            )

        qwen_ft_ref = (
            args.qwen3_model
            if args.stage == "post_finetune"
            else "checkpoints/baatcheet_qwen3_asr_private"
        )
        if Path(qwen_ft_ref).exists():
            st_q, hyps_q, detail_q = _run_qwen3_inference(records, qwen_ft_ref)
            eval_q = evaluate_corpus(records, hyps_q) if st_q in MEASURED_STATUSES else None
            if eval_q:
                qwen_post_per_utt = eval_q["per_utterance"]
                write_jsonl(qwen_post_utt_path, qwen_post_per_utt)
            else:
                qwen_post_utt_path.unlink(missing_ok=True)
            qwen_post_block = build_stage_metrics_block(
                st_q,
                eval_q,
                detail=detail_q,
                command="bash scripts/cloud/finetune_qwen3_asr.sh",
                model_path=qwen_ft_ref,
            )
        elif (
            args.stage == "post_finetune"
            and args.qwen3_model == "Qwen/Qwen3-ASR-1.7B"
            and same_split_and_sha
            and isinstance(qwen_post_block, dict)
            and qwen_post_block.get("measurement_status") in MEASURED_STATUSES
        ):
            if qwen_post_utt_path.exists():
                qwen_post_per_utt = load_jsonl(qwen_post_utt_path)
        else:
            qwen_post_utt_path.unlink(missing_ok=True)
            qwen_post_block = build_stage_metrics_block(
                "runtime_unavailable_local_cpu",
                detail=f"Post-FT checkpoint not found at {qwen_ft_ref}; run scripts/cloud/finetune_qwen3_asr.sh on Cloud GPU.",
                command="bash scripts/cloud/finetune_qwen3_asr.sh",
                model_path=qwen_ft_ref,
            )
    else:
        if (
            same_split_and_sha
            and isinstance(indic_post_block, dict)
            and indic_post_block.get("measurement_status") in MEASURED_STATUSES
            and indic_post_utt_path.exists()
        ):
            indic_post_per_utt = load_jsonl(indic_post_utt_path)
        if (
            same_split_and_sha
            and isinstance(qwen_post_block, dict)
            and qwen_post_block.get("measurement_status") in MEASURED_STATUSES
            and qwen_post_utt_path.exists()
        ):
            qwen_post_per_utt = load_jsonl(qwen_post_utt_path)

    indic_ci = (
        paired_bootstrap_summary(indic_base_per_utt, indic_post_per_utt)
        if indic_base_per_utt and indic_post_per_utt
        else None
    )
    qwen_ci = (
        paired_bootstrap_summary(qwen_base_per_utt, qwen_post_per_utt)
        if qwen_base_per_utt and qwen_post_per_utt
        else None
    )

    fallback_block = build_stage_metrics_block("runtime_unavailable_local_cpu", detail="Not run")
    report = build_accuracy_report(
        split_name=args.split_name,
        split_sha256=split_sha,
        indicconformer_baseline=indic_base_block or fallback_block,
        qwen3_baseline=qwen_base_block or fallback_block,
        indicconformer_post_ft=indic_post_block,
        qwen3_post_ft=qwen_post_block,
        indicconformer_ci=indic_ci,
        qwen3_ci=qwen_ci,
    )
    json_path, md_path = write_accuracy_reports(report, args.report_dir)
    print(json.dumps({"accuracy_report_json": str(json_path), "accuracy_report_md": str(md_path)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
