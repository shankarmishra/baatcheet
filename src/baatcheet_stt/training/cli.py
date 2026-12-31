"""CLI entrypoint for M3: splits, exports, dry-run validation, and accuracy reporting."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

from baatcheet_stt.scoring import evaluate_corpus
from baatcheet_stt.training.dry_run import run_dry_run
from baatcheet_stt.training.exporters import export_all_splits
from baatcheet_stt.training.reporting import (
    assert_private_only,
    build_accuracy_report,
    build_stage_metrics_block,
    write_accuracy_reports,
)
from baatcheet_stt.training.splitter import (
    DEFAULT_SPLIT_RATIOS,
    load_jsonl,
    split_manifest,
)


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


def _evaluate_local_baseline(
    records: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run local CPU baseline evaluation if runtime/auth permits, else honest null status."""
    hf_token = _resolve_hf_token()

    # 1. IndicConformer baseline probe/evaluation
    if not hf_token:
        indic_block = build_stage_metrics_block(
            measurement_status="auth_required_gated",
            detail="HF_TOKEN for Shankar1162 not set; gated ai4bharat/indicconformer_stt_hi_hybrid_ctc_rnnt_large cannot be fetched locally.",
            model_path="ai4bharat/indicconformer_stt_hi_hybrid_ctc_rnnt_large",
        )
    else:
        try:
            import nemo.collections.asr as nemo_asr  # type: ignore[import-not-found]
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
            model = nemo_asr.models.ASRModel.from_pretrained(
                "ai4bharat/indicconformer_stt_hi_hybrid_ctc_rnnt_large",
                map_location=device,
            )
            if hasattr(model, "cur_decoder"):
                model.cur_decoder = "ctc"
            preds = model.transcribe([str(r["audio_filepath"]) for r in records], batch_size=1, language_id="hi")
            if isinstance(preds, tuple):
                preds = preds[0]
            hyps = {str(r.get("id", "")): str(p) for r, p in zip(records, preds)}
            eval_res = evaluate_corpus(records, hyps)
            status = "measured_cloud_gpu" if device == "cuda" else "measured_local_cpu"
            indic_block = build_stage_metrics_block(
                measurement_status=status,
                metrics=eval_res,
                detail=f"Measured baseline on {device} ({len(records)} clips).",
                model_path="ai4bharat/indicconformer_stt_hi_hybrid_ctc_rnnt_large",
            )
        except Exception as exc:  # noqa: BLE001
            err_msg = f"{type(exc).__name__}: {exc}"
            low = err_msg.lower()
            if "401" in low or "403" in low or "gated" in low or "unauthorized" in low:
                indic_block = build_stage_metrics_block(
                    measurement_status="auth_required_gated",
                    detail=f"Gated HF auth failure for IndicConformer: {err_msg}",
                    model_path="ai4bharat/indicconformer_stt_hi_hybrid_ctc_rnnt_large",
                )
            else:
                indic_block = build_stage_metrics_block(
                    measurement_status="runtime_unavailable_local_cpu",
                    detail=f"IndicConformer runtime unavailable on local CPU: {err_msg}",
                    model_path="ai4bharat/indicconformer_stt_hi_hybrid_ctc_rnnt_large",
                )

    # 2. Qwen3-ASR baseline probe/evaluation (prefer 0.6B on local CPU, 1.7B on CUDA)
    try:
        import torch
        from qwen_asr import Qwen3ASRModel  # type: ignore[import-not-found]

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model_id = "Qwen/Qwen3-ASR-1.7B" if device == "cuda" else "Qwen/Qwen3-ASR-0.6B"
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        model = Qwen3ASRModel.from_pretrained(model_id, dtype=dtype, device_map=device)
        hyps_q: dict[str, str] = {}
        for rec in records:
            res = model.transcribe(audio=str(rec["audio_filepath"]), language="Hindi")
            hyps_q[str(rec.get("id", ""))] = str(res[0].text) if res else ""
        eval_q = evaluate_corpus(records, hyps_q)
        status_q = "measured_cloud_gpu" if device == "cuda" else "measured_local_cpu"
        qwen_block = build_stage_metrics_block(
            measurement_status=status_q,
            metrics=eval_q,
            detail=f"Measured baseline on {device} using {model_id} ({len(records)} clips).",
            model_path=model_id,
        )
    except Exception as exc:  # noqa: BLE001
        qwen_block = build_stage_metrics_block(
            measurement_status="runtime_unavailable_local_cpu",
            detail=f"Qwen3-ASR runtime unavailable on local CPU: {exc}",
            model_path="Qwen/Qwen3-ASR-0.6B",
        )

    return indic_block, qwen_block


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Baatcheet-STT M3 Training, Splits & Evaluation CLI")
    parser.add_argument(
        "--input-manifest",
        type=Path,
        default=Path("data/manifests/corrected_manifest.jsonl"),
    )
    parser.add_argument("--manifests-dir", type=Path, default=Path("data/manifests"))
    parser.add_argument("--exports-dir", type=Path, default=Path("data/manifests/exports"))
    parser.add_argument("--cloud-dir", type=Path, default=Path("scripts/cloud"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports"))
    parser.add_argument("--split-name", default="benchmark")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--language-prefix", choices=("Hindi", "None"), default="Hindi")
    parser.add_argument("--split", action="store_true")
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--run-all", action="store_true")
    args = parser.parse_args(argv)

    run_split = args.run_all or args.split
    run_export = args.run_all or args.export
    run_dry = args.run_all or args.dry_run
    run_report = args.run_all or args.report

    if not any((run_split, run_export, run_dry, run_report)):
        parser.error("Specify at least one action: --run-all, --split, --export, --dry-run, or --report")

    summary: dict[str, Any] = {}

    if run_split:
        lock_data = split_manifest(
            input_manifest=args.input_manifest,
            output_dir=args.manifests_dir,
            ratios=DEFAULT_SPLIT_RATIOS,
            seed=args.seed,
        )
        summary["split"] = {
            "component_count": lock_data["component_count"],
            "splits": {k: v["count"] for k, v in lock_data["splits"].items()},
            "leakage_verified": lock_data["leakage_checks"]["all_pairs_verified"],
        }

    if run_export:
        export_summary = export_all_splits(
            train_manifest=args.manifests_dir / "train.jsonl",
            dev_manifest=args.manifests_dir / "dev.jsonl",
            exports_dir=args.exports_dir,
            language_prefix=args.language_prefix,
        )
        summary["exports"] = export_summary

    if run_dry:
        dry_report = run_dry_run(
            manifests_dir=args.manifests_dir,
            exports_dir=args.exports_dir,
            cloud_dir=args.cloud_dir,
            report_path=args.report_dir / "dry_run_report.json",
            repo_root=Path.cwd(),
        )
        summary["dry_run"] = {
            "status": dry_report["status"],
            "private_ownership_verified": dry_report["private_ownership_verified"],
            "m9_excluded": dry_report["m9_excluded"],
        }

    if run_report:
        scan_targets = [args.manifests_dir, args.exports_dir, args.cloud_dir, args.report_dir]
        registry_dir = Path("data/registry")
        if registry_dir.exists():
            scan_targets.append(registry_dir)
        assert_private_only(scan_targets)
        eval_manifest = args.manifests_dir / f"{args.split_name}.jsonl"
        records = load_jsonl(eval_manifest)
        split_sha = (
            hashlib.sha256(eval_manifest.read_bytes()).hexdigest()
            if eval_manifest.exists()
            else None
        )
        indic_base, qwen_base = _evaluate_local_baseline(records)
        acc_report = build_accuracy_report(
            split_name=args.split_name,
            split_sha256=split_sha,
            indicconformer_baseline=indic_base,
            qwen3_baseline=qwen_base,
        )
        json_path, md_path = write_accuracy_reports(acc_report, args.report_dir)
        summary["reports"] = {
            "accuracy_report_json": str(json_path),
            "accuracy_report_md": str(md_path),
            "indicconformer_baseline_status": indic_base["measurement_status"],
            "qwen3_asr_baseline_status": qwen_base["measurement_status"],
        }

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if run_dry and summary.get("dry_run", {}).get("status") != "passed":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
