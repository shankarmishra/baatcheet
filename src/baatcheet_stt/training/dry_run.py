"""CPU dry-run validator for manifests, exports, audio WAVs, and cloud GPU scripts (SPEC §4.7)."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any
import wave

from baatcheet_stt.training.reporting import scan_private_only
from baatcheet_stt.training.splitter import (
    atomic_write_text,
    load_jsonl,
    resolve_ground_truth,
    verify_split_leakage,
)


_REQUIRED_SPLITS: tuple[str, ...] = ("train", "dev", "benchmark", "sealed")
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$", re.IGNORECASE)


def _resolve_audio_path(audio_filepath: str, repo_root: Path) -> Path:
    p = Path(audio_filepath)
    if p.is_absolute():
        return p
    if p.exists():
        return p
    return repo_root / p


def _check_wav_readable(wav_path: Path) -> tuple[bool, str]:
    if not wav_path.exists():
        return False, f"Missing WAV file: {wav_path}"
    try:
        with wave.open(str(wav_path), "rb") as wf:
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            nframes = wf.getnframes()
        if channels != 1 or sampwidth != 2 or framerate != 16000 or nframes <= 0:
            return (
                False,
                f"Invalid WAV format for {wav_path}: ch={channels}, sampwidth={sampwidth}, sr={framerate}, frames={nframes}",
            )
        return True, "ok"
    except Exception as exc:  # noqa: BLE001
        return False, f"Unreadable WAV {wav_path}: {exc}"


def run_dry_run(
    manifests_dir: Path = Path("data/manifests"),
    exports_dir: Path = Path("data/manifests/exports"),
    cloud_dir: Path = Path("scripts/cloud"),
    report_path: Path = Path("reports/dry_run_report.json"),
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Run all §4.7 CPU dry-run checks and write `dry_run_report.json`."""
    root = repo_root or Path.cwd()
    checks: list[dict[str, Any]] = []

    # 1. Manifest schema & split_lock.json integrity + leakage verification
    lock_path = manifests_dir / "split_lock.json"
    loaded_splits: dict[str, list[dict[str, Any]]] = {}
    check1_errors: list[str] = []

    if not lock_path.exists():
        check1_errors.append(f"Missing split_lock.json at {lock_path}")
    else:
        try:
            lock_data = json.loads(lock_path.read_text(encoding="utf-8"))
            splits_meta = lock_data.get("splits")
            if not isinstance(splits_meta, dict):
                check1_errors.append("split_lock.json missing 'splits' dictionary")
                splits_meta = {}
            for req_split in _REQUIRED_SPLITS:
                if req_split not in splits_meta:
                    check1_errors.append(f"split_lock.json missing required split: {req_split}")
            for split_name, info in splits_meta.items():
                if not isinstance(info, dict):
                    check1_errors.append(f"Invalid split metadata for {split_name} in split_lock.json")
                    continue
                split_file = manifests_dir / f"{split_name}.jsonl"
                if not split_file.exists():
                    alt = Path(info.get("path", ""))
                    split_file = alt if alt.exists() else split_file
                if not split_file.exists():
                    check1_errors.append(f"Missing split file for {split_name}: {split_file}")
                    continue
                actual_sha = hashlib.sha256(split_file.read_bytes()).hexdigest()
                expected_sha = str(info.get("sha256") or "").strip().lower()
                if not _SHA256_HEX_RE.fullmatch(expected_sha):
                    check1_errors.append(
                        f"Missing or invalid SHA-256 for {split_name} in split_lock.json: {info.get('sha256')!r}"
                    )
                elif actual_sha != expected_sha:
                    check1_errors.append(
                        f"SHA-256 mismatch for {split_name}: expected {expected_sha}, got {actual_sha}"
                    )
                recs = load_jsonl(split_file)
                loaded_splits[split_name] = recs
                expected_count = info.get("count")
                if (
                    not isinstance(expected_count, int)
                    or isinstance(expected_count, bool)
                    or expected_count != len(recs)
                ):
                    check1_errors.append(
                        f"Count mismatch for {split_name} in split_lock.json: expected {expected_count!r}, got {len(recs)}"
                    )
                for rec in recs:
                    if not rec.get("id") or not rec.get("audio_filepath"):
                        check1_errors.append(f"Malformed record in {split_name}: {rec.get('id')}")
                    if str(rec.get("verification_status", "")).lower() == "rejected":
                        check1_errors.append(f"Rejected clip leaked into {split_name}: {rec.get('id')}")
                    if str(rec.get("license", "")).upper() == "TEST-FIXTURE-ONLY":
                        check1_errors.append(f"TEST-FIXTURE-ONLY clip leaked into {split_name}: {rec.get('id')}")
            if loaded_splits:
                leak = verify_split_leakage(loaded_splits)
                if not leak["all_pairs_verified"]:
                    check1_errors.append(f"Split leakage detected: {leak}")
        except Exception as exc:  # noqa: BLE001
            check1_errors.append(f"split_lock.json parse failure: {exc}")

    checks.append(
        {
            "name": "manifests_and_split_lock",
            "passed": len(check1_errors) == 0,
            "splits_verified": sorted(loaded_splits.keys()),
            "errors": check1_errors,
        }
    )

    # 2. 16kHz mono s16 WAV readability check
    wav_errors: list[str] = []
    wavs_checked = 0
    for split_name, recs in loaded_splits.items():
        for rec in recs:
            wav_path = _resolve_audio_path(str(rec.get("audio_filepath", "")), root)
            ok, msg = _check_wav_readable(wav_path)
            wavs_checked += 1
            if not ok:
                wav_errors.append(f"[{split_name}:{rec.get('id')}] {msg}")

    checks.append(
        {
            "name": "audio_wav_readability",
            "passed": len(wav_errors) == 0 and wavs_checked > 0,
            "wavs_checked": wavs_checked,
            "errors": wav_errors if wav_errors else ([] if wavs_checked > 0 else ["No WAV files found in splits"]),
        }
    )

    # 3. Export validation (Qwen3-ASR JSONL + NeMo JSONL with zero silence/empty rows)
    export_errors: list[str] = []
    heldout_audio_paths = {
        str(rec.get("audio_filepath") or "").strip()
        for split_name in ("benchmark", "sealed")
        for rec in loaded_splits.get(split_name, [])
        if str(rec.get("audio_filepath") or "").strip()
    }

    def _is_eligible_rec(rec: dict[str, Any]) -> bool:
        status = str(rec.get("verification_status") or "").strip().lower()
        lic = str(rec.get("license") or "").strip().upper()
        audio_fp = str(rec.get("audio_filepath") or "").strip()
        return status != "rejected" and lic != "TEST-FIXTURE-ONLY" and bool(audio_fp)

    for split_name, qf in (
        ("train", exports_dir / "qwen3_asr_train.jsonl"),
        ("dev", exports_dir / "qwen3_asr_dev.jsonl"),
    ):
        if not qf.exists():
            export_errors.append(f"Missing Qwen3 export: {qf}")
            continue
        rows = load_jsonl(qf)
        qwen_eligible = [r for r in loaded_splits.get(split_name, []) if _is_eligible_rec(r)]
        if qwen_eligible and len(rows) == 0:
            export_errors.append(
                f"{qf.name} is empty (0 rows) despite {len(qwen_eligible)} eligible {split_name} records"
            )
        for idx, row in enumerate(rows):
            if "audio" not in row or "text" not in row:
                export_errors.append(f"{qf.name}[{idx}] missing audio/text")
            elif not str(row["text"]).startswith("language ") or "<asr_text>" not in str(row["text"]):
                export_errors.append(f"{qf.name}[{idx}] invalid Qwen3 prompt format: {row['text']!r}")
            audio_val = str(row.get("audio") or "").strip()
            if audio_val and audio_val in heldout_audio_paths:
                export_errors.append(f"{qf.name}[{idx}] leaks held-out benchmark/sealed audio: {audio_val}")

    silence_audio_paths = {
        str(rec.get("audio_filepath"))
        for recs in loaded_splits.values()
        for rec in recs
        if str(rec.get("lang_mix") or "").lower() == "silence" or not resolve_ground_truth(rec)
    }

    for split_name, nf in (
        ("train", exports_dir / "indicconformer_train.json"),
        ("dev", exports_dir / "indicconformer_dev.json"),
    ):
        if not nf.exists():
            export_errors.append(f"Missing NeMo export: {nf}")
            continue
        rows = load_jsonl(nf)
        nemo_eligible = [
            r
            for r in loaded_splits.get(split_name, [])
            if _is_eligible_rec(r)
            and str(r.get("lang_mix") or "").strip().lower() != "silence"
            and bool(resolve_ground_truth(r))
            and float(r.get("duration") or 0.0) > 0.0
        ]
        if nemo_eligible and len(rows) == 0:
            export_errors.append(
                f"{nf.name} is empty (0 rows) despite {len(nemo_eligible)} eligible {split_name} records"
            )
        for idx, row in enumerate(rows):
            if not row.get("audio_filepath") or not str(row.get("text") or "").strip():
                export_errors.append(f"{nf.name}[{idx}] has empty audio_filepath or text (invalid for NeMo CTC)")
            audio_val = str(row.get("audio_filepath") or "").strip()
            if audio_val in silence_audio_paths:
                export_errors.append(f"{nf.name}[{idx}] contains silence clip {row.get('audio_filepath')}")
            if audio_val and audio_val in heldout_audio_paths:
                export_errors.append(f"{nf.name}[{idx}] leaks held-out benchmark/sealed audio: {audio_val}")

    checks.append(
        {
            "name": "export_manifests_validation",
            "passed": len(export_errors) == 0,
            "errors": export_errors,
        }
    )

    # 4. Cloud GPU scripts/configs + assert_private_only scan
    cloud_errors: list[str] = []
    qwen_cfg_path = cloud_dir / "qwen3_asr_config.json"
    indic_yaml_path = cloud_dir / "indicconformer_finetune.yaml"
    qwen_sh_path = cloud_dir / "finetune_qwen3_asr.sh"
    indic_sh_path = cloud_dir / "finetune_indicconformer.sh"
    eval_py_path = cloud_dir / "evaluate_cloud_stt.py"

    for required in (qwen_cfg_path, indic_yaml_path, qwen_sh_path, indic_sh_path, eval_py_path):
        if not required.exists():
            cloud_errors.append(f"Missing cloud artifact: {required}")

    if qwen_cfg_path.exists():
        try:
            qcfg = json.loads(qwen_cfg_path.read_text(encoding="utf-8"))
            expected_qcfg = {
                "learning_rate": 2e-5,
                "per_device_train_batch_size": 32,
                "gradient_accumulation_steps": 4,
                "num_train_epochs": 1,
                "warmup_ratio": 0.02,
                "save_steps": 200,
                "max_grad_norm": 1.0,
            }
            for k, v in expected_qcfg.items():
                if qcfg.get(k) != v:
                    cloud_errors.append(f"qwen3_asr_config.json {k}={qcfg.get(k)!r} != {v!r}")
        except Exception as exc:  # noqa: BLE001
            cloud_errors.append(f"Invalid qwen3_asr_config.json: {exc}")

    if indic_yaml_path.exists():
        ytext = indic_yaml_path.read_text(encoding="utf-8")
        for needle in ("lr: 5e-5", "weight_decay: 1e-3", "gradient_clip_val: 1.0", "CosineAnnealing"):
            if needle not in ytext:
                cloud_errors.append(f"indicconformer_finetune.yaml missing {needle!r}")

    if qwen_sh_path.exists():
        qsh = qwen_sh_path.read_text(encoding="utf-8")
        for needle in ("set -euo pipefail", "PYTHONPATH", "2e-5"):
            if needle not in qsh:
                cloud_errors.append(f"finetune_qwen3_asr.sh missing {needle!r}")

    if indic_sh_path.exists():
        ish = indic_sh_path.read_text(encoding="utf-8")
        for needle in ("set -euo pipefail", "PYTHONPATH", "HF_TOKEN", "Shankar1162"):
            if needle not in ish:
                cloud_errors.append(f"finetune_indicconformer.sh missing {needle!r}")
        if not re.search(r"ai4bharat/indicconformer_stt_hi_hybrid_ctc_rnnt_large", ish):
            cloud_errors.append("finetune_indicconformer.sh missing gated IndicConformer model id")

    scan_targets = [manifests_dir, exports_dir, cloud_dir, report_path.parent]
    registry_dir = root / "data" / "registry"
    if registry_dir.exists():
        scan_targets.append(registry_dir)
    priv_scan = scan_private_only(scan_targets)
    if not priv_scan["passed"]:
        cloud_errors.append(f"Private-only scan violations: {priv_scan['violations']}")

    checks.append(
        {
            "name": "cloud_configs_and_private_ownership",
            "passed": len(cloud_errors) == 0,
            "files_scanned": priv_scan["files_scanned"],
            "errors": cloud_errors,
        }
    )

    # 5. Subprocess execution: evaluate_cloud_stt.py --dry-run
    sub_errors: list[str] = []
    sub_stdout = ""
    sub_returncode: int | None = None
    if eval_py_path.exists():
        env = dict(os.environ)
        src_path = str((root / "src").resolve())
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{src_path}{os.pathsep}{existing_pp}" if existing_pp else src_path
        bench_manifest = manifests_dir / "benchmark.jsonl"
        proc = subprocess.run(
            [
                sys.executable,
                str(eval_py_path),
                "--dry-run",
                "--manifest",
                str(bench_manifest),
            ],
            cwd=str(root),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
        sub_returncode = proc.returncode
        sub_stdout = proc.stdout.strip()
        if proc.returncode != 0:
            sub_errors.append(f"evaluate_cloud_stt.py --dry-run exited {proc.returncode}: {proc.stderr.strip()}")
        else:
            try:
                parsed = json.loads(sub_stdout)
                if parsed.get("status") != "passed":
                    sub_errors.append(f"Unexpected dry-run status: {parsed}")
            except Exception as exc:  # noqa: BLE001
                sub_errors.append(f"evaluate_cloud_stt.py --dry-run output not valid JSON: {exc}")
    else:
        sub_errors.append(f"Missing {eval_py_path}")

    checks.append(
        {
            "name": "evaluate_cloud_stt_dry_run_subprocess",
            "passed": len(sub_errors) == 0,
            "returncode": sub_returncode,
            "errors": sub_errors,
        }
    )

    all_passed = all(c["passed"] for c in checks)
    report = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": "passed" if all_passed else "failed",
        "private_ownership_verified": priv_scan["passed"],
        "m9_excluded": priv_scan["passed"],
        "checks": checks,
    }
    atomic_write_text(report_path, json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    return report
