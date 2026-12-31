"""CLI entry point for Baatcheet-STT Track 1 permissive collection & audio prep."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Sequence

from .collectors import (
    collect_consented_directory,
    collect_hf_source,
    collect_youtube_cc_by,
    verify_registry_sources,
)
from .license_policy import assert_private_only
from .manifest import (
    atomic_write_jsonl,
    deduplicate_records,
    read_jsonl,
    write_curated_and_rejected_manifests,
)
from .source_registry import DEFAULT_REGISTRY_PATH
from .zero_token_collectors import (
    DEFAULT_AUGMENTATION_MANIFEST,
    collect_dns_noise,
    collect_fleurs_hi_in_train,
    collect_rirs_noises,
    collect_spoken_digits_indian_english,
    collect_youtube_cc_by_batch,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m baatcheet_stt.data.cli",
        description="Baatcheet-STT permissive audio registry verification and data collection CLI.",
    )
    parser.add_argument(
        "--registry",
        default=str(DEFAULT_REGISTRY_PATH),
        help="Path to source registry JSON (default: data/registry/sources.json).",
    )
    parser.add_argument(
        "--verify-registry",
        action="store_true",
        help="Verify all registry sources against license policy and read-only HF metadata.",
    )
    parser.add_argument(
        "--source-hf",
        action="append",
        default=[],
        help="Hugging Face source_id from registry to inspect/collect (repeatable).",
    )
    parser.add_argument(
        "--youtube-url",
        action="append",
        default=[],
        help="YouTube URL to inspect for CC-BY license and collect if permitted (repeatable).",
    )
    parser.add_argument(
        "--consented-dir",
        default=None,
        help="Directory containing user-consented audio and consent.json sidecar.",
    )
    parser.add_argument(
        "--output-manifest",
        default="data/manifests/curated_manifest.jsonl",
        help="Output JSONL path for license-verified & QC-passed clips.",
    )
    parser.add_argument(
        "--rejected-manifest",
        default="data/manifests/rejected_manifest.jsonl",
        help="Output JSONL path for rejected sources/clips.",
    )
    parser.add_argument(
        "--max-clips",
        type=int,
        default=50,
        help="Maximum clips to admit per collector invocation (default: 50).",
    )
    parser.add_argument(
        "--max-bytes",
        type=int,
        default=100 * 1024 * 1024,
        help="Maximum network download bytes per collector invocation (default: 100 MB).",
    )
    parser.add_argument(
        "--collect-fleurs-hi-train",
        action="store_true",
        help="Collect google/fleurs hi_in train split (CC-BY-4.0, zero HF token).",
    )
    parser.add_argument(
        "--collect-spoken-digits",
        action="store_true",
        help="Collect gradient-queen/spoken-digits-indian-english (CC0-1.0, zero HF token).",
    )
    parser.add_argument(
        "--collect-rirs-noises",
        action="store_true",
        help="Collect bounded OpenSLR 28 RIRS_NOISES subset (Apache-2.0) into augmentation bank.",
    )
    parser.add_argument(
        "--collect-dns-noise",
        action="store_true",
        help="Collect bounded humanify/DNS-Noise subset (CC-BY-4.0) into augmentation bank.",
    )
    parser.add_argument(
        "--youtube-urls-file",
        default=None,
        help="Path to newline-delimited file of candidate YouTube URLs for CC-BY verification/collection.",
    )
    parser.add_argument(
        "--augmentation-manifest",
        default=str(DEFAULT_AUGMENTATION_MANIFEST),
        help="Output JSONL path for noise/RIR augmentation bank manifest.",
    )
    parser.add_argument(
        "--corrected-manifest",
        default=None,
        help="Optional ground-truth corrected_manifest.jsonl to merge newly verified ground-truth clips into.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)

    Path("data/audio/raw").mkdir(parents=True, exist_ok=True)
    Path("data/audio/processed").mkdir(parents=True, exist_ok=True)

    out_path = Path(args.output_manifest)
    rej_path = Path(args.rejected_manifest)

    existing_curated = read_jsonl(out_path) if out_path.exists() else []
    existing_rejected = read_jsonl(rej_path) if rej_path.exists() else []

    new_curated: list[dict[str, Any]] = []
    new_rejected: list[dict[str, Any]] = []
    report: dict[str, Any] = {
        "private_ownership": "Baatcheet-STT",
        "m9_public_release": False,
        "registry_check": None,
        "hf_sources": [],
        "youtube_results": {"curated": 0, "rejected": 0},
        "consented_results": {"curated": 0, "rejected": 0},
        "fleurs_hi_train_results": {"curated": 0, "rejected": 0},
        "spoken_digits_results": {"curated": 0, "rejected": 0},
        "rirs_noises_results": {"collected": 0, "rejected": 0},
        "dns_noise_results": {"collected": 0, "rejected": 0},
    }

    if args.verify_registry:
        report["registry_check"] = verify_registry_sources(args.registry)

    for src_id in args.source_hf:
        hf_status = collect_hf_source(src_id, registry_path=args.registry)
        report["hf_sources"].append(hf_status)
        if hf_status.get("status") == "rejected_license":
            new_rejected.append(
                {
                    "source_id": src_id,
                    "repo_id": hf_status.get("repo_id"),
                    "license": hf_status.get("license"),
                    "verification_status": "rejected",
                    "rejection_reason": hf_status.get("detail"),
                }
            )

    for url in args.youtube_url:
        yt_cur, yt_rej = collect_youtube_cc_by(url, max_clips=args.max_clips)
        new_curated.extend(yt_cur)
        new_rejected.extend(yt_rej)
        report["youtube_results"]["curated"] += len(yt_cur)
        report["youtube_results"]["rejected"] += len(yt_rej)

    if args.youtube_urls_file:
        urls_file = Path(args.youtube_urls_file)
        if not urls_file.is_file():
            raise FileNotFoundError(f"YouTube URLs file not found: {urls_file}")
        url_lines = urls_file.read_text(encoding="utf-8", errors="replace").splitlines()
        yt_cur, yt_rej = collect_youtube_cc_by_batch(url_lines, max_clips=args.max_clips)
        new_curated.extend(yt_cur)
        new_rejected.extend(yt_rej)
        report["youtube_results"]["curated"] += len(yt_cur)
        report["youtube_results"]["rejected"] += len(yt_rej)

    if args.collect_fleurs_hi_train:
        fl_cur, fl_rej = collect_fleurs_hi_in_train(
            max_clips=args.max_clips,
            max_bytes=args.max_bytes,
        )
        new_curated.extend(fl_cur)
        new_rejected.extend(fl_rej)
        report["fleurs_hi_train_results"]["curated"] += len(fl_cur)
        report["fleurs_hi_train_results"]["rejected"] += len(fl_rej)

    if args.collect_spoken_digits:
        sd_cur, sd_rej = collect_spoken_digits_indian_english(
            max_clips=args.max_clips,
            max_bytes=args.max_bytes,
        )
        new_curated.extend(sd_cur)
        new_rejected.extend(sd_rej)
        report["spoken_digits_results"]["curated"] += len(sd_cur)
        report["spoken_digits_results"]["rejected"] += len(sd_rej)

    if args.collect_rirs_noises:
        rir_ok, rir_rej = collect_rirs_noises(
            augmentation_manifest=args.augmentation_manifest,
            max_clips=args.max_clips,
            max_bytes=args.max_bytes,
        )
        new_rejected.extend(rir_rej)
        report["rirs_noises_results"]["collected"] += len(rir_ok)
        report["rirs_noises_results"]["rejected"] += len(rir_rej)

    if args.collect_dns_noise:
        dns_ok, dns_rej = collect_dns_noise(
            augmentation_manifest=args.augmentation_manifest,
            max_clips=args.max_clips,
            max_bytes=args.max_bytes,
        )
        new_rejected.extend(dns_rej)
        report["dns_noise_results"]["collected"] += len(dns_ok)
        report["dns_noise_results"]["rejected"] += len(dns_rej)

    if args.consented_dir:
        c_cur, c_rej = collect_consented_directory(args.consented_dir, max_clips=args.max_clips)
        new_curated.extend(c_cur)
        new_rejected.extend(c_rej)
        report["consented_results"]["curated"] += len(c_cur)
        report["consented_results"]["rejected"] += len(c_rej)

    from .license_policy import validate_manifest_record_license

    validated_existing: list[dict[str, Any]] = []
    for rec in existing_curated:
        if str(rec.get("verification_status") or "").strip().lower() == "rejected":
            new_rejected.append(
                {
                    **rec,
                    "verification_status": "rejected",
                    "rejection_reason": rec.get("rejection_reason") or "verification_status_rejected",
                }
            )
            continue
        has_sidecar_path = bool(str(rec.get("consent_sidecar_path") or "").strip())
        dec = validate_manifest_record_license(
            rec,
            require_consent_sidecar=has_sidecar_path,
            allow_test_fixture=False,
        )
        if dec.allowed:
            validated_existing.append(rec)
        else:
            new_rejected.append({**rec, "verification_status": "rejected", "rejection_reason": dec.reason})

    validated_new: list[dict[str, Any]] = []
    for rec in new_curated:
        dec = validate_manifest_record_license(rec, require_consent_sidecar=True, allow_test_fixture=False)
        if dec.allowed:
            validated_new.append(rec)
        else:
            new_rejected.append({**rec, "verification_status": "rejected", "rejection_reason": dec.reason})

    merged_curated = validated_existing + validated_new
    merged_rejected = existing_rejected + new_rejected

    # Enforce strict license + dedup across the entire curated manifest
    final_curated, final_rejected = write_curated_and_rejected_manifests(
        merged_curated,
        merged_rejected,
        curated_path=out_path,
        rejected_path=rej_path,
        require_consent_sidecar=False,
    )

    if args.corrected_manifest:
        cor_path = Path(args.corrected_manifest)
        existing_cor = read_jsonl(cor_path) if cor_path.exists() else []
        gt_new = [
            rec
            for rec in validated_new
            if str(rec.get("verification_status") or "").strip().lower() in {"verified", "corrected"}
            and str(rec.get("corrected_transcript") or rec.get("text") or "").strip()
        ]
        deduped_cor, _ = deduplicate_records([*existing_cor, *gt_new])
        atomic_write_jsonl(cor_path, deduped_cor)
        report["corrected_manifest"] = str(cor_path).replace("\\", "/")
        report["corrected_count"] = len(deduped_cor)

    privacy_targets = [out_path, rej_path]
    aug_path = Path(args.augmentation_manifest)
    if aug_path.exists():
        privacy_targets.append(aug_path)
    if args.corrected_manifest and Path(args.corrected_manifest).exists():
        privacy_targets.append(Path(args.corrected_manifest))
    reg_path = Path(args.registry)
    if reg_path.exists():
        privacy_targets.append(reg_path)
    assert_private_only(privacy_targets)

    report["curated_count"] = len(final_curated)
    report["rejected_count"] = len(final_rejected)
    report["output_manifest"] = str(out_path).replace("\\", "/")
    report["rejected_manifest"] = str(rej_path).replace("\\", "/")

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
