"""CLI entrypoint for the iterative transcript verification & correction loop."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

from baatcheet_stt.correction.loop import LoopConfig, run_correction_loop


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="baatcheet_stt.correction.cli",
        description="Iterative STT transcript testing and one-by-one correction loop.",
    )
    parser.add_argument(
        "--input-manifest",
        type=Path,
        default=Path("data/manifests/curated_manifest.jsonl"),
        help="Input curated manifest JSONL path.",
    )
    parser.add_argument(
        "--output-manifest",
        type=Path,
        default=Path("data/manifests/corrected_manifest.jsonl"),
        help="Output corrected manifest JSONL path.",
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        default=Path("data/correction_logs/correction_log.jsonl"),
        help="Append-only per-clip correction log JSONL path.",
    )
    parser.add_argument(
        "--state-file",
        type=Path,
        default=Path("data/correction_logs/loop_state.json"),
        help="Resumable loop state JSON path.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=10,
        help="Number of clips evaluated per iteration batch.",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=5,
        help="Maximum loop iterations per run.",
    )
    parser.add_argument(
        "--max-clips",
        type=int,
        default=50,
        help="Maximum total clips processed across the loop.",
    )
    parser.add_argument(
        "--target-accuracy",
        type=float,
        default=95.0,
        help="Target dataset accuracy percentage to stop early.",
    )
    parser.add_argument(
        "--plateau-rounds",
        type=int,
        default=2,
        help="Consecutive rounds below min-improvement before stopping.",
    )
    parser.add_argument(
        "--min-improvement",
        type=float,
        default=0.5,
        help="Minimum per-round accuracy improvement percentage.",
    )
    parser.add_argument(
        "--clip-error-threshold",
        type=float,
        default=0.05,
        help="Maximum per-clip OI-WER allowed before marking inaccurate.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing loop_state.json and corrected_manifest.jsonl.",
    )
    parser.add_argument(
        "--use-live-adapters",
        action="store_true",
        help="Invoke live local CPU IndicConformer and Qwen3-ASR adapters.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    parser = build_parser()
    args = parser.parse_args(argv)

    config = LoopConfig(
        batch_size=args.batch_size,
        max_iterations=args.max_iterations,
        max_clips=args.max_clips,
        target_accuracy_pct=args.target_accuracy,
        plateau_rounds=args.plateau_rounds,
        min_improvement_pct=args.min_improvement,
        clip_error_threshold=args.clip_error_threshold,
        use_live_adapters=args.use_live_adapters,
    )

    try:
        state = run_correction_loop(
            input_manifest=args.input_manifest,
            output_manifest=args.output_manifest,
            log_file=args.log_file,
            state_file=args.state_file,
            config=config,
            resume=args.resume,
        )
    except Exception as exc:
        print(
            json.dumps({"status": "error", "detail": f"{type(exc).__name__}: {exc}"}),
            file=sys.stderr,
        )
        return 1

    print(json.dumps(state, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
