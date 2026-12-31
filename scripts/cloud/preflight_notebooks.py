"""CLI runner for automated free-tier Colab & Kaggle notebook preflight validation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from baatcheet_stt.training.notebook_preflight import run_notebooks_preflight  # noqa: E402


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate free-tier Colab & Kaggle notebooks for Baatcheet-STT.",
    )
    parser.add_argument(
        "--notebooks-dir",
        type=Path,
        default=Path("notebooks"),
        help="Directory containing .ipynb notebooks (default: notebooks).",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=_REPO_ROOT,
        help="Repository root used to verify referenced scripts/configs.",
    )
    args = parser.parse_args(argv)

    summary = run_notebooks_preflight(
        notebooks_dir=args.notebooks_dir,
        repo_root=args.repo_root,
    )
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if summary.get("status") == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
