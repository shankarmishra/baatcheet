"""Helper script (intended for Kaggle/Colab GPU) to draft transcripts for pending Hinglish clips.

Reads `data/manifests/curated_manifest.jsonl`, filters `verification_status == "pending"`
(e.g. the 130 YouTube CC-BY Hinglish clips), and writes a queue JSONL for GPU pseudo-labeling
and human review in Baatcheet Voice Lab.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def build_pending_queue(manifest_path: Path, output_path: Path) -> int:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    pending: list[dict[str, object]] = []
    for line in manifest_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        if str(rec.get("verification_status") or "") == "pending":
            pending.append(
                {
                    "id": rec.get("id"),
                    "audio_filepath": rec.get("audio_filepath"),
                    "duration": rec.get("duration"),
                    "source_id": rec.get("source_id"),
                    "license": rec.get("license"),
                    "lang_mix": rec.get("lang_mix"),
                    "model_transcripts": rec.get("model_transcripts") or {},
                    "corrected_transcript": rec.get("corrected_transcript") or "",
                    "verification_status": "pending",
                }
            )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in pending:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(pending)


def main() -> int:
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Build pending Hinglish transcription queue JSONL.")
    parser.add_argument("--manifest", type=Path, default=repo_root / "data" / "manifests" / "curated_manifest.jsonl")
    parser.add_argument("--out", type=Path, default=repo_root / "data" / "manifests" / "pending_hinglish_queue.jsonl")
    args = parser.parse_args()
    count = build_pending_queue(args.manifest, args.out)
    print(json.dumps({"pending_queue_count": count, "output": str(args.out)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
