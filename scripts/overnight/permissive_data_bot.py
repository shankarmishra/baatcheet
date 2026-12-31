"""Permissive audio/noise harvester bot (OpenSLR 28 RIRS_NOISES, Apache-2.0).

Strict guardrails:
  - Stops cleanly if free disk space on C: falls below 25 GB.
  - Downloads ONLY Apache-2.0 / CC-BY-4.0 / CC0-1.0 / MIT permissive archives.
  - Records exact provenance in `data/manifests/augmentation_sources_log.jsonl`.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import urllib.request
import zipfile

REPO_ROOT = Path(__file__).resolve().parents[2]
AUG_DIR = REPO_ROOT / "data" / "audio" / "augmentation" / "rirs_noises"
LOG_PATH = REPO_ROOT / "data" / "manifests" / "augmentation_sources_log.jsonl"
RIRS_URL = "https://www.openslr.org/resources/28/rirs_noises.zip"
MIN_FREE_GB = 25.0


def _free_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / (1024 ** 3)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def harvest_rirs() -> dict[str, object]:
    free = _free_gb(REPO_ROOT)
    if free < MIN_FREE_GB:
        return {"status": "skipped_low_disk", "free_gb": round(free, 2), "min_required_gb": MIN_FREE_GB}

    AUG_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = AUG_DIR / "rirs_noises.zip"
    extract_marker = AUG_DIR / "RIRS_NOISES"

    if extract_marker.exists():
        wavs = list(extract_marker.rglob("*.wav"))
        return {"status": "already_present", "wav_count": len(wavs), "free_gb": round(free, 2)}

    if not zip_path.exists():
        print(f"Downloading OpenSLR 28 RIRS_NOISES (Apache-2.0) -> {zip_path} ...", flush=True)
        urllib.request.urlretrieve(RIRS_URL, str(zip_path))

    sha = _sha256_file(zip_path)
    size_mb = round(zip_path.stat().st_size / (1024 ** 2), 2)
    print(f"Extracting {size_mb} MB (sha256={sha[:12]}...) ...", flush=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(AUG_DIR)

    wavs = list(extract_marker.rglob("*.wav"))
    zip_path.unlink(missing_ok=True)  # Reclaim disk after extraction

    rec = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "source_id": "openslr_28_rirs_noises",
        "url": RIRS_URL,
        "license": "Apache-2.0",
        "archive_sha256": sha,
        "archive_size_mb": size_mb,
        "extracted_wav_count": len(wavs),
        "private_use_only": True,
    }
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return {"status": "downloaded_and_extracted", **rec, "free_gb_after": round(_free_gb(REPO_ROOT), 2)}


def main() -> int:
    res = harvest_rirs()
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
