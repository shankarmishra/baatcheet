"""Package curated leak-free Hindi + Code-Mixed (HI-EN) + Single-Word training pack
into a clean Kaggle-ready zip archive (never committed to Git!).
"""

from __future__ import annotations

import json
import pathlib
import zipfile

REPO = pathlib.Path(__file__).resolve().parents[2]
TRAIN_BAL = REPO / "data" / "manifests" / "tinyasr_ft_train_balanced.jsonl"
VALID_J = REPO / "data" / "manifests" / "tinyasr_ft_valid.jsonl"
OUT_ZIP = REPO / "data" / "tinyasr_hi_ft_kaggle.zip"


def main() -> int:
    seen_audio: set[str] = set()
    for mf in (TRAIN_BAL, VALID_J):
        if not mf.is_file():
            raise FileNotFoundError(mf)
        for ln in mf.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            seen_audio.add(r["audio_rel"])

    OUT_ZIP.parent.mkdir(parents=True, exist_ok=True)
    added_wavs = 0
    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.write(TRAIN_BAL, arcname="tinyasr_ft_train_balanced.jsonl")
        zf.write(VALID_J, arcname="tinyasr_ft_valid.jsonl")
        for rel in sorted(seen_audio):
            ap = REPO / rel
            if ap.is_file():
                zf.write(ap, arcname=rel)
                added_wavs += 1

    print(f"PACKAGED: {OUT_ZIP} | {OUT_ZIP.stat().st_size / 1048576:.2f} MB | {added_wavs} unique WAVs", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
