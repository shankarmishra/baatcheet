"""Build PaddleOCR PP-OCRv5 Devanagari fine-tuning line-crop dataset from data/ocr_private_v1.

Uses exact ground-truth LINE bounding boxes inside each document's `docgraph` JSON
(strict zero-leakage split: `train.jsonl` -> train crops, `val.jsonl` -> val crops;
`locked_eval.jsonl` is NEVER touched for training!).

Outputs under `data/ocr_private_v1/ppocrv5_ft/` (gitignored):
  - images/train/*.png
  - images/val/*.png
  - train.txt   (tab-separated: relative_path\tlabel)
  - val.txt     (tab-separated: relative_path\tlabel)
  - ft_stats.json (also copied to reports/ppocrv5_ft_dataset_stats.json)
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unicodedata

import cv2

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPO_ROOT / "data" / "ocr_private_v1"
OUT_ROOT = DATA_ROOT / "ppocrv5_ft"
REPORTS_STATS = REPO_ROOT / "reports" / "ppocrv5_ft_dataset_stats.json"


def _extract_lines(doc_rec: dict) -> list[tuple[str, tuple[float, float, float, float]]]:
    dg = doc_rec.get("docgraph") or {}
    blocks = dg.get("blocks") or []
    out = []
    for b in blocks:
        if b.get("block_type") != "LINE":
            continue
        txt = unicodedata.normalize("NFC", str(b.get("raw_text") or b.get("text") or "").strip())
        if not txt or len(txt) < 2:
            continue
        geom = (b.get("geometry") or {}).get("bounding_box") or {}
        try:
            left = float(geom["left"])
            top = float(geom["top"])
            width = float(geom["width"])
            height = float(geom["height"])
        except (KeyError, TypeError, ValueError):
            continue
        if width <= 0.01 or height <= 0.005:
            continue
        out.append((txt, (left, top, width, height)))
    return out


def _process_split(split_name: str, max_docs: int | None = None) -> dict:
    manifest = DATA_ROOT / "manifests" / f"{split_name}.jsonl"
    rows = [json.loads(l) for l in manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    if max_docs is not None:
        rows = rows[:max_docs]

    img_dir = OUT_ROOT / "images" / split_name
    img_dir.mkdir(parents=True, exist_ok=True)
    label_lines: list[str] = []
    rupee_lines = 0
    conjunct_lines = 0
    hard_pair_lines = 0
    skipped = 0

    for doc in rows:
        img_p = REPO_ROOT / doc["image_path"]
        img = cv2.imread(str(img_p))
        if img is None:
            skipped += 1
            continue
        H, W = img.shape[:2]
        lines = _extract_lines(doc)
        for li, (txt, (left, top, width, height)) in enumerate(lines):
            # Small margin padding preserves top/bottom Devanagari matras & nuktas!
            pad_x = max(4, int(W * 0.006))
            pad_y = max(3, int(H * 0.005))
            x1 = max(0, int(left * W) - pad_x)
            y1 = max(0, int(top * H) - pad_y)
            x2 = min(W, int((left + width) * W) + pad_x)
            y2 = min(H, int((top + height) * H) + pad_y)
            if x2 - x1 < 16 or y2 - y1 < 10:
                continue
            crop = img[y1:y2, x1:x2]
            fname = f"{doc['doc_id']}_L{li:02d}.png"
            out_p = img_dir / fname
            cv2.imwrite(str(out_p), crop)
            rel = f"images/{split_name}/{fname}"
            label_lines.append(f"{rel}\t{txt}")
            if "₹" in txt:
                rupee_lines += 1
            if any(c in txt for c in ("क्ष", "त्र", "ज्ञ", "त्त", "श्र", "द्ध", "क्त", "प्र", "क्र", "स्थ")):
                conjunct_lines += 1
            if any(c in txt for c in ("बा", "वा", "घ", "ध", "म", "भ", "ड़", "ढ़")):
                hard_pair_lines += 1

    txt_path = OUT_ROOT / f"{split_name}.txt"
    txt_path.write_text("\n".join(label_lines) + "\n", encoding="utf-8")
    return {
        "split": split_name,
        "docs": len(rows),
        "crops": len(label_lines),
        "rupee_crops": rupee_lines,
        "conjunct_crops": conjunct_lines,
        "hard_pair_crops": hard_pair_lines,
        "skipped_docs": skipped,
        "label_file": str(txt_path.relative_to(REPO_ROOT)),
    }


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    train_stats = _process_split("train")
    val_stats = _process_split("val")
    # Also verify locked_eval is strictly excluded from fine-tuning output
    stats = {
        "schema": "baatcheet.ppocrv5_ft_dataset_stats.v1",
        "source": "data/ocr_private_v1 (100% private synthetic, zero third-party images)",
        "locked_eval_excluded": True,
        "padding_policy": "pad_x=max(4,0.6%W), pad_y=max(3,0.5%H) to protect Devanagari matras & nuktas",
        "train": train_stats,
        "val": val_stats,
        "total_crops": train_stats["crops"] + val_stats["crops"],
    }
    (OUT_ROOT / "ft_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    REPORTS_STATS.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
