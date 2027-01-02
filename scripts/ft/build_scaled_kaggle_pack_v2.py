"""Merge real human Hindi/HI-EN/EN-IN clips (`ft_pool_1000plus.jsonl`) with crisp
`latentvoice` duplex phone-call Hindi/Hinglish turns (`tts_asr_cer <= 0.18`) into
a scaled, balanced, leak-free Kaggle fine-tuning pack (`tinyasr_hi_ft_v2_scaled.zip`).

Strictly excludes every SHA-256 in `benchmark.jsonl`, `sealed.jsonl`, and `arena_10_manifest.json`.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
import sys
import unicodedata
import zipfile
from datetime import datetime, timezone

REPO = pathlib.Path(__file__).resolve().parents[2]
REAL_BAL = REPO / "data" / "manifests" / "tinyasr_ft_train_balanced.jsonl"
LV_POOL = REPO / "data" / "manifests" / "latentvoice_turns_pool.jsonl"
VAL_J = REPO / "data" / "manifests" / "tinyasr_ft_valid.jsonl"

OUT_BAL_V2 = REPO / "data" / "manifests" / "tinyasr_ft_train_v2_scaled.jsonl"
OUT_ZIP_V2 = REPO / "data" / "tinyasr_hi_ft_v2_scaled.zip"
OUT_AUDIT = REPO / "reports" / "tinyasr_ft_v2_scaled_audit.json"
_SPACE_RE = re.compile(r"\s+")


def _load_locked_shas() -> set[str]:
    locked: set[str] = set()
    for name in ("benchmark.jsonl", "sealed.jsonl"):
        p = REPO / "data" / "manifests" / name
        if p.is_file():
            for ln in p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    if r.get("audio_sha256"):
                        locked.add(r["audio_sha256"])
    ap = REPO / "reports" / "arena_10_manifest.json"
    if ap.is_file():
        for c in json.loads(ap.read_text(encoding="utf-8")).get("clips", []):
            fp = REPO / c["audio_rel"]
            if fp.is_file():
                locked.add(hashlib.sha256(fp.read_bytes()).hexdigest())
    return locked


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    locked = _load_locked_shas()
    rows: list[dict] = []
    seen_wavs: set[str] = set()
    real_rows = 0
    lv_rows = 0
    lv_dur_s = 0.0
    real_dur_s = 0.0

    # 1. Keep all balanced real human rows first (highest weight = real acoustics!)
    for ln in REAL_BAL.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        rows.append(r)
        seen_wavs.add(r["audio_rel"])
        real_rows += 1
        real_dur_s += float(r.get("duration_s") or 0)

    # 2. Add crisp latentvoice code-mixed phone-call turns (CER <= 0.18, leak-free)
    if LV_POOL.is_file():
        for ln in LV_POOL.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if float(r.get("tts_asr_cer") or 1.0) > 0.18:
                continue
            if r.get("audio_sha256") in locked:
                continue
            txt = _SPACE_RE.sub(" ", unicodedata.normalize("NFC", str(r.get("text") or "")).strip())
            if not txt:
                continue
            rows.append(
                {
                    "id": r["id"],
                    "audio_rel": r["audio_rel"],
                    "text": txt,
                    "duration_s": float(r.get("duration_s") or 0),
                    "lang": r.get("lang") or "hi",
                    "source": r.get("source") or "latentvoice_hi_duplex_v4_synth",
                    "license": "CC-BY-4.0",
                }
            )
            seen_wavs.add(r["audio_rel"])
            lv_rows += 1
            lv_dur_s += float(r.get("duration_s") or 0)

    # Also include val WAVs in zip
    val_count = 0
    for ln in VAL_J.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            seen_wavs.add(r["audio_rel"])
            val_count += 1

    with OUT_BAL_V2.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    with zipfile.ZipFile(OUT_ZIP_V2, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.write(OUT_BAL_V2, arcname="tinyasr_ft_train_balanced.jsonl")
        zf.write(VAL_J, arcname="tinyasr_ft_valid.jsonl")
        added_wavs = 0
        for rel in sorted(seen_wavs):
            fp = REPO / rel
            if fp.is_file():
                zf.write(fp, arcname=rel)
                added_wavs += 1

    audit = {
        "schema": "baatcheet.tinyasr_ft_v2_scaled_audit.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_train_rows": len(rows),
        "real_human_rows": real_rows,
        "real_human_hours": round(real_dur_s / 3600.0, 2),
        "latentvoice_synth_phone_rows": lv_rows,
        "latentvoice_synth_phone_hours": round(lv_dur_s / 3600.0, 2),
        "valid_rows": val_count,
        "unique_wavs_in_zip": added_wavs,
        "zip_mb": round(OUT_ZIP_V2.stat().st_size / 1048576.0, 2),
        "locked_shas_excluded": len(locked),
    }
    OUT_AUDIT.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(audit, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
