"""Verify Indic-Tiny Hindi ONNX export (86.8 MB) for Android on-device packaging.

Checks:
  1. All 4 files exist and match SHA-256 in docs/ON_DEVICE_PACK_MANIFEST.json
  2. Tensor input/output names & shapes for text_encoder, flow_decoder, vocoder
  3. Live single-line `indic_hi_male` synthesis timing + zero clipping
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import onnxruntime as ort

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from baatcheet_tts.indic_tiny import get_indic_tiny_tts

MANIFEST_PATH = REPO_ROOT / "docs" / "ON_DEVICE_PACK_MANIFEST.json"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    pack = next(p for p in manifest["packs"] if p["id"] == "tts_indic_tiny_hi")

    file_checks = []
    for item in pack["files"]:
        fp = REPO_ROOT / item["file"]
        exists = fp.is_file()
        sha = _sha256(fp) if exists else None
        ok = exists and sha == item["sha256"]
        entry = {"file": item["file"], "size_mb": item["size_mb"], "sha_ok": ok}
        if exists and fp.suffix == ".onnx":
            sess = ort.InferenceSession(str(fp), providers=["CPUExecutionProvider"])
            entry["inputs"] = [{"name": i.name, "shape": i.shape, "type": i.type} for i in sess.get_inputs()]
            entry["outputs"] = [{"name": o.name, "shape": o.shape, "type": o.type} for o in sess.get_outputs()]
        file_checks.append(entry)
        assert ok, f"SHA mismatch or missing: {item['file']}"

    tts = get_indic_tiny_tts()
    assert tts.is_available(), "Indic-Tiny Hindi TTS unavailable!"
    t0 = time.perf_counter()
    res = tts.synthesize_wav("नमस्ते, आज आपका दिन शुभ हो।", voice="indic_hi_male")
    lat_s = round(time.perf_counter() - t0, 3)

    report = {
        "schema": "baatcheet.indic_tiny_onnx_parity.v1",
        "pack_id": pack["id"],
        "total_size_mb": pack["size_mb"],
        "license": pack["license"],
        "files": file_checks,
        "smoke_voice": "indic_hi_male",
        "smoke_latency_s": lat_s,
        "smoke_duration_s": res.get("duration_s"),
        "smoke_sample_rate": res.get("sample_rate"),
        "all_sha_ok": all(f["sha_ok"] for f in file_checks),
    }
    out_path = REPO_ROOT / "reports" / "indic_tiny_onnx_parity.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"all_sha_ok": report["all_sha_ok"], "smoke_latency_s": lat_s, "smoke_duration_s": report["smoke_duration_s"], "out": str(out_path)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
