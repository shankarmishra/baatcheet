"""Versioned Open-Source Model Registry for Baatcheet Vision Engine.

Tracks every approved, candidate, and rejected model with verified SHA-256 hashes,
sizes, licenses, commercial-distribution status, supported scripts, and device tiers.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
MODELS_OCR_DIR = REPO_ROOT / "models" / "ocr"


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    version: str
    role: str  # scanner | detector | recognizer | layout | deep_ocr_vlm | vision_assistant
    format: str  # ort | onnx | gguf | api_local
    rel_path: str
    size_bytes: int
    sha256: str
    license: str
    commercial_ok: bool
    scripts: tuple[str, ...]
    device_tiers: tuple[str, ...]  # entry | mid | flagship | pc
    status: str  # active | candidate | optional_pack | rejected | baseline_only
    notes: str = ""

    @property
    def abs_path(self) -> Path:
        return REPO_ROOT / self.rel_path

    @property
    def size_mb(self) -> float:
        return round(self.size_bytes / 1048576.0, 2)


MODEL_REGISTRY: tuple[ModelSpec, ...] = (
    ModelSpec(
        model_id="docquadnet-256",
        version="256.ort",
        role="scanner",
        format="ort",
        rel_path="models/ocr/docquadnet/docquadnet256.ort",
        size_bytes=13404952,
        sha256="aaef348eb81709d26f7e8974401795b141d70ba88bc69792c779fbae102eadaa",
        license="ONNX Runtime (model provenance verified in exam-checker)",
        commercial_ok=True,
        scripts=("agnostic",),
        device_tiers=("entry", "mid", "flagship", "pc"),
        status="active",
        notes="4-corner document detection + mask logits; +9.65/+11.33 pts on tilted photos, 0/24 false warps flat.",
    ),
    ModelSpec(
        model_id="ppocrv5-mobile-det",
        version="v5",
        role="detector",
        format="onnx",
        rel_path="models/ocr/pp_ocrv5_deva/ppocrv5_mobile_det.onnx",
        size_bytes=4826518,
        sha256="a431985659dc921974177a95adcfbb90fd9e51989a5e04d70d0b75f597b6e61d",
        license="Apache-2.0",
        commercial_ok=True,
        scripts=("agnostic",),
        device_tiers=("entry", "mid", "flagship", "pc"),
        status="active",
        notes="Fast mobile text detector; 0 loops across 24 locked_eval docs.",
    ),
    ModelSpec(
        model_id="ppocrv5-deva-rec",
        version="v5",
        role="recognizer",
        format="onnx",
        rel_path="models/ocr/pp_ocrv5_deva/devanagari_ppocrv5_mobile_rec.onnx",
        size_bytes=7912311,
        sha256="cb789212ce96c69d3e74728ae4309d179281d68cb3945d0616b67cafab41c986",
        license="Apache-2.0",
        commercial_ok=True,
        scripts=("Devanagari", "Hindi", "Marathi", "Common"),
        device_tiers=("entry", "mid", "flagship", "pc"),
        status="active",
        notes="570 CTC classes including rupee symbol; 25,352-crop Kaggle FT pack prepared.",
    ),
    ModelSpec(
        model_id="ppocrv5-en-rec",
        version="v5",
        role="recognizer",
        format="onnx",
        rel_path="models/ocr/pp_ocrv5_deva/en_ppocrv5_mobile_rec.onnx",
        size_bytes=7848423,
        sha256="b5f833dfc5d0eb71da397b4efa06ebeee9b431b690a47d6af40d77d8eabc557f",
        license="Apache-2.0",
        commercial_ok=True,
        scripts=("Latin", "English", "Digits"),
        device_tiers=("entry", "mid", "flagship", "pc"),
        status="active",
        notes="438 CTC classes; ScriptRouter upgrades Latin/numeric lines.",
    ),
    ModelSpec(
        model_id="paddleocr-vl-1.8",
        version="1.8-bf16-gguf",
        role="deep_ocr_vlm",
        format="gguf",
        rel_path="models/ocr/paddleocr_vl_18_gguf/PaddleOCR-VL-1.8-GGUF.gguf",
        size_bytes=935768736,
        sha256="01583c92c074f87c87b6b79f40097848fdc79c752eb312dd77dfed4af61414ac",
        license="Apache-2.0",
        commercial_ok=True,
        scripts=("Devanagari", "Hindi", "Marathi", "English", "Multilingual-109"),
        device_tiers=("flagship", "pc"),
        status="active",
        notes="Requires matching mmproj (840.92 MB, SHA 7562bdda...c76ab567). 171/171 rupee symbols, 98.78%/93.28% Deva stress.",
    ),
    ModelSpec(
        model_id="paddleocr-vl-1.8-mmproj",
        version="1.8-bf16-gguf",
        role="deep_ocr_vlm",
        format="gguf",
        rel_path="models/ocr/paddleocr_vl_18_gguf/PaddleOCR-VL-1.8-GGUF-mmproj.gguf",
        size_bytes=881770560,
        sha256="7562bdda11508e21e988791409a01b2e65a7e7dd97d8ecd5baec475ec76ab567",
        license="Apache-2.0",
        commercial_ok=True,
        scripts=("agnostic",),
        device_tiers=("flagship", "pc"),
        status="active",
        notes="Matching visual encoder projector for paddleocr-vl-1.8.",
    ),
    ModelSpec(
        model_id="ppocrv6-tiny-det",
        version="v6-tiny",
        role="detector",
        format="onnx",
        rel_path="models/ocr/pp_ocrv6_tiny_det/inference.onnx",
        size_bytes=1780590,
        sha256="193bab7a04fca699a6c82e6abb5b81bdb28177f0abd4062552b04908dafb19f8",
        license="Apache-2.0",
        commercial_ok=True,
        scripts=("agnostic",),
        device_tiers=("entry", "mid", "flagship", "pc"),
        status="candidate",
        notes="2.71x smaller PPLCNetV4 + RepLKFPN detector (verified drop-in ONNX tensor match); A/B gated vs ppocrv5-mobile-det.",
    ),
    ModelSpec(
        model_id="pp-doclayoutv4",
        version="v4",
        role="layout",
        format="onnx",
        rel_path="models/ocr/pp_doclayoutv4/inference.onnx",
        size_bytes=136832715,
        sha256="",
        license="Apache-2.0",
        commercial_ok=True,
        scripts=("agnostic",),
        device_tiers=("mid", "flagship", "pc"),
        status="optional_pack",
        notes="Quadrilateral layout + joint reading order ONNX on HF (130.50 MB); optional download pack.",
    ),
    ModelSpec(
        model_id="qwen3-vl-2b-instruct",
        version="2b-gguf",
        role="vision_assistant",
        format="gguf",
        rel_path="models/vision/qwen3_vl_2b/model.gguf",
        size_bytes=0,
        sha256="",
        license="Apache-2.0",
        commercial_ok=True,
        scripts=("Multilingual", "English", "Hindi"),
        device_tiers=("flagship", "pc"),
        status="optional_pack",
        notes="Compact Apache-2.0 multimodal VLM for grounded Vision Assistant (separate from verbatim OCR).",
    ),
    ModelSpec(
        model_id="chandra-ocr-2",
        version="2.0",
        role="deep_ocr_vlm",
        format="gguf",
        rel_path="",
        size_bytes=0,
        sha256="",
        license="Modified OpenRAIL-M (weights)",
        commercial_ok=False,
        scripts=("Multilingual",),
        device_tiers=(),
        status="rejected",
        notes="Rejected: anti-competition clause & $2M revenue cap on weights.",
    ),
)


def list_models(*, role: str | None = None, status: str | None = None, tier: str | None = None) -> list[ModelSpec]:
    out = list(MODEL_REGISTRY)
    if role:
        out = [m for m in out if m.role == role]
    if status:
        out = [m for m in out if m.status == status]
    if tier:
        out = [m for m in out if tier in m.device_tiers]
    return out


def verify_model_integrity(spec: ModelSpec) -> dict[str, Any]:
    if not spec.rel_path:
        return {"model_id": spec.model_id, "present": False, "sha_ok": False, "reason": "not_local"}
    p = spec.abs_path
    if not p.is_file():
        return {"model_id": spec.model_id, "present": False, "sha_ok": False, "reason": "missing_file"}
    actual_size = p.stat().st_size
    if not spec.sha256:
        return {"model_id": spec.model_id, "present": True, "size_bytes": actual_size, "sha_ok": None}
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    actual_sha = h.hexdigest()
    return {
        "model_id": spec.model_id,
        "present": True,
        "size_bytes": actual_size,
        "expected_sha256": spec.sha256,
        "actual_sha256": actual_sha,
        "sha_ok": actual_sha == spec.sha256,
    }


def export_registry_summary() -> dict[str, Any]:
    return {
        "schema": "baatcheet.vision_model_registry.v1",
        "models": [
            {
                "model_id": m.model_id,
                "version": m.version,
                "role": m.role,
                "format": m.format,
                "size_mb": m.size_mb,
                "license": m.license,
                "commercial_ok": m.commercial_ok,
                "scripts": list(m.scripts),
                "device_tiers": list(m.device_tiers),
                "status": m.status,
                "present_locally": bool(m.rel_path and m.abs_path.is_file()),
                "notes": m.notes,
            }
            for m in MODEL_REGISTRY
        ],
    }
