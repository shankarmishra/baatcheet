"""Offline OCR engine adapters and honest fallback (PDF §2, §4, §6, §20).

Strict guarantees:
- Zero paid APIs, zero hosted inference, zero cloud fallback, zero GPL.
- Never fake success when binaries/weights are absent.
- Never download model weights during inference.
"""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import cv2

from .contracts import (
    BoundingBox,
    OcrEngine,
    OcrLine,
    OcrResult,
    OcrStatus,
    PreparedOcrInput,
)

# Language mapping for Tesseract traineddata codes.
_TESSERACT_LANG_MAP: dict[str, str] = {
    "en": "eng",
    "eng": "eng",
    "hi": "hin",
    "hin": "hin",
    "mr": "mar",
    "mar": "mar",
    "ta": "tam",
    "tam": "tam",
    "te": "tel",
    "tel": "tel",
    "hinglish": "hin+eng",
}


class NullFallbackEngine(OcrEngine):
    """Honest fallback engine returned when no local OCR engine is installed."""

    @property
    def engine_id(self) -> str:
        return "null_fallback"

    @property
    def model_version(self) -> str:
        return "none"

    @property
    def license_id(self) -> str:
        return "project_internal"

    @property
    def supported_languages(self) -> tuple[str, ...]:
        return ()

    def is_available(self) -> bool:
        return False

    def availability_detail(self) -> str:
        return (
            "No local offline OCR engine is installed "
            "(tesseract binary missing, paddleocr package/weights not installed). "
            "Cloud fallback is prohibited."
        )

    def recognize(self, prepared: PreparedOcrInput) -> OcrResult:
        return OcrResult(
            status=OcrStatus.UNSUPPORTED,
            raw_text="",
            lines=(),
            engine_id=self.engine_id,
            model_version=self.model_version,
            preprocessing_id=prepared.preprocessing_id,
            warnings=(
                "No offline OCR backend available; returning explicit UNSUPPORTED status.",
                "Install local Tesseract (Apache-2.0) or PaddleOCR PP-OCRv5 weights.",
            ),
            elapsed_ms=0,
            offline=True,
            error_message=self.availability_detail(),
            accuracy_status="not_measured",
            measured_cer=None,
            measured_wer=None,
            provenance=prepared.metadata,
        )


class TesseractOcrEngine(OcrEngine):
    """Local Tesseract OCR adapter (Apache-2.0, zero cloud)."""

    def __init__(self, binary_path: str | None = None, timeout_sec: int = 30) -> None:
        self._explicit_binary = binary_path
        self._timeout_sec = timeout_sec

    def _resolve_binary(self) -> str | None:
        if self._explicit_binary:
            candidate = Path(self._explicit_binary)
            if candidate.is_file():
                return str(candidate)
            return shutil.which(self._explicit_binary)
        return shutil.which("tesseract")

    @property
    def engine_id(self) -> str:
        return "tesseract"

    @property
    def model_version(self) -> str:
        binary = self._resolve_binary()
        if not binary:
            return "not_installed"
        try:
            proc = subprocess.run(
                [binary, "--version"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            first_line = (proc.stdout or proc.stderr).strip().splitlines()
            return first_line[0] if first_line else "unknown_local_version"
        except (OSError, subprocess.SubprocessError):
            return "unknown_local_version"

    @property
    def license_id(self) -> str:
        return "Apache-2.0"

    @property
    def supported_languages(self) -> tuple[str, ...]:
        return ("en", "hi", "mr", "ta", "te")

    def is_available(self) -> bool:
        return self._resolve_binary() is not None

    def availability_detail(self) -> str:
        binary = self._resolve_binary()
        if binary:
            return f"Tesseract found locally at {binary}."
        return "Tesseract binary not found on PATH (shutil.which('tesseract') returned None)."

    def _build_lang_arg(self, requested_languages: tuple[str, ...]) -> str:
        if not requested_languages:
            return "eng"
        mapped: list[str] = []
        for lang in requested_languages:
            tess_code = _TESSERACT_LANG_MAP.get(lang.strip().lower())
            if tess_code:
                for part in tess_code.split("+"):
                    if part not in mapped:
                        mapped.append(part)
        return "+".join(mapped) if mapped else "eng"

    def recognize(self, prepared: PreparedOcrInput) -> OcrResult:
        start_ns = time.monotonic_ns()
        binary = self._resolve_binary()
        if not binary:
            elapsed_ms = int((time.monotonic_ns() - start_ns) / 1_000_000)
            return OcrResult(
                status=OcrStatus.NOT_INSTALLED,
                raw_text="",
                lines=(),
                engine_id=self.engine_id,
                model_version="not_installed",
                preprocessing_id=prepared.preprocessing_id,
                warnings=(self.availability_detail(),),
                elapsed_ms=elapsed_ms,
                offline=True,
                error_message="Tesseract OCR binary is not installed locally.",
                accuracy_status="not_measured",
                provenance=prepared.metadata,
            )

        lang_arg = self._build_lang_arg(prepared.requested_languages)
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                tmp_path = Path(tmp.name)
            ok = cv2.imwrite(str(tmp_path), prepared.image_array)
            if not ok:
                raise RuntimeError("Failed to encode prepared image to temporary PNG.")
            proc = subprocess.run(
                [binary, str(tmp_path), "stdout", "-l", lang_arg, "tsv"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=self._timeout_sec,
                check=False,
            )
        except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
            elapsed_ms = int((time.monotonic_ns() - start_ns) / 1_000_000)
            return OcrResult(
                status=OcrStatus.FAILED,
                raw_text="",
                lines=(),
                engine_id=self.engine_id,
                model_version=self.model_version,
                preprocessing_id=prepared.preprocessing_id,
                warnings=(f"Local Tesseract execution failed: {type(exc).__name__}",),
                elapsed_ms=elapsed_ms,
                offline=True,
                error_message=str(exc),
                accuracy_status="not_measured",
                provenance=prepared.metadata,
            )
        finally:
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass

        elapsed_ms = int((time.monotonic_ns() - start_ns) / 1_000_000)
        if proc.returncode != 0:
            stderr_msg = proc.stderr.strip() or f"Exit code {proc.returncode}"
            status = (
                OcrStatus.UNSUPPORTED
                if "Error opening data file" in stderr_msg or "Failed loading language" in stderr_msg
                else OcrStatus.FAILED
            )
            return OcrResult(
                status=status,
                raw_text="",
                lines=(),
                engine_id=self.engine_id,
                model_version=self.model_version,
                preprocessing_id=prepared.preprocessing_id,
                warnings=(f"Tesseract returned error for language pack '{lang_arg}'.",),
                elapsed_ms=elapsed_ms,
                offline=True,
                error_message=stderr_msg,
                accuracy_status="not_measured",
                provenance=prepared.metadata,
            )

        lines = _parse_tesseract_tsv(proc.stdout)
        raw_text = "\n".join(line.text for line in lines)
        return OcrResult(
            status=OcrStatus.OK,
            raw_text=raw_text,
            lines=lines,
            engine_id=self.engine_id,
            model_version=self.model_version,
            preprocessing_id=prepared.preprocessing_id,
            warnings=(
                "Raw Tesseract confidence values are uncalibrated; calibrated_confidence=None.",
            ),
            elapsed_ms=elapsed_ms,
            offline=True,
            accuracy_status="not_measured",
            measured_cer=None,
            measured_wer=None,
            provenance=prepared.metadata,
        )


def _parse_tesseract_tsv(tsv_output: str) -> tuple[OcrLine, ...]:
    """Group Tesseract TSV word rows into ordered OcrLine records."""
    rows = tsv_output.splitlines()
    if len(rows) <= 1:
        return ()

    grouped: dict[tuple[str, str, str, str], list[tuple[int, int, int, int, str, float | None]]] = {}
    order: list[tuple[str, str, str, str]] = []

    for raw_row in rows[1:]:
        parts = raw_row.split("\t")
        if len(parts) < 12:
            continue
        level = parts[0]
        if level != "5":
            continue
        word = parts[11].strip()
        if not word:
            continue
        key = (parts[1], parts[2], parts[3], parts[4])
        try:
            left, top, width, height = int(parts[6]), int(parts[7]), int(parts[8]), int(parts[9])
            conf_raw = float(parts[10])
            conf = max(0.0, min(1.0, conf_raw / 100.0)) if conf_raw >= 0 else None
        except ValueError:
            left, top, width, height, conf = 0, 0, 0, 0, None

        if key not in grouped:
            grouped[key] = []
            order.append(key)
        grouped[key].append((left, top, left + width, top + height, word, conf))

    lines: list[OcrLine] = []
    for idx, key in enumerate(order):
        words = grouped[key]
        text = " ".join(w[4] for w in words)
        x1 = float(min(w[0] for w in words))
        y1 = float(min(w[1] for w in words))
        x2 = float(max(w[2] for w in words))
        y2 = float(max(w[3] for w in words))
        confs = [w[5] for w in words if w[5] is not None]
        mean_conf = (sum(confs) / len(confs)) if confs else None
        lines.append(
            OcrLine(
                text=text,
                bounding_box=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
                engine_confidence=mean_conf,
                calibrated_confidence=None,
                reading_order=idx,
            )
        )
    return tuple(lines)


class PaddleOcrEngine(OcrEngine):
    """PaddleOCR PP-OCRv5 adapter placeholder (returns NOT_INSTALLED until weights exist).

    Note: PaddleOCR code is Apache-2.0; verify exact PP-OCRv5 model-weight and dataset
    licences separately before shipping (PDF §2).
    """

    def __init__(self, model_dir: str | Path | None = None, pinned_version: str = "PP-OCRv5") -> None:
        self._model_dir = Path(model_dir) if model_dir is not None else None
        self._pinned_version = pinned_version

    def _package_installed(self) -> bool:
        return importlib.util.find_spec("paddleocr") is not None

    def _weights_present(self) -> bool:
        if self._model_dir is None:
            return False
        if not self._model_dir.is_dir():
            return False
        # Require explicit manifest + local model files (no implicit network download).
        return any(self._model_dir.rglob("*.onnx")) or any(
            self._model_dir.rglob("*.pdmodel")
        )

    @property
    def engine_id(self) -> str:
        return "paddle_ppocrv5"

    @property
    def model_version(self) -> str:
        return self._pinned_version if self.is_available() else "not_installed"

    @property
    def license_id(self) -> str:
        return "Apache-2.0"

    @property
    def supported_languages(self) -> tuple[str, ...]:
        return ("en", "hi", "mr", "ta", "te")

    def is_available(self) -> bool:
        return self._package_installed() and self._weights_present()

    def availability_detail(self) -> str:
        pkg_ok = self._package_installed()
        weights_ok = self._weights_present()
        if pkg_ok and weights_ok:
            return f"PaddleOCR package and local weights present under {self._model_dir}."
        missing: list[str] = []
        if not pkg_ok:
            missing.append("paddleocr Python package")
        if not weights_ok:
            missing.append(f"local {self._pinned_version} weights directory")
        return (
            f"PaddleOCR {self._pinned_version} NOT_INSTALLED: missing "
            + " and ".join(missing)
            + ". Runtime downloads are disabled (offline-only policy)."
        )

    def recognize(self, prepared: PreparedOcrInput) -> OcrResult:
        if not self.is_available():
            return OcrResult(
                status=OcrStatus.NOT_INSTALLED,
                raw_text="",
                lines=(),
                engine_id=self.engine_id,
                model_version="not_installed",
                preprocessing_id=prepared.preprocessing_id,
                warnings=(
                    self.availability_detail(),
                    "No online fallback or implicit weight download permitted.",
                ),
                elapsed_ms=0,
                offline=True,
                error_message=self.availability_detail(),
                accuracy_status="not_measured",
                measured_cer=None,
                measured_wer=None,
                provenance=prepared.metadata,
            )

        # Real local PP-OCRv5 inference wiring belongs to Phase 1/3 once weights are
        # licensed, checksum-verified, and benchmarked locally.
        return OcrResult(
            status=OcrStatus.UNSUPPORTED,
            raw_text="",
            lines=(),
            engine_id=self.engine_id,
            model_version=self._pinned_version,
            preprocessing_id=prepared.preprocessing_id,
            warnings=(
                "PaddleOCR adapter inference wiring awaits checksum-verified PP-OCRv5 weights benchmark.",
            ),
            elapsed_ms=0,
            offline=True,
            error_message="PP-OCRv5 local inference runner not yet enabled; no fake output returned.",
            accuracy_status="not_measured",
            measured_cer=None,
            measured_wer=None,
            provenance=prepared.metadata,
        )


def select_default_engine(paddle_model_dir: str | Path | None = None) -> OcrEngine:
    """Select the best locally installed offline engine, else NullFallbackEngine."""
    paddle = PaddleOcrEngine(model_dir=paddle_model_dir)
    if paddle.is_available():
        return paddle
    tesseract = TesseractOcrEngine()
    if tesseract.is_available():
        return tesseract
    return NullFallbackEngine()
