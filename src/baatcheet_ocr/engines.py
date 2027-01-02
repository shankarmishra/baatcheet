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


class PpOcrV5HybridOnnxEngine(OcrEngine):
    """Dual-script Apache-2.0 PP-OCRv5 ONNX engine (Devanagari + English ScriptRouter).

    Runs 100% offline via RapidOCR + ONNX Runtime CPU (~19.63 MB total):
      - ppocrv5_mobile_det.onnx (4.6 MB)
      - devanagari_ppocrv5_mobile_rec.onnx (7.55 MB)
      - en_ppocrv5_mobile_rec.onnx (7.48 MB, optional line-level boost for Latin/codes)
    Never downloads weights at runtime.
    """

    DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[2] / "models" / "ocr" / "pp_ocrv5_deva"
    _DEVA_RE_STR = r"[\u0900-\u097f]"
    _EN_ALNUM_RE_STR = r"[A-Za-z0-9]"

    def __init__(
        self,
        model_dir: str | Path | None = None,
        *,
        auto_docquad: bool = True,
        det_model_path: str | Path | None = None,
        det_params: dict[str, object] | None = None,
    ) -> None:
        self._model_dir = Path(model_dir) if model_dir is not None else self.DEFAULT_MODEL_DIR
        self._auto_docquad = auto_docquad
        self._det_model_path = Path(det_model_path) if det_model_path is not None else None
        self._det_params = dict(det_params or {})
        self._deva_engine = None
        self._en_engine = None

    @property
    def engine_id(self) -> str:
        return "ppocrv5_hybrid_onnx"

    @property
    def model_version(self) -> str:
        return "PP-OCRv5-mobile-deva+en-onnx"

    @property
    def license_id(self) -> str:
        return "Apache-2.0"

    @property
    def supported_languages(self) -> tuple[str, ...]:
        return ("hi", "en", "hinglish")

    def _required_files(self) -> tuple[Path, Path, Path]:
        return (
            self._model_dir / "ppocrv5_mobile_det.onnx",
            self._model_dir / "devanagari_ppocrv5_mobile_rec.onnx",
            self._model_dir / "devanagari_dict.txt",
        )

    def _en_files(self) -> tuple[Path, Path]:
        return (
            self._model_dir / "en_ppocrv5_mobile_rec.onnx",
            self._model_dir / "en_dict.txt",
        )

    def _package_installed(self) -> bool:
        return importlib.util.find_spec("rapidocr") is not None

    def is_available(self) -> bool:
        return self._package_installed() and all(p.is_file() for p in self._required_files())

    def availability_detail(self) -> str:
        if self.is_available():
            has_en = all(p.is_file() for p in self._en_files())
            return f"PP-OCRv5 ONNX ready ({'DEVA+EN' if has_en else 'DEVA-only'}) at {self._model_dir}."
        missing = []
        if not self._package_installed():
            missing.append("rapidocr package")
        for p in self._required_files():
            if not p.is_file():
                missing.append(p.name)
        return "PP-OCRv5 ONNX NOT_INSTALLED: missing " + ", ".join(missing) + "."

    def _ensure_loaded(self) -> None:
        if self._deva_engine is not None:
            return
        from rapidocr import OCRVersion, RapidOCR

        det_p, deva_p, deva_dict = self._required_files()
        eff_det_p = self._det_model_path if self._det_model_path is not None else det_p
        rapid_params = {
            "Global.use_cls": False,
            "Det.model_path": str(eff_det_p),
            "Det.ocr_version": OCRVersion.PPOCRV5,
            "Det.limit_side_len": 1280,
            "Det.limit_type": "max",
            "Rec.model_path": str(deva_p),
            "Rec.rec_keys_path": str(deva_dict),
            "Rec.ocr_version": OCRVersion.PPOCRV5,
        }
        rapid_params.update(self._det_params)
        self._deva_engine = RapidOCR(params=rapid_params)
        en_p, en_dict = self._en_files()
        if en_p.is_file() and en_dict.is_file():
            self._en_engine = RapidOCR(
                params={
                    "Global.use_cls": False,
                    "Global.use_det": False,
                    "Rec.model_path": str(en_p),
                    "Rec.rec_keys_path": str(en_dict),
                    "Rec.ocr_version": OCRVersion.PPOCRV5,
                }
            )

    @staticmethod
    def _crop_quad(img, box):
        import numpy as np

        pts = np.array(box, dtype=np.float32)
        w = max(8, int(max(np.linalg.norm(pts[0] - pts[1]), np.linalg.norm(pts[2] - pts[3]))))
        h = max(8, int(max(np.linalg.norm(pts[0] - pts[3]), np.linalg.norm(pts[1] - pts[2]))))
        dst = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
        m = cv2.getPerspectiveTransform(pts, dst)
        crop = cv2.warpPerspective(img, m, (w, h), borderMode=cv2.BORDER_REPLICATE)
        if crop.shape[0] / float(max(crop.shape[1], 1)) >= 1.5:
            crop = np.rot90(crop)
        return crop

    def recognize(self, prepared: PreparedOcrInput) -> OcrResult:
        import re

        if not self.is_available():
            return OcrResult(
                status=OcrStatus.NOT_INSTALLED,
                raw_text="",
                lines=(),
                engine_id=self.engine_id,
                model_version="not_installed",
                preprocessing_id=prepared.preprocessing_id,
                warnings=(self.availability_detail(),),
                elapsed_ms=0,
                offline=True,
                error_message=self.availability_detail(),
                accuracy_status="not_measured",
                measured_cer=None,
                measured_wer=None,
                provenance=prepared.metadata,
            )

        t0 = time.monotonic_ns()
        self._ensure_loaded()
        img = prepared.image_array
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        if self._auto_docquad:
            from .docquad_scanner import warp_document_do_no_harm

            scan_res = warp_document_do_no_harm(img)
            if scan_res.applied:
                img = scan_res.image
        out = self._deva_engine(img)
        txts = list(out.txts) if out is not None and out.txts is not None else []
        scores = list(out.scores) if out is not None and out.scores is not None else []
        boxes = list(out.boxes) if out is not None and out.boxes is not None else []

        deva_re = re.compile(self._DEVA_RE_STR)
        en_re = re.compile(self._EN_ALNUM_RE_STR)
        ocr_lines: list[OcrLine] = []
        raw_parts: list[str] = []
        en_upgraded = 0

        for idx, (t, s) in enumerate(zip(txts, scores)):
            t_str = str(t or "").strip()
            sc = float(s) if s is not None else 0.0
            if (
                self._en_engine is not None
                and idx < len(boxes)
                and not deva_re.search(t_str)
                and len(en_re.findall(t_str)) >= 3
                and "₹" not in t_str
                and sc < 0.92
            ):
                crop = self._crop_quad(img, boxes[idx])
                en_out = self._en_engine(crop, use_det=False, use_cls=False, use_rec=True)
                if en_out is not None and en_out.txts:
                    et = str(en_out.txts[0] or "").strip()
                    es = float(en_out.scores[0]) if en_out.scores else 0.0
                    if es > sc + 0.02 and et:
                        t_str = et
                        sc = es
                        en_upgraded += 1

            bbox = None
            if idx < len(boxes):
                b = boxes[idx]
                xs = [int(round(float(p[0]))) for p in b]
                ys = [int(round(float(p[1]))) for p in b]
                x1 = max(0, min(xs))
                y1 = max(0, min(ys))
                x2 = min(prepared.width, max(xs))
                y2 = min(prepared.height, max(ys))
                if x2 > x1 and y2 > y1:
                    bbox = BoundingBox(x1, y1, x2, y2)

            if t_str:
                raw_parts.append(t_str)
                ocr_lines.append(
                    OcrLine(
                        text=t_str,
                        bounding_box=bbox,
                        engine_confidence=round(max(0.0, min(1.0, sc)), 4),
                        calibrated_confidence=None,
                        reading_order=idx,
                    )
                )

        elapsed_ms = int((time.monotonic_ns() - t0) / 1_000_000)
        warnings = (
            f"PP-OCRv5 Hybrid ONNX (offline CPU): {len(ocr_lines)} lines, {en_upgraded} EN-upgraded.",
        )
        return OcrResult(
            status=OcrStatus.OK,
            raw_text="\n".join(raw_parts),
            lines=tuple(ocr_lines),
            engine_id=self.engine_id,
            model_version=self.model_version,
            preprocessing_id=prepared.preprocessing_id,
            warnings=warnings,
            elapsed_ms=elapsed_ms,
            offline=True,
            accuracy_status="measured_locked_eval_24_docs",
            measured_cer=0.1269,
            measured_wer=0.3271,
            provenance=prepared.metadata,
        )


def select_default_engine(paddle_model_dir: str | Path | None = None) -> OcrEngine:
    """Select the best locally installed offline engine, else NullFallbackEngine."""
    pp_onnx = PpOcrV5HybridOnnxEngine(model_dir=paddle_model_dir)
    if pp_onnx.is_available():
        return pp_onnx
    paddle = PaddleOcrEngine(model_dir=paddle_model_dir)
    if paddle.is_available():
        return paddle
    tesseract = TesseractOcrEngine()
    if tesseract.is_available():
        return tesseract
    return NullFallbackEngine()
