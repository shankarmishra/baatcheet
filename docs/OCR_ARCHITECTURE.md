# Baatcheet Offline OCR Intelligence Architecture

> Specification baseline: [Baatcheet_Offline_OCR_Intelligence_Complete_Engineering_Guide.pdf](file:///C:/Users/xshan/Desktop/Baatcheet/docs/v2_blueprints/Baatcheet_Offline_OCR_Intelligence_Complete_Engineering_Guide.pdf)
> Implementation slice: `src/baatcheet_ocr/` | Tests: `tests/test_baatcheet_ocr.py`

## 1. Non-Negotiable Rules (Zero-Cloud / Safety)

1. **Zero paid OCR APIs, zero hosted inference, zero cloud fallback, zero GPL/copyleft.**
2. **Offline-only invariant:** `OcrResult(offline=False)` raises `ValueError`. No implicit model downloads occur during inference.
3. **Immutable raw output:** `OcrResult.raw_text` is never overwritten by correction suggestions. Corrections live strictly in `OcrResult.suggestions` and require user review (`requires_user_review=True`).
4. **No silent corruption of sensitive fields:** `SafetyGuard` blocks any suggestion that modifies OTPs, phone numbers, Aadhaar/PAN-like IDs, currency amounts, dates, bank accounts, IFSC/UPI IDs, prompt-injection spans, or any numeric tokens.
5. **Prompt-injection boundary:** All extracted text is tagged `trust_boundary="UNTRUSTED_DATA"` and is never promoted to system/assistant instructions.
6. **Honest accuracy reporting:** When real OCR weights are not installed or benchmarked, results report `accuracy_status="not_measured"`, `measured_cer=None`, and `measured_wer=None`.

## 2. Local Environment & Tool Audit (2026-12-31)

| Component | Status | Version / Note |
|---|---|---|
| Python | Installed | `3.12.10` |
| OpenCV (`cv2`) | Installed | `5.1.0` (used by `ImageQualityAnalyzer`) |
| Pillow (`PIL`) | Installed | `11.3.0` (EXIF orientation + safe decoding) |
| NumPy | Installed | `2.5.2` |
| ONNX Runtime | Installed | `1.32.0` (target runtime for future exported models) |
| Tesseract OCR (`tesseract`) | **Missing** | `shutil.which("tesseract") == None` (`Apache-2.0`) |
| PaddleOCR (`paddleocr`) | **Missing** | `ModuleNotFoundError` (target `PP-OCRv5` weights absent) |

> No existing OCR modules were found in `src/` or `android/` during the audit; `src/baatcheet_ocr/` introduces a single clean vertical slice with zero duplication.

## 3. Module Architecture

```text
src/baatcheet_ocr/
├── __init__.py       # Public exports
├── contracts.py      # Immutable dataclasses, enums, OcrEngine ABC
├── quality.py        # ImageQualityAnalyzer (cv2 metrics + ORIGINAL-first planner)
├── script_router.py  # Unicode script detector/router (Devanagari/Latin/Tamil/Telugu/Mixed/Unknown)
├── safety.py         # Prompt-injection boundary & high-risk field/numeric guard
├── engines.py        # NullFallbackEngine, TesseractOcrEngine, PaddleOcrEngine
└── pipeline.py       # BaatcheetOcrPipeline end-to-end orchestrator
```

### Processing Flow

```text
OcrRequest (file-size + pixel-count limits)
  -> EXIF-normalised local decode + SHA-256 provenance
  -> ImageQualityAnalyzer.analyze()  (ALWAYS recommends ORIGINAL first)
  -> pre-engine script hint from requested_languages
  -> OcrEngine.recognize()  (honest UNSUPPORTED / NOT_INSTALLED when missing)
  -> ScriptRouter.route_lines()  (script_confidence != engine_confidence)
  -> SafetyGuard.scan_text()  (prompt injection + sensitive fields)
  -> SafetyGuard.filter_suggestions()  (block silent sensitive/numeric edits)
  -> Immutable OcrResult (offline=True, trust_boundary="UNTRUSTED_DATA")
```

## 4. Core Contracts

| Contract | Key Fields |
|---|---|
| `OcrRequest` | `image_path` \| `image_bytes`, `requested_languages`, `allow_preprocessing_variants`, `compare_engines`, `max_file_bytes` (25 MB), `max_pixels` (40 MP), `request_id` |
| `OcrLine` | `text`, `bounding_box`, `script`, `script_confidence`, `engine_confidence`, `calibrated_confidence` (`None` when uncalibrated), `reading_order`, `warnings` |
| `OcrRegion` | `region_id`, `lines`, `bounding_box`, `script`, `script_confidence`, `region_type`, `reading_order` |
| `OcrSuggestion` | `span`, `original_text`, `suggested_text`, `reason`, `requires_user_review` (forced `True`), `blocked`, `block_reason`, `source` |
| `OcrResult` | `status` (`ok`/`unsupported`/`not_installed`/`failed`/`rejected_input`), `raw_text`, `lines`, `regions`, `suggestions`, `engine_id`, `model_version`, `preprocessing_id`, `warnings`, `elapsed_ms`, `offline=True`, `accuracy_status="not_measured"`, `measured_cer=None`, `measured_wer=None`, `quality_report`, `script_routing`, `safety_report`, `trust_boundary="UNTRUSTED_DATA"`, `provenance` |
| `OcrEngine` (ABC) | `engine_id`, `model_version`, `license_id`, `supported_languages`, `is_available()`, `availability_detail()`, `recognize(prepared)` |

## 5. Image Quality & Preprocessing Policy

- `ImageQualityAnalyzer` measures resolution, Laplacian blur variance, mean brightness/exposure, contrast standard deviation, dark/bright clipping ratios, and skew angle hint (`minAreaRect`).
- `recommended_variants` **always starts with `PreprocessingVariant.ORIGINAL`**.
- Targeted variants (`ILLUMINATION_NORM`, `CLAHE_CONTRAST`, `DESKEW`, `UPSCALE_2X`) are only suggested when corresponding metrics cross thresholds; destructive denoising/thresholding is never applied blindly.

## 6. Script Routing Policy

- Unicode block classification covers:
  - **Devanagari** (`hi`, `mr`, `mai`)
  - **Latin** (`en`, plus Romanized `hinglish` hint detection)
  - **Tamil** (`ta`)
  - **Telugu** (`te`)
  - **Mixed** (multiple scripts each above secondary threshold)
  - **Unknown** (digits/punctuation only or unsupported script)
- `script_confidence` is tracked strictly separately from OCR `engine_confidence` and `calibrated_confidence`.

## 7. Next Steps: Local Engine Benchmark Plan

1. **Install local baseline engines (offline, non-GPL):**
   - **Tesseract OCR (`Apache-2.0`)** with `hin`, `eng`, `tam`, `tel` traineddata.
   - **PaddleOCR `PP-OCRv5`** (verify exact code, weight, and dataset licences + SHA-256 checksums before placing weights under `models/ocr/`, excluded from Git).
2. **Build licensed evaluation benchmark** (`data/ocr/evaluation/`) split cleanly into `train`, `validation`, and `test_locked` (zero document leakage across splits).
3. **Run reproducible comparison:** `PP-OCRv5` Devanagari/Tamil/Telugu/Latin vs `Tesseract hin+eng+tam+tel` across clean scans, screenshots, low-light, blur, skew, and mixed Hinglish.
4. **Report real metrics:** CER, WER, exact-line match, latency p50/p90/p95, peak RAM, model size, and failure slices in `reports/OCR_BASELINE_REPORT.md` — never a single headline percentage.
5. **Android integration:** Mirror these exact contracts in Kotlin (`android/ocr/`) backed by ONNX Runtime Mobile / LiteRT after export parity passes.
