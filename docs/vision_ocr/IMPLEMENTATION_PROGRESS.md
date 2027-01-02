# Baatcheet Vision & OCR Engine — Implementation Progress

Last Updated: `2027-01-02`
Hardware Tested (Desktop CPU): Windows 11 AMD64, 12 logical cores, `15.3 GB` RAM (~`1.7 GB` free with BF16 `llama-server :8118` resident), `94.6 GB` disk free, no local CUDA GPU.

| Stage | Title | Status | Verified Artifact / Evidence |
|---|---|---|---|
| **STAGE 0** | Complete Repository Audit | **DONE** | `00_REPOSITORY_AUDIT.md`, `01_EXISTING_MODEL_INVENTORY.md`, `02_EXISTING_BENCHMARKS.md` (exact SHA-256 + ORT tensors verified) |
| **STAGE 1** | Open-Source Model & License Research | **DONE** | `03_OPEN_SOURCE_MODEL_RESEARCH.md`, `04_MODEL_COMPARISON_MATRIX.md`, `05_MODEL_SELECTION_DECISIONS.md` (`Chandra OCR 2` OpenRAIL-M rejected; `PP-OCRv6` Rec lacks Devanagari; `PaddleOCR-VL-1.8`, `PP-OCRv6_tiny_det`, `PP-DocLayoutV4` Apache-2.0 verified) |
| **STAGE 2** | Reproducible Baseline & Fair Benchmarks | **DONE** | `scripts/eval/benchmark_vision_v2_suite.py` + `reports/vision_v2_full24_benchmark.json`: raw + layout-normalized scores across identical 24 `locked_eval` docs (`PaddleOCR-VL-1.8`: **`89.85% / 82.93%`**, **`171/171` `₹`**, **`8/8` GSTIN**, **`8/8` Math**) |
| **STAGE 3** | Dataset Audit & PP-OCRv6 Tiny Det A/B | **DONE** | `reports/ocr_dataset_audit_v2.json` (`0` leakage, `0` corrupt rows across `25,352` crops; flagged `3,415` unique train labels & low `र्व`/`क्त` counts) + `reports/ocr_ppocrv6_tiny_det_ab.json` (**`1.70 MB` vs `4.60 MB`, `+4.00 pts` Layout Word: `67.86% → 71.86%`!**) |
| **STAGE 4** | Fast OCR Upgrade & Model Registry | **DONE** | `src/baatcheet_ocr/model_registry.py` (SHA-256 verified incl. `ppocrv6-tiny-det` `193bab7a...`) + `engines.py` optional `det_model_path`/`det_params` override + live `GET /api/vision/registry` (`10` models) |
| **STAGE 5** | Deep Document Vision Integration | **DONE** | `paddle_vl_engine.py` live offline on `llama-server :8118` (`ggml.llamacpp b13880`, BF16 `1.69 GB`, `10.64s/doc` CPU) + intelligent escalation (`math_review`, `rupee_confusion_suspect`) wired in `vision_engine.py` |
| **STAGE 6** | DocumentGraph v2 & Multi-Model Fusion | **DONE** | `src/baatcheet_ocr/fusion.py` (provenance, candidates, Devanagari→Latin block, multi-space table split, wide-row guard zero-`₹`-duplication fix verified in `reports/vision_v2_fusion_fix_6doc_check.json`: **`kir_0001` `90.9%` Word / `95.8%` Char, `10/10` `₹`**) |
| **STAGE 7** | Verification & Grounded Vision Assistant | **DONE** | `vision_engine.py` rebuilds `kv_pairs` (real pixel bboxes), `tables_count`, and `verifiers` from fused lines while keeping `verbatim_ocr` & `verifiers_fast` untouched (`bc_lo_kir_0000.jpg`: `math_status: review → pass`). `vision_assistant.py` strictly sets `verbatim_ocr_mutated: False`. Live `POST /api/vision/v2` verified (`fast`: `1.34s`, `auto+Q`: `13.08s`) |
| **STAGE 8** | Android SDK Foundation (Device-Aware) | **PARTIAL (JVM PASS)** | `DeviceCapabilityProfile.kt`, `ModelMemoryManager.kt`, `DocumentGraphModels.kt`, `VisionSdkFoundationTest.kt` (`./gradlew :app:testStandardDebugUnitTest` PASS). **NOT YET COMPLETE:** Kotlin on-device ONNX OCR runtime (`DocQuadNet` + `PP-OCRv5/v6`), CameraX live overlay, and real `Infinix X693` timing |
| **STAGE 9** | Samsung & Multi-Device Optimization | **DOCS DONE** | `06_DEVICE_COMPATIBILITY_AND_PACKS.md` (Samsung flagship/mid, Snapdragon, MediaTek, Exynos, Budget, Infinix X693; explicit downloadable pack SHA-256s; no silent GB downloads; no `NNAPI` dependency). **Pending:** real device hardware profiling across manufacturers |
| **STAGE 10** | Acceptance Testing & Final Report | **DONE (Desktop)** | `68/68` OCR/Vision pytest PASS (`tests/test_vision_engine_v2.py` + 6 existing suites), `py_compile` PASS, live HTTP routes PASS, Gradle JVM test PASS |

---

## Verified 24-Doc `locked_eval` Benchmark Summary (`reports/vision_v2_full24_benchmark.json`)

| Engine / Config | Model Size | Raw Char / Word | Layout-Norm Char / Word | `₹` Recall | GSTIN Pass | Math Pass | Avg Latency (CPU) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `PP-OCRv5_mobile_det` + `PP-OCRv5` recs (baseline) | 19.63 MB | 83.92% / 62.94% | 86.19% / 67.86% | 76 / 171 | 7 / 8 | 4 / 8 | 1.09 s |
| `PP-OCRv6_tiny_det` (default) + `PP-OCRv5` recs | **16.73 MB** | 84.60% / 65.13% | 86.88% / 70.65% | 76 / 171 | 5 / 8 | 3 / 8 | **0.95 s** |
| **`PP-OCRv6_tiny_det` (`yml: 0.2/0.4/1.4`)** + `PP-OCRv5` recs | **16.73 MB** | **84.70% / 66.61%** | **87.00% / 71.86%** | **78 / 171** | **7 / 8** | **5 / 8** | 1.06 s |
| **`PaddleOCR-VL-1.8-GGUF` (`0.9B`, BF16, `:8118`)** | 1,733 MB | **87.52% / 75.75%** | **89.85% / 82.93%** | **171 / 171** | **8 / 8** | **8 / 8** | 10.64 s |

### Post-Fix Fusion Verification (`reports/vision_v2_fusion_fix_6doc_check.json`)
- Before fix (`\r\n|` split only): `kirana_gst_receipt` duplicated `₹` (`112/83`) due to multi-space wide `VL-1.8` table rows gluing onto single cells (`fused` dropped to `64.52%` Word).
- After fix (`\s{2,}` column split + `wide_row_mismatch` guard + `used_deep.discard`):
  - `bc_lo_kir_0001`: `61.8%` → **`90.9%` Word (`95.8%` Char)**, **`₹ 10/10`**, `gstin=pass`, `math=pass` (beats both `v6` `87.3%` and `VL-1.8` `89.1%`!).
  - `bc_lo_kir_0002`: `56.9%` → **`87.9%` Word (`95.4%` Char)**, **`₹ 11/11`**, `gstin=pass`, `math=pass`.
  - `bc_lo_kir_0004`: `63.5%` → **`86.5%` Word (`94.8%` Char)**, **`₹ 9/9`**, `gstin=pass`.
  - `bc_lo_kir_0005` / `dev_0000` / `dev_0003`: Zero `₹` duplication, safely keeps `v6` box geometry while `verbatim_ocr.deep_paddleocr_vl_18` preserves `83.3% / 92.2% / 90.5%` full-page reading (`10/10`, `6/6` `₹`).

## Known Limitations & Blockers (Honest Disclosure)
1. **No local CUDA GPU / no `kaggle.json`:** Blocks neural fine-tuning of `devanagari_ppocrv5_mobile_rec.onnx` (`25,352` crops prepared; `ft_v2` should add real-world scans and `र्व`/`क्त` conjuncts), `TinyASR HI` (`data/tinyasr_hi_ft_v2_scaled.zip`), and `Brain v9`.
2. **Android on-device inference not yet executed:** `DeviceCapabilityProfile`, `ModelMemoryManager`, and `DocumentGraphModels` are JVM unit-tested only; live Kotlin ONNX inference + CameraX overlay + real `Infinix X693` latency/thermal/RAM profiling remain pending.
3. **Single-space wide `VL-1.8` lines:** On `kir_0005` / `dev_0000` / `dev_0003`, `VL-1.8` emits single-space multi-column or paragraph lines that cannot align 1:1 with smaller fast cell boxes without word-level span alignment (future improvement in `fusion.py` v2).
4. **Optional packs not downloaded locally yet:** `PP-DocLayoutV4_onnx` (`130.50 MB`) and `Qwen3-VL-2B-Instruct-GGUF` (separate multimodal QA pack) are registered in `model_registry.py` as optional downloads only.
5. **Real-world benchmark gap:** `locked_eval` (`24` docs in this suite / `120` total) is synthetic/degraded; add legally permissive real Indian photographed receipts/handwriting before claiming production-wide generalization.
