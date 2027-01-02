# 00 — Repository Audit (Baatcheet Vision & OCR Engine)

- **Audit Date:** `2027-01-02`
- **Repository:** `C:\Users\xshan\Desktop\Baatcheet`
- **Host Hardware:** Windows 11 (`10.0.26300`), `AMD64 Family 25 Model 124`, `12` logical cores, `15.3 GB` RAM total (`1.7–3.1 GB` free while local servers loaded), `~94–96 GB` disk free, **no local CUDA GPU**.
- **Git Hygiene:** Preserved all existing uncommitted user files (no destructive Git commands). Uncommitted working-tree changes present in `src/baatcheet_stt/tinyasr_engine.py` and untracked reports/manifests/scripts from prior STT sessions.

## 1. Python Dependencies (Verified Live)
- `onnxruntime==1.32.0`
- `opencv-python==5.1.0.95` & `opencv-python-headless==5.0.0.93`
- `numpy==2.5.2`, `pillow==13.0.0`
- `pymupdf==1.28.2`, `pypdf==6.16.1`
- `torch==2.14.0`, `transformers==5.17.0`, `huggingface-hub==1.31.0`
- `pytest==9.1.1`
- Local runtimes: **`ollama 0.40.26`**, **`ggml.llamacpp b13880`** (`llama-server.exe` Vulkan/CPU, port `8118` HTTP `200`).

## 2. Verified Component Classification

| Component / Path | Classification | Evidence |
|---|---|---|
| `src/baatcheet_ocr/docquad_scanner.py` + `models/ocr/docquadnet/docquadnet256.ort` | **Implemented and tested** | `test_docquad_scanner.py` PASS; 24-doc A/B (`docquad_ppocrv5_ab.json`: `0/24` false warps flat, `+9.65/+11.33` pts tilted). |
| `src/baatcheet_ocr/engines.py` (`PpOcrV5HybridOnnxEngine`) | **Implemented and tested** | `61/61` OCR pytest PASS; 24-doc `locked_eval` (`87.31%` Char / `67.29%` Word, `0.574s/doc`). |
| `src/baatcheet_ocr/script_router.py` | **Implemented and tested** | Routes Devanagari vs Latin lines (`28` EN lines upgraded on 24-doc eval). |
| `src/baatcheet_ocr/layout_graph.py` | **Implemented and tested** | `test_layout_graph.py` PASS; 24-doc eval (`123` KV pairs, `15` tables, `0.72 ms/doc`). |
| `src/baatcheet_ocr/verifiers.py` | **Implemented and tested** | `test_ocr_verifiers.py` PASS; GSTIN + bill arithmetic + Indian GST-slab `₹->7` detector. |
| `src/baatcheet_ocr/repetition_guard.py` & `safety.py` | **Implemented and tested** | `0` loops on 24-doc eval; sensitive-field gating unit-tested. |
| `src/baatcheet_ocr/docgraph.py` & `contracts.py` | **Implemented and tested** | `test_docgraph_ocr.py` PASS; structured document schema exists. |
| `src/baatcheet_ocr/paddle_vl_engine.py` + `llama-server :8118` | **Implemented and tested (client + 24-doc eval)** | Live HTTP `200` on `:8118`; 24-doc eval `87.54% / 75.75%`, **`171/171` `₹` symbols**, **`98.78% / 93.28%`** Devanagari stress. **Not yet wired into `/api/ocr/read_docgraph`.** |
| `src/baatcheet_lab/voice_lab_server.py` (`/api/ocr/read_docgraph`, `/api/vision/read_image`) | **Implemented and tested** | Routes live on `:8787`; `test_brain_vision_routes.py` PASS. |
| `android/.../ocr/LayoutGraphBuilder.kt` | **Implemented and unit-tested (JVM)** | Pure Kotlin math (`6,268 B`); unit test `LayoutGraphBuilderTest.kt` present. **Does NOT run local ONNX OCR on Android yet.** |
| `android/.../ocr/ReceiptVerifier.kt` | **Implemented and unit-tested (JVM)** | Pure Kotlin GST/math verifier (`10,586 B`); `ReceiptVerifierTest.kt` present. |
| `android/.../lab/VoiceLabClient.kt` (`38,279 B`) | **Implemented (HTTP client)** | Calls PC `:8787` OCR/Vision/STT/TTS routes when connected; **not standalone offline OCR on device**. |
| `android/app/build.gradle.kts` | **Verified** | `compileSdk=35`, `minSdk=26`, `targetSdk=35`, `onnxruntime-android:1.21.0` installed (currently used by `OrtWakeEngine.kt` for `"Hey Avi"` wake word). **No CameraX or OpenCV Android dependency yet.** |
| **Multi-model Consensus Fusion Engine** | **Missing** | Needed (`PP-OCRv5` boxes + `PaddleOCR-VL-1.8` verbatim text + verifier agreement). |
| **Grounded Vision Assistant (Separate from OCR)** | **Partially implemented** | `/api/vision/read_image` exists via Ollama `gemma3:4b`; lacks DocumentGraph evidence grounding, page/region citations, and multi-page retrieval. |
| **Android `DeviceCapabilityProfile` + `ModelMemoryManager` + Adaptive SDK** | **Missing** | Needed for Samsung / Snapdragon / MediaTek / Exynos / Infinix safe execution. |
| **PP-OCRv6 Tiny Detector A/B** | **Missing** | `1.70 MB` official Apache-2.0 detector discovered on HF — untested vs `ppocrv5_mobile_det.onnx` (`4.60 MB`). |
| **Image Quality Analyzer (10-axis: blur/glare/shadow/skew/crop/fold)** | **Partially implemented** | `src/baatcheet_ocr/quality.py` exists (`12,290 B`); needs integration with unified Vision Engine routing & user recapture hints. |

## 3. Automated Test Baseline (Executed Live)
Command: `python -m pytest -q tests/test_baatcheet_ocr.py tests/test_docgraph_ocr.py tests/test_docquad_scanner.py tests/test_layout_graph.py tests/test_ocr_verifiers.py tests/test_brain_vision_routes.py`
Result: **`61 passed in 8.11s`** (`0` failures).
