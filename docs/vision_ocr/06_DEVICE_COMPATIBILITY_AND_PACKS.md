# Baatcheet Vision Engine v2 — Device Compatibility Matrix & Model Packs

**Policy:** Offline-first, explicit user-controlled downloads, zero silent multi-GB downloads, LRU memory-budgeted model cache (`ModelMemoryManager.kt`). Never load all models into RAM simultaneously.

> **Honesty Note:** Execution provider availability and actual operator placement (`XNNPACK`, Qualcomm `QNN`, `LiteRT`) MUST be probed at runtime on real hardware via `DeviceCapabilityProfile.kt`. This document distinguishes **JVM/desktop-verified contracts** from **pending real-device Android profiling**.

---

## 1. Explicit Downloadable Model Packs (Verified SHA-256 & Licenses)

| Pack ID | Contents | Disk Size | License | Commercial OK | Default Install |
| --- | --- | ---: | --- | :---: | --- |
| `core_scanner` | `docquadnet256.ort` (MobileNetV3 corner/mask) | **12.78 MB** (`13,404,952 B`) | Apache-2.0 / Check upstream | Pending upstream doc verify | Bundled / First-run |
| `core_fast_ocr_v5` | `ppocrv5_mobile_det.onnx` + `devanagari_ppocrv5_mobile_rec.onnx` + `en_ppocrv5_mobile_rec.onnx` + dicts | **19.63 MB** (`20,591,617 B`) | Apache-2.0 | Yes | Bundled / First-run |
| `exp_det_v6_tiny` | `PP-OCRv6_tiny_det_onnx/inference.onnx` (`PPLCNetV4 + RepLKFPN`) | **1.70 MB** (`1,780,590 B`) | Apache-2.0 | Yes | Experimental (A/B gated) |
| `opt_layout_v4` | `PP-DocLayoutV4_onnx/inference.onnx` (quad boxes + reading order) | **130.50 MB** (`136,832,715 B`) | Apache-2.0 | Yes | Optional download (Wi-Fi) |
| `opt_deep_ocr_vl18` | `PaddleOCR-VL-1.8-GGUF.gguf` + `mmproj.gguf` (BF16 desktop; quantized mobile TBD) | **1,733.34 MB** (`1.69 GB` BF16) | Apache-2.0 | Yes | Optional / Desktop-Companion |
| `opt_vision_qa_qwen3vl2b` | `Qwen/Qwen3-VL-2B-Instruct-GGUF` (separate Vision Assistant, NOT verbatim OCR) | Quantized TBD | Apache-2.0 | Yes | Optional future pack |

### Verified SHA-256 Checksums (Local Disk)
- `docquadnet256.ort`: `aaef348eb81709d26f7e8974401795b141d70ba88bc69792c779fbae102eadaa`
- `ppocrv5_mobile_det.onnx`: `a431985659dc921974177a95adcfbb90fd9e51989a5e04d70d0b75f597b6e61d`
- `devanagari_ppocrv5_mobile_rec.onnx`: `cb789212ce96c69d3e74728ae4309d179281d68cb3945d0616b67cafab41c986`
- `en_ppocrv5_mobile_rec.onnx`: `b5f833dfc5d0eb71da397b4efa06ebeee9b431b690a47d6af40d77d8eabc557f`
- `PP-OCRv6_tiny_det_onnx/inference.onnx`: `193bab7a04fca699a6c82e6abb5b81bdb28177f0abd4062552b04908dafb19f8`
- `PaddleOCR-VL-1.8-GGUF.gguf`: `01583c92c074f87c87b6b79f40097848fdc79c752eb312dd77dfed4af61414ac`
- `PaddleOCR-VL-1.8-GGUF-mmproj.gguf`: `7562bdda11508e21e988791409a01b2e65a7e7dd97d8ecd5baec475ec76ab567`

> **Rejected Weights:** `Chandra OCR 2` (`datalab-to/chandra-ocr-2`) — Modified OpenRAIL-M license (anti-competition + revenue cap). `PP-OCRv6_small_rec_onnx` — no Devanagari/Hindi coverage.

---

## 2. Target Device Compatibility Matrix (Starting Policies)

| Device Category | Representative Hardware | `DeviceCapabilityProfile` Tier | Recommended Packs | Execution Backend Candidate | Memory Budget Policy | Real-Device Verification Status |
| --- | --- | --- | --- | --- | --- | --- |
| **Samsung Flagship** | Galaxy S24/S25 Ultra (Snapdragon 8 Gen 3 / 8 Elite, 12 GB+ RAM) | `FLAGSHIP` | `core_scanner` + `core_fast_ocr_v5` + optional `opt_layout_v4` + quantized `deep_ocr` | ONNX Runtime CPU/`XNNPACK`; optional Qualcomm `QNN` EP (probed, not assumed) | High cap; auto-evict under thermal throttling or `<20%` battery | Pending real device |
| **Samsung Mid-Range** | Galaxy A54/A55/A56 (Exynos 1380–1580, 6–8 GB RAM) | `MID_RANGE` | `core_scanner` + `core_fast_ocr_v5` + optional `opt_layout_v4` | ONNX Runtime CPU/`XNNPACK` (no `NNAPI` dependency) | Moderate cap; on-demand deep read only | Pending real device |
| **Snapdragon Mid/Upper** | SD 7 Gen 3 / 7s Gen 2 (6–8 GB RAM) | `MID_RANGE` | `core_scanner` + `core_fast_ocr_v5` | ONNX Runtime CPU/`XNNPACK` (probe `QNN` EP per build) | Moderate cap; sequential queue | Pending real device |
| **MediaTek Dimensity / Helio** | Dimensity 7050–9300 / Helio G99 (4–8 GB RAM) | `ENTRY` / `MID_RANGE` | `core_scanner` + `core_fast_ocr_v5` (or `exp_det_v6_tiny` if A/B passes) | ONNX Runtime CPU/`XNNPACK` | Strict cap; unload detector/rec when idle | Pending real device |
| **Exynos Mid/Flagship** | Exynos 1280–2400 (6–12 GB RAM) | `MID_RANGE` / `FLAGSHIP` | `core_scanner` + `core_fast_ocr_v5` | ONNX Runtime CPU/`XNNPACK` | Thermal-aware throttling | Pending real device |
| **Budget Android** | 3–4 GB RAM, older ARMv8 | `ENTRY` | `core_scanner` + `exp_det_v6_tiny` (if promoted) + `core_fast_ocr_v5` recs | ONNX Runtime CPU (`2–4` threads) | Strict sequential; **never** auto-load VLM | Pending real device |
| **Existing Test Phone (`Infinix X693`)** | MediaTek Helio G85/G88 class (4–6 GB RAM) | `ENTRY` / `MID_RANGE` (probed) | `core_scanner` + `core_fast_ocr_v5` | ONNX Runtime CPU/`XNNPACK` | Strict LRU cap; Kotlin SDK foundation JVM-tested | **Kotlin unit tests PASS; on-device ONNX timing pending** |
| **Desktop / Local Companion** | Windows 11 AMD64, 12 threads, 15.3 GB RAM, no CUDA | `DESKTOP_CPU` | All packs incl. `opt_deep_ocr_vl18` (`llama-server :8118`) | ONNX Runtime CPU + `llama.cpp b13880` CPU | ~`1.7 GB` RAM free while BF16 `VL-1.8` resident | **LIVE VERIFIED (`E2E + 24-doc suite`)** |

---

## 3. Model Lifecycle & User Controls
1. **No Silent Downloads:** Every optional pack (`>25 MB`) requires an explicit user action, free-storage check (`pack_size * 2.2` headroom), SHA-256 verification before atomic activation, and a resumable progress UI.
2. **One-Tap Pack Deletion:** Users can delete optional packs at any time from Settings → Vision Packs without losing saved `DocumentGraph` records or user-corrected fields.
3. **Thermal & Battery Safety:** If Android reports severe thermal status or low battery without charging, `DeviceCapabilityProfile` temporarily downgrades execution to `fast` OCR only and skips automatic deep VLM escalation.
4. **No `NNAPI` Dependency:** New Vision Engine v2 architecture strictly targets `ONNX Runtime Android` + `XNNPACK`, with optional runtime-probed `QNN` / `LiteRT CompiledModel` backends.
