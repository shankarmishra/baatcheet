# Baatcheet On-Device OCR Master Architecture (`Infinix X693`, `5.7 GB` RAM, Zero Cloud)

> **Grounded Engineering Blueprint** — built from published 2025–2026 benchmarks, Samsung Galaxy AI on-device design principles, `BrahmAI` 522-commit lessons (*"Vision does the understanding; OCR does the precision"*), and our own real `locked_eval` measurements.
> **Budget:** `₹0` · **Privacy:** `100%` Offline (`offline=True`, `UNTRUSTED_DATA`) · **Licenses:** Strictly permissive (`Apache-2.0` / `MIT` / `CC-BY-4.0` / 100% Private).

---

## 1. Hardware Envelope (`Infinix X693`)
- **OS / ABI:** Android `11` (API `30`), `arm64-v8a`
- **RAM:** **`5,767 MB`** total (target app steady-state budget `<= 1.2 GB` to leave `>2.5 GB` OS headroom)
- **Accelerator:** Mid-range ARM CPU + modest GPU (NO flagship Snapdragon/Exynos NPU delivering 40+ TOPS)
- **Consequence:** A `0.9B` VLM **cannot** stay resident permanently in RAM alongside Wake + STT + TTS + Brain without causing freezes/OOMs. Therefore, we adopt Samsung's **specialized multi-tier lazy-load architecture**.

---

## 2. Verified On-Device Model Stack

| Stage | Model | License | Disk Size | Phone RAM | Latency (`arm64-v8a`) | Loading Policy |
|---|---|---|---:|---:|---:|---|
| **1. Flatten / Scan** | `DocQuadNet-256` (`.ort`) + OpenCV guards | Verify before bundling | `12.78 MB` | `~35 MB` | `~30–80 ms` CPU | Always-ready / fast load |
| **1b. Region Select** *(optional)* | `MobileSAM` ONNX (Enc + Dec) | `Apache-2.0` | `~40–50 MB` | Lazy | Enc `300–700 ms` · Dec `12 ms`/tap | **Lazy** (only on tap-select) |
| **2. Fast Core OCR** | `PP-OCRv5` ONNX (`det` + `deva` + `en`) | `Apache-2.0` | **`19.63 MB`** | **`~70–120 MB`** | **`150–350 ms` CPU** (`50–110 ms` NNAPI) | **Always-Ready Core** |
| **2b. Extra Scripts** *(optional)* | `PP-OCRv5` script rec packs (TA/TE/BN/AR…) | `Apache-2.0` | `~7.5 MB`/script | `~30 MB` | `15–30 ms`/line | Lazy swap by `ScriptRouter` |
| **3. Deep Reader** *(PC/server or lazy-only)* | `PaddleOCR-VL-1.6` (`0.9B`, `109` langs, official GGUF) | `Apache-2.0` | `892.42 MB` + `840.92 MB mmproj` (`1.69 GB` verified!) | `~2.1 GB` *(too heavy for always-on phone!)* | On-demand complex tables / handwriting / 109 langs |
| **4. Verifiers & Safety** | `verifiers.py` / `ReceiptVerifier.kt` + `SafetyGuard` | Private | `<1 MB` | `<5 MB` | `<5 ms` | Always-on |
| **5. Voice Readout** | `Indic-Tiny` HI ONNX (`indic_hi_male`) | `CC-BY-4.0` | `86.8 MB` | `~160 MB` | `~180 ms`/line | Always-ready / side-load |

### Rejected Components (Do Not Ship)
- `EasyOCR` — weak Devanagari conjuncts/thermal bills; policy excluded.
- `EdgeSAM` — `NTU S-Lab License 1.0` (commercial restriction).
- `Surya` — `GPL v3` copyleft.
- `Bodhan Indic-OCR` — gated + `Indic Open Model License v1.0` (copyleft / no-SaaS clause).
- `Sarvam Vision 2.1` — proprietary API-only (no open weights).
- `BharatSceneText` (`CC-BY-SA-4.0`) & `hari31416/hindi-english-line-ocr` (NC + SA) — excluded by license audit.

---

## 3. Real-World Steady-State RAM Budget
- `Wake (hey_avi_v1.onnx)`: `~8 MB`
- `STT (IndicConformer int8)`: `~240 MB`
- `TTS (Indic-Tiny HI)`: `~160 MB`
- `Brain (Qwen2.5-0.5B Q4_K_M)`: `~520 MB`
- `OCR Fast Core (DocQuadNet + PP-OCRv5)`: `~120–155 MB`
- **Total Steady-State:** **`~1.05–1.10 GB`** *(fits cleanly inside `5,767 MB` RAM!)*
- When user explicitly triggers **Tier 3 Deep Read (`PaddleOCR-VL-1.6`)**: temporarily pause Brain/STT -> run VLM -> immediately free memory -> resume.

---

## 4. End-to-End Runtime Flow (`100%` Offline)
1. **Capture / Gallery Upload** (local bytes only; `25 MB` / `40 MP` limits; EXIF orientation fix).
2. **`DocQuadNet-256` + OpenCV** detects 4 corners -> perspective warp + deskew (`ORIGINAL`-first fallback if warp degrades).
3. **`PP-OCRv5` ONNX** runs in `~150–350 ms` -> emits exact `[0..1]` line polygons + verbatim text (`raw_text` immutable).
4. **`ReceiptVerifier` + `SafetyGuard` (`UNTRUSTED_DATA`)**:
   - Validates 15-char `GSTIN`, `DD/MM/YYYY`, `Bill No`, `Subtotal + CGST + SGST == Total`.
   - Applies Indian GST slab sanity (`2.5% / 6% / 9% / 14%`) to flag `₹ → 7/2` leading-digit errors (**requires user review**; never mutates `raw_text` silently).
   - Prompt-injection detector blocks malicious instructions inside photographed text.
5. **On-Demand Escalation:** Only if user taps **Deep Read** (or line confidence is low / complex multi-column table / handwriting / unknown script) -> run `PaddleOCR-VL-1.6` on the **real flattened image** using `PP-OCRv5` boxes as positional hints.
6. **Voice Readout:** Speak concise verified summary via `indic_hi_male` (`100%/100%` round-trip, `0%` clip).

---

## 5. Private On-Device -> Retrain Flywheel (How Mistakes Get Fixed)
1. **Opt-In Local Corrections:** User edits wrong text in app -> saved locally to `data/ocr_corrections_private/` (gitignored; OTP/Aadhaar/Bank maskable).
2. **Error Bucketing:** Tag failures into `rupee_to_digit`, `devanagari_conjunct`, `look_alike_pair`, `mixed_alnum_code`, `layout_table`, `handwriting`.
3. **Anti-Forgetting Training Mix:** `30%` oversampled real user corrections + `70%` replay (`data/ocr_private_v1` `25,352` crops + `visionbhai/language` `Apache-2.0` + `ai4bharat/indicdlp` `MIT`).
   - **`locked_eval` (`120` unseen docs) + `sarvamai/indic-ocr-bench` (22 Indian langs) are strictly excluded from training.**
4. **Fine-Tune on Kaggle `GPU T4 x2` (`₹0`):**
   - Fast engine: `notebooks/ocr/baatcheet_ppocrv5_deva_finetune_kaggle.ipynb` -> `paddle2onnx` -> `~7.6 MB` ONNX drop-in.
   - Deep engine: `PaddleOCR-VL-1.6` (`0.9B`) LoRA (assistant-only masked loss) -> official GGUF (`892.42 MB` + `840.92 MB mmproj` verified on HF; custom `Q4_K_M` requant needed before phone side-load).
5. **Promote / Revert Gate (`v2 Guide §20`):** Promote ONLY if overall `CharAcc`, `WordAcc`, and target bug slice improve with **zero regression** across other categories/languages; verify SHA-256 before shipping to device.
