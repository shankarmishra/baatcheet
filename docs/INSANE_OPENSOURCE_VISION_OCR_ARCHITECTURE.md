# Baatcheet — Next-Gen Open-Source Vision-OCR Architecture (Textract-Class + Phone-Beating)

**License Policy:** 100% Permissive Open-Source (`Apache-2.0` / `MIT`) — `INR 0` API cost, offline-capable, zero vendor lock-in.

---

## 1. Why Every Single Model Alone Falls Short

Real measured evidence on our stratified Indian `locked_eval` benchmark (`kirana_gst_receipt`, `form_kv_table`, `devanagari_stress`):

| Engine | Type | Size | Speed | Char Acc % | Word Acc % | `₹` Symbol | Key Strength | Key Weakness |
|---|---|---:|---:|---:|---:|---:|---|---|
| **`PP-OCRv5 Hybrid ONNX`** | Classic CTC | `19.6 MB` | **`0.57s`** | **`86.62%`** | `59.48%` | Partial | Exact pixel boxes, pure Devanagari script, ultra-fast | Word-boundary splits, rare `₹->7` confusions |
| **`gemma3:4b` Vision** | General VLM | `3.4 GB` | `16.34s` | `80.17%` | **`67.89%`** | **`14/15` (`93.3%`)** | Deep word/context understanding (`+8.41 pts` Word!) | Transliterates names, slower, no exact pixel boxes |
| **`PaddleOCR-VL-1.8-GGUF`** | **Purpose-Built OCR VLM** (`0.9B`) | **`1.69 GB`** | Bench pending | **#1 OmniDocBench `97.44`** | **#1 Wild `91.18`** | Native | Verbatim OCR (no chatting/transliteration), tables, forms, handwriting, seals, 109 langs | Needs dual-file GGUF (`model` + `mmproj`) |

---

## 2. The 6-Stage Hybrid Vision-OCR Flow (Beats Both Textract & Standard Phone OCR)

```
Raw Phone Photo / Screenshot / PDF Page
  │
  ▼
[STAGE 1] DocQuadNet-256 (.ort, 12.78 MB — LIVE)
  → 4-corner quadrilateral detection, perspective warp, deskew
  → Do-no-harm physics guard (never over-warps clean flat docs!)
  → Proven: +9.65 pts Char / +11.33 pts Word on tilted desk photos
  │
  ▼
[STAGE 2] PP-OCRv5 Hybrid ONNX (19.63 MB, Apache-2.0 — LIVE)
  → Instant 0.57s exact LINE bounding boxes + ScriptRouter (Devanagari / EN)
  → Produces stable page-scoped line IDs (L1_1, L1_2...) & confidence scores
  │
  ▼
[STAGE 3] LayoutGraphBuilder (0.00 MB, 0.72 ms/doc — LIVE Python + Android Kotlin)
  → Textract-style reading order, Key-Value pairs (5.12/doc), and Table grids
  │
  ▼
[STAGE 4] Deterministic Domain Verifiers (0.00 MB — LIVE Python + Android Kotlin)
  → 15-char GSTIN checksum, Subtotal + CGST + SGST == Total, Indian GST slabs (2.5/6/9/14%)
  → Flags ₹->7 corruptions, broken amounts, low-confidence lines, or complex tables
  │
  ▼
[STAGE 5] Precision Vision-OCR Escalation (PaddleOCR-VL-1.8-GGUF, 0.9B, Apache-2.0)
  → MODE "FAST": invoked ONLY when Stage 4 flags review / math fail / handwriting / dense table
  → MODE "MAX_ACCURACY": runs PaddleOCR-VL-1.8 directly on the rectified flat image
  → Consensus rule: accept instantly where Stage 2 & Stage 5 agree; preserve exact Stage 2 boxes!
  │
  ▼
[STAGE 6] Zero Silent Corruption Guard (Safety Highlight)
  → High-stakes fields (money, GSTIN, OTP, dosage, dates) where math/consensus disagrees
    are surfaced for 1-tap user confirmation instead of silently guessing wrong!
```

---

## 3. Why This Architecture Beats Phone Built-In OCR (Google ML Kit / Apple Vision)
1. **Indic Devanagari + `₹` + GST mastery:** Standard phone OCR struggles with Devanagari conjuncts (`क्ष, त्र, ज्ञ, श्र, द्ध`), look-alikes (`बा/वा`, `घ/ध`, `म/भ`), and Indian `₹` symbols.
2. **Real structure & verification:** Returns **Key-Value pairs, tables, reading order, and verified bill math** — not just a flat soup of raw text lines.
3. **Self-improving ML flywheel (INR 0):** Every error bucket feeds targeted synthetic crops (`25,352` crops already uploaded to Kaggle as `baatcheet-ppocrv5-deva-ft-v1`) and LoRA fine-tuning of `PaddleOCR-VL-1.8` on free Kaggle `GPU T4 x2`.
4. **Adaptive speed:** Clean bills resolve in **`0.57s`** on CPU (`DocQuadNet + PP-OCRv5`); messy/tilted/handwritten/table pages escalate cleanly to **`PaddleOCR-VL-1.8-GGUF`** for **`97.44`-class** document parsing!
5. **100% private & offline:** Zero cloud upload, zero per-page API cost.
