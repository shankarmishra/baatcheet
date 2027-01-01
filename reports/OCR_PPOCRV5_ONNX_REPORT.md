# Baatcheet — PP-OCRv5 Devanagari ONNX Real Locked-Eval Report

**Generated:** `2027-01-01T03:16:58.136938+00:00` · **Engine:** `PP-OCRv5 Devanagari ONNX (RapidOCR CPU, Apache-2.0)`
**Model Size:** **`12.15 MB`** (`det 4.6 MB` + `rec 7.55 MB`, `568` dict entries, **`Apache-2.0`**)

## Overall Honest Metrics (24 Stratified `locked_eval` Docs)
- **Avg CER:** `0.1274` (**`87.3%`** Char Acc)
- **Avg WER:** `0.3304` (**`67.0%`** Word Acc)
- **KV Value Recall:** **`79.5%`** (`89/112`)
- **Avg Latency:** **`0.684s / doc` (CPU!!)** · **Loops:** `0` · **Offline:** `True`

## Per-Category Breakdown
| Category | Docs | Char Acc % | Word Acc % | KV Recall % | Avg Latency |
|---|---:|---:|---:|---:|---:|
| `devanagari_stress` | 8 | 94.2% | 72.1% | None% | 0.885s |
| `form_kv_table` | 8 | 77.0% | 62.3% | 89.6% | 0.567s |
| `kirana_gst_receipt` | 8 | 90.6% | 66.4% | 71.9% | 0.6s |
