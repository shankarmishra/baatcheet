# Baatcheet — PP-OCRv5 Hybrid ONNX (`DEVA + EN ScriptRouter`) Report

**Model Size:** **`19.63 MB`** (`det 4.6 MB` + `deva 7.55 MB` + `en 7.48 MB`, **`Apache-2.0`**)

## Overall (24 Stratified `locked_eval` Docs)
- **Avg CharAcc:** **`87.3%`** (`CER 0.1269`)
- **Avg WordAcc:** **`67.3%`** (`WER 0.3271`)
- **KV Value Recall:** **`79.5%`** (`89/112`)
- **Avg Latency:** **`0.574s/doc` (CPU)** · **EN lines upgraded:** `28` · **Loops:** `0`

| Category | Docs | Char Acc % | Word Acc % | KV Recall % | Avg Latency |
|---|---:|---:|---:|---:|---:|
| `devanagari_stress` | 8 | 94.2% | 72.1% | None% | 0.722s |
| `form_kv_table` | 8 | 77.0% | 62.5% | 89.6% | 0.473s |
| `kirana_gst_receipt` | 8 | 90.7% | 67.2% | 71.9% | 0.527s |
