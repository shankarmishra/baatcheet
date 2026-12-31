# Baatcheet-DocGraph v1 — Real Locked-Eval OCR Baseline Report

**Generated:** `2026-12-31T18:16:48.846745+00:00` · **Engine:** `gemma3:4b-vision (local Ollama baseline)`
**Docs Evaluated:** `24` stratified (from `120` `locked_eval` Indian synthetic docs with thermal fade, shadow, skew, blur, JPEG)

## Overall Honest Metrics
- **Avg CER:** `0.2857` (**`71.4%`** Char Acc)
- **Avg WER:** `0.5838` (**`41.6%`** Word Acc)
- **KV Value Recall:** **`86.6%`** (`97/112`)
- **Avg Latency:** **`21.12s / doc`** · **Trust Boundary:** `UNTRUSTED_DATA`

## Per-Category Breakdown
| Category | Docs | Char Acc % | Word Acc % | KV Recall % | Avg Latency |
|---|---:|---:|---:|---:|---:|
| `devanagari_stress` | 8 | 67.7% | 7.9% | None% | 21.83s |
| `form_kv_table` | 8 | 63.4% | 54.3% | 81.2% | 18.22s |
| `kirana_gst_receipt` | 8 | 83.2% | 62.7% | 90.6% | 23.3s |
