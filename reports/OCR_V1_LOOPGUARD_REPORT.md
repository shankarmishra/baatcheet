# Baatcheet-DocGraph v1 — Real Locked-Eval OCR Benchmark Report

**Generated:** `2027-01-01T03:15:48.638297+00:00` · **Engine:** `gemma3:4b-vision (rp=1.15, retry_on_loop=True)`
**Docs Evaluated:** `24` stratified (from `120` `locked_eval` Indian synthetic docs with thermal fade, shadow, skew, blur, JPEG)

## Overall Honest Metrics
- **Avg CER:** `0.2061` (**`79.4%`** Char Acc)
- **Avg WER:** `0.3633` (**`63.7%`** Word Acc)
- **KV Value Recall:** **`85.7%`** (`96/112`)
- **Remaining Loops:** `0` (retries triggered: `0`)
- **Avg Latency:** **`18.58s / doc`** · **Trust Boundary:** `UNTRUSTED_DATA`

## Per-Category Breakdown
| Category | Docs | Char Acc % | Word Acc % | KV Recall % | Avg Latency |
|---|---:|---:|---:|---:|---:|
| `devanagari_stress` | 8 | 90.7% | 76.1% | None% | 13.29s |
| `form_kv_table` | 8 | 63.4% | 53.7% | 81.2% | 18.28s |
| `kirana_gst_receipt` | 8 | 84.1% | 61.1% | 89.1% | 24.19s |
