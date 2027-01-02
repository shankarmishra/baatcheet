# 02 — Existing Benchmarks Summary (Verified Saved Artifacts)

All numbers below come strictly from saved JSON/Markdown benchmark files on `data/ocr_private_v1/manifests/locked_eval.jsonl` (`24` stratified docs: `8 kirana_gst_receipt`, `8 form_kv_table`, `8 devanagari_stress`).

## 1. Document Scanner A/B (`reports/docquad_ppocrv5_ab.json`)
| Condition | Warped Docs | Before Char % | After Char % | Before Word % | After Word % | Avg OCR Latency |
|---|---:|---:|---:|---:|---:|---:|
| `flat_clean` | `0 / 24` | `87.31%` | `87.31%` | `67.29%` | `67.29%` | `0.63s` |
| `tilted_desk_phone_photo` | `24 / 24` | `78.06%` | **`87.71%` (`+9.65`)** | `55.43%` | **`66.76%` (`+11.33`)** | `0.69s -> 0.61s` |

## 2. Fast OCR & LayoutGraph (`reports/OCR_PPOCRV5_HYBRID_REPORT.md` & `ocr_layout_graph_benchmark.json`)
| Category | Docs | Char Acc % | Word Acc % | KV Recall % | Avg Latency |
|---|---:|---:|---:|---:|---:|
| `devanagari_stress` | 8 | `94.21%` | `72.14%` | N/A | `0.722s` |
| `form_kv_table` | 8 | `77.01%` | `62.50%` | `89.6%` | `0.473s` |
| `kirana_gst_receipt` | 8 | `90.72%` | `67.24%` | `71.9%` | `0.527s` |
| **Overall** | **24** | **`87.31%`** | **`67.29%`** | **`79.5%` (`89/112`)** | **`0.574s`** |

- `LayoutGraph` overhead: **`0.72 ms/doc`**, **`123` KV pairs (`5.12/doc`)**, **`15` tables**, `gstin: 7 pass / 1 review`, `math: 4 pass / 4 review`, `₹->7 suspects: 2`, `0` loops.

## 3. Deep Vision-OCR Head-to-Head (`reports/ocr_paddleocr_vl_18_full24.json` & `ocr_vlm_vs_ppocrv5_ab.json`)
| Category | `PP-OCRv5` (`19.6 MB`, `0.57s`) | `PaddleOCR-VL-1.8` (`1.69 GB`, `10.62s` CPU) | Word Delta | `₹` Recall |
|---|---:|---:|---:|---:|
| `devanagari_stress` (8) | `94.21% / 72.14%` | **`98.78% / 93.28%`** *(2 docs = `100%/100%`)* | **`+21.14 pts`** | **`48 / 48` (`100%`)** |
| `form_kv_table` (8) | `77.01% / 62.50%` | `76.47% /` **`70.59%`** | **`+8.09 pts`** | **`40 / 40` (`100%`)** |
| `kirana_gst_receipt` (8) | **`90.72% / 67.24%`** | `87.36% / 63.40%` *(raw `\n` vs `\|` pipe fmt)* | `-3.84 pts` | **`83 / 83` (`100%`)** |
| **Overall (24)** | `87.31% / 67.29%` | **`87.54% / 75.75%`** | **`+8.46 pts`** | **`171 / 171` (`100%`)** |

- **3-Doc VLM Comparison:** `gemma3:4b` Vision scored `80.17% / 67.89%` (`₹ 14/15`, transliterates Devanagari names) vs `PaddleOCR-VL-1.8` **`87.00% / 75.11%`** (`₹ 15/15`, pure Devanagari verbatim output).

## 4. Existing Fine-Tuning Dataset (`reports/ppocrv5_ft_dataset_stats.json`)
- Source: `data/ocr_private_v1` (100% private synthetic, zero third-party images, `locked_eval` excluded).
- Split: **`960` train docs (`22,540` crops)** + **`120` val docs (`2,812` crops)** = **`25,352` total crops** (`6,507` `₹` crops, `3,633` conjunct crops, `5,769` hard-pair crops).
- Note: Synthetic-only baseline — real-world blurred/handwritten/camera-captured Indian docs still need to be added for full generalization.
