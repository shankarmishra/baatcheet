# 04 — Model Comparison Matrix (Verified Specs & Licenses)

| Model | Role | Size | License | Commercial Core OK? | Devanagari / `₹` | CPU / Android Feasibility | Local Verified Score |
|---|---|---:|---|---|---|---|---|
| `DocQuadNet-256` (`.ort`) | Corner / Warp | `12.78 MB` | ONNX Runtime | Yes | N/A | **Excellent (CPU/ORT)** | `+9.65 / +11.33 pts` tilted |
| `PP-OCRv5` Det (`.onnx`) | Text Detection | `4.60 MB` | `Apache-2.0` | **Yes** | Yes | **Excellent (CPU/ORT)** | Baseline (`0.57s` full) |
| `PP-OCRv6 Tiny` Det (`.onnx`) | Text Detection | **`1.70 MB`** | `Apache-2.0` | **Yes** | Lang-agnostic | **Excellent (2.7x smaller)** | Stage 4 A/B pending |
| `PP-OCRv5` Deva Rec (`.onnx`) | Hindi/Deva Rec | `7.55 MB` | `Apache-2.0` | **Yes** | **Yes** (`570` cls, `₹`) | **Excellent (CPU/ORT)** | `94.2% / 72.1%` stress |
| `PP-OCRv5` EN Rec (`.onnx`) | English Rec | `7.48 MB` | `Apache-2.0` | **Yes** | Latin/Digits | **Excellent (CPU/ORT)** | Active in hybrid |
| `PP-OCRv6 Small` Rec (`.onnx`) | 50-lang Rec | `20.18 MB` | `Apache-2.0` | Yes | **NO Devanagari** | Good (CPU/ORT) | Excluded for HI |
| `PP-DocLayoutV4` (`.onnx`) | Semantic Layout | `130.5 MB` | `Apache-2.0` | **Yes** | Lang-agnostic | PC / Flagship on-demand | Not yet benchmarked |
| **`PaddleOCR-VL-1.8-GGUF`** | **Deep OCR VLM** | **`1.69 GB` BF16** | `Apache-2.0` | **Yes** | **Yes (`171/171` `₹`!)** | PC / Flagship (Q4 planned) | **`87.54% / 75.75%` (`98.8%/93.3%` Deva!)** |
| `Chandra OCR 2` | Deep OCR VLM | Multi-GB | Modified OpenRAIL-M | **NO (cap + anti-compete)** | Multilingual | Server GPU | **REJECTED (license)** |
| `Qwen3-VL-2B-Instruct-GGUF` | Vision Assistant | ~`1.5 GB` Q4 | `Apache-2.0` | **Yes** | Multilingual | PC / Flagship on-demand | Eval pending |
| `SmolVLM2-500M` | Edge VQA | ~`0.5–1.0 GB` | `Apache-2.0` | **Yes** | Weak HI | Mid-range on-demand | Candidate only |
| `gemma3:4b` (Ollama) | Baseline VLM | `3.4 GB` | Gemma Custom | **No (non-Apache)** | Transliterates names | PC only | `80.17% / 67.89%` (3 docs) |
