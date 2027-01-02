# 03 — Open-Source Model Research (Verified Official Hugging Face & Release Data)

Researched directly from Hugging Face model cards, release notes, and API metadata on `2027-01-02`.

## 1. Fast OCR Detection & Recognition
- **`PaddlePaddle/PP-OCRv6_tiny_det_onnx`** (`Apache-2.0`, **`1.70 MB`**, `PPLCNetV4 + RepLKFPN`, `arXiv:2606.13108`): Ultra-compact next-gen detector (`2.7x` smaller than `ppocrv5_mobile_det.onnx` `4.60 MB`). Candidate for direct A/B against `PP-OCRv5` detector.
- **`PaddlePaddle/PP-OCRv6_small_det_onnx`** (`Apache-2.0`, **`9.42 MB`**): Higher-capacity detector for dense/tiny text.
- **`PaddlePaddle/PP-OCRv6_small_rec_onnx`** (`Apache-2.0`, **`20.18 MB`**) & **`medium_rec`** (`73.01 MB`): Supports 50 languages (ZH, EN, JA, 46 Latin) — **CRITICAL CHECK: does NOT include Devanagari/Hindi** (`devanagari: false, hindi: false`). Therefore **cannot** replace `devanagari_ppocrv5_mobile_rec.onnx`!
- **`PaddlePaddle/PP-OCRv5` (`ppocrv5_mobile_det`, `devanagari_ppocrv5_mobile_rec`, `en_ppocrv5_mobile_rec`)** (`Apache-2.0`, `19.63 MB` total): Verified ONNX CPU & Android-friendly, supports Devanagari + `₹` + English.

## 2. Document Layout & Deep Document Vision Models
- **`PaddlePaddle/PP-DocLayoutV4_onnx`** (`Apache-2.0`, **`130.5 MB`**): Official ONNX layout parser predicting quadrilateral boxes, page geometry rectification hints, and joint successor/precedence reading order. (Also `model.safetensors` `131.3 MB`.)
- **`PaddlePaddle/PaddleOCR-VL-1.8-GGUF`** (`Apache-2.0`, `0.9B` ERNIE4.5 + vision encoder, **`892.4 MB` + `840.9 MB mmproj` = `1.69 GB` BF16**):
  - Published: `97.44` OmniDocBench v1.6, `94.67` Real5-OmniDocBench, `91.02` 17-lang MDPBench, `91.18` Wild-OmniDocBench.
  - Verified locally: Runs via `ggml.llamacpp b13880` (`llama-server :8118`) on CPU (`10.62s/doc`), **`171/171` (`100%`) `₹`**, **`98.78%/93.28%` Devanagari**.
  - Limitation: BF16 `1.69 GB` requires ~`2.5–3 GB` RAM — suitable for PC / flagship Android on-demand (or Q4_K_M quantization -> ~`600 MB` + mmproj for mid-range phones!).
- **`datalab-to/chandra-ocr-2` (`Chandra OCR`)**: Code is `Apache-2.0`, **weights are Modified OpenRAIL-M** (anti-competition clause + `$2M` funding/revenue cap). **REJECTED** for unrestricted core distribution!

## 3. Open-Weight Multimodal Vision Assistants (Separate from Verbatim OCR!)
- **`Qwen/Qwen3-VL-2B-Instruct-GGUF`** (`Apache-2.0`): Compact open-weight VLM for grounded visual Q&A, chart/diagram explanation, and multi-page reasoning (separate output from verbatim OCR!).
- **`ggml-org/SmolVLM2-2.2B-Instruct-GGUF`** / **`HuggingFaceTB/SmolVLM2-500M-Video-Instruct`** (`Apache-2.0`): Ultra-lightweight VLM candidates for edge/mobile visual Q&A.
- **`gemma3:4b`** (Ollama, custom Gemma terms): Local comparison baseline only — **not** Apache-2.0/MIT core.
