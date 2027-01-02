# 01 — Existing Model Inventory (Verified Disk Files, SHA-256 & Tensor Specs)

All hashes and ONNX/ORT tensor metadata were computed directly from local disk on `2027-01-02` with `onnxruntime==1.32.0` (`ORT_LOGGING_LEVEL=3`).

| Local Path (under `models/ocr/`) | Size (Bytes / MB) | Full SHA-256 | Verified Input -> Output Tensors | Status |
|---|---:|---|---|---|
| `docquadnet/docquadnet256.ort` | `13,404,952` (`12.78 MB`) | `aaef348eb81709d26f7e8974401795b141d70ba88bc69792c779fbae102eadaa` | `IN: input [1,3,256,256] float` -> `OUT: corner_heatmaps [1,4,64,64], mask_logits [1,1,64,64]` | Integrated & tested (`+9.65/+11.33` pts tilted) |
| `pp_ocrv5_deva/ppocrv5_mobile_det.onnx` | `4,826,518` (`4.60 MB`) | `a431985659dc921974177a95adcfbb90fd9e51989a5e04d70d0b75f597b6e61d` | `IN: x [B,3,H,W] float` -> `OUT: fetch_name_0 [B,1,H,W]` | Integrated & tested |
| `pp_ocrv5_deva/devanagari_ppocrv5_mobile_rec.onnx` | `7,912,311` (`7.55 MB`) | `cb789212ce96c69d3e74728ae4309d179281d68cb3945d0616b67cafab41c986` | `IN: x [B,3,48,W] float` -> `OUT: fetch_name_0 [B,T,570]` | Integrated & tested |
| `pp_ocrv5_deva/en_ppocrv5_mobile_rec.onnx` | `7,848,423` (`7.48 MB`) | `b5f833dfc5d0eb71da397b4efa06ebeee9b431b690a47d6af40d77d8eabc557f` | `IN: x [B,3,48,W] float` -> `OUT: fetch_name_0 [B,T,438]` | Integrated & tested |
| `pp_ocrv5_deva/devanagari_dict.txt` | `2,511` | `f3ac932023e83fb0e995383957c8953cd3e506737308fe44cffab61549deadb3` | Text charset (570 CTC classes incl. blank & `₹`) | Active |
| `pp_ocrv5_deva/en_dict.txt` | `1,852` | `8459e5659185f87d62195cb495f2677493bade134182bfb8c54bf21757b28cdf` | Text charset (438 CTC classes) | Active |
| `paddleocr_vl_18_gguf/PaddleOCR-VL-1.8-GGUF.gguf` | `935,768,736` (`892.42 MB`) | `01583c92c074f87c87b6b79f40097848fdc79c752eb312dd77dfed4af61414ac` | BF16 ERNIE4.5-0.9B OCR LM (GGUF) | Live on `llama-server :8118` |
| `paddleocr_vl_18_gguf/PaddleOCR-VL-1.8-GGUF-mmproj.gguf` | `881,770,560` (`840.92 MB`) | `7562bdda11508e21e988791409a01b2e65a7e7dd97d8ecd5baec475ec76ab567` | BF16 Vision Encoder Projector (GGUF) | Live on `llama-server :8118` |
| `paddleocr_vl_18_gguf/chat_template.jinja` | `1,831` | `1369e43952c7a84e834be95732d65111e96cbefe30aa32a4826eca344f5ef939` | Prompt template | Present |

## Additional Local Vision-Capable Models (Ollama)
- `gemma3:4b` (`3.4 GB`, Google Gemma license — custom terms, NOT Apache-2.0/MIT; usable only as optional PC comparison/assistant baseline, **never** as core Apache/MIT redistributable engine).
- `qwen3:1.7b` (`1.4 GB`), `qwen2.5:3b` (`1.9 GB`), `qwen2.5:1.5b` (`986 MB`) — text-only local LLMs.
