# Baatcheet — Live Autonomous Status (`2026-12-31 09:12 IST`)

**Monitor:** Every **`5 min`** (`*/5 * * * *`, 60 checks / 5h)  
**Private Repo:** `https://github.com/shankarmishra/baatcheet`  
**Active Kaggle GPU:** Launching **`Baatcheet-Brain v4` (`1,000` rows LoRA, `Qwen2.5-0.5B-Instruct`, `Apache-2.0`)** on `GPU T4 x2`!

## Latest Breakthrough (`V10` — `09:12 IST`!)
- **`Indic-Parler-TTS` (`44.1 kHz`, `Apache-2.0`) — `3× 100.00%` EXACT!**
  - **`mai_rohit_warm.wav` (Maithili, `5.19s`):** **`WER = 0.0000` (`100.00%`), `CER = 0.0000` (`100.00%`)** audited via `IndicConformer-Mai` (`131.3 MB`, `MIT`)!
  - **`hi_rohit_fixed.wav` (Hindi, `5.06s`):** **`WER = 0.0000` (`100.00%`), `CER = 0.0000` (`100.00%`)**
  - **`hi_divya_fixed.wav` (Hindi, `7.38s`):** **`WER = 0.0000` (`100.00%`), `CER = 0.0000` (`100.00%`)**
  - **`mai_divya_warm.wav` (Maithili, `8.19s`):** `CER = 0.0676` (`93.24%` Char)
  - **`mai_ananya_excited.wav` (Maithili, `4.81s`):** `CER = 0.0980` (`90.20%` Char)

## Current Best Scorecard (4 Languages: HI · Hinglish · EN · Maithili!)
| Pillar | Champion | Score |
|---|---|---:|
| **STT #1 (Cloud)** | `Qwen3-ASR 1.7B` (`Apache-2.0`, `auto-lang`) | **`88.13%` Word / `95.12%` Char** (`en=98.33%`, `en-in=100%`, `hi=87.80%`) |
| **STT #2 (Phone HI)** | `IndicConformer-HI 120M int8 ONNX` (`MIT`, `137.7 MB`) | **`87.81%` (`200` clips) · `41.5s = 89.53%`** |
| **STT #3 (Phone MAI)** | `IndicConformer-Mai 120M int8 ONNX` (`MIT`, `131.3 MB`) | **Live & verified (`100%` smoke, `RTF 0.179`)** |
| **Brain (v3 → v4)** | `Qwen2.5-0.5B-Instruct` LoRA (`Apache-2.0`) | **`0% → 100%` JSON / `0% → 71.11%` Act** (`v4 1,000 rows` launching!) |
| **TTS (9 locked voices)** | `Indic-Parler` (`44.1 kHz`) + `Veena-TTS 3B` (`24 kHz`) + `Indic-Tiny` fallback | **`100.00%` HI & MAI short**, **`97.72%` / `96.81%` long!** |
| **Wake (`"Hey Mitter"`)** | `Veena` + `Kokoro` + `Indic-Tiny` + `OpenSLR 28` | **`316` 16 kHz WAVs** |

## Queue
1. **`Brain v4` (`1,000` rows LoRA)** → target `71.11% → 85–92%+`
2. **`Qwen3-ASR 1.7B` LoRA V4 (`StopIteration` fix)** → target `88.13% → 91%+`
3. **Android speed polish** (`hf_alpha` → `indic_hi_female` + `/api/stt/transcribe?lang=mai`)
4. **Continuous Maithili/Hindi/Hinglish/EN data + Wake `316 → 1,000+` positives**
