# Baatcheet — Live Autonomous Status (`2026-12-31 09:34 IST`)

**Monitor:** Every **`5 min`** (`*/5 * * * *`, 60 checks / 5h)  
**Private Repo:** `https://github.com/shankarmishra/baatcheet`

## LATEST HUGE BREAKTHROUGH — `Baatcheet-Brain v4` (`1,000` rows LoRA, `V12`!)
- **Base (`BEFORE_V4`, `150` unseen rows):** `0.0%` Valid JSON / `0.0%` Action Accuracy
- **`v3` (`300` rows, `45` eval):** `100.0%` JSON / `71.11%` Action
- **`v4` (`1,000` rows, `150` eval, `1.75%` LoRA):** **`100.0%` JSON / `84.67%` Action Accuracy (`+13.56 pts` over v3, `+84.67 pts` over base!) / `0` risk leaks!**

## Current Best Scorecard (4 Languages: HI · Hinglish · EN · Maithili!)
| Pillar | Champion | Real Measured Score |
|---|---|---:|
| **STT #1 (Cloud)** | `Qwen3-ASR 1.7B` (`Apache-2.0`, `auto-lang`) | **`88.13%` Word / `95.12%` Char** (`en=98.33%`, `en-in=100%`, `hi=87.80%`) |
| **STT #2 (Phone HI)** | `IndicConformer-HI 120M int8 ONNX` (`MIT`, `137.7 MB`) | **`87.81%` (`200` clips) · `41.5s = 89.53%`** |
| **STT #3 (Phone MAI)** | `IndicConformer-Mai 120M int8 ONNX` (`MIT`, `131.3 MB`) | Live on `POST /api/stt/transcribe?lang=mai` (`RTF 0.186`) |
| **Brain (Fine-Tuned!)** | `Qwen2.5-0.5B-Instruct` LoRA **v4** (`Apache-2.0`) | **`0% → 100.0%` JSON / `0% → 84.67%` Act (`0` leaks!)** |
| **Brain (Live Clock)** | `voice_lab_server.py` IST clock + `gemma3:4b` | **`0.002–0.032s` exact IST time/date**, `12/12 = 100%` zero drift |
| **TTS (`10` live voices)** | `Kokoro-82M` + `Indic-Tiny` + **`SYSPIN 30hr Maithili`** | `SYSPIN MAI` clause-chunked **`95.1%` Char**, `Indic-Parler` **`100%` HI/MAI short** |
| **Wake (`"Hey Mitter"`)** | `Veena` + `Kokoro` + `Indic-Tiny` + `OpenSLR 28` | **`316` 16 kHz WAVs** |

## Next Queue
1. **`Baatcheet-Brain v5`** (`1,125+` rows: `v4` + **`125` pure Maithili `MIT` chats**!)
2. **`Qwen3-ASR 1.7B` LoRA V4** (`StopIteration` fix → `88.13% → 91%+` real Before→After!)
3. **Install ready `app-power-debug.apk`** (`indic_hi_female` `25×` TTS + no fake `"समझ नहीं आया"`) once phone wireless ADB reconnects
4. **Wake word** `316 → 1,000+` positives + `openWakeWord` `<5 MB` ONNX
