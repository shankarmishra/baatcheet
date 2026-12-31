# Baatcheet — Live Autonomous Status (`2026-12-31 09:50 IST`)

**Monitor:** Every **`5 min`** (`*/5 * * * *`, 60 checks / 5h)  
**Private Repo:** `https://github.com/shankarmishra/baatcheet`

## HUGE NEW BREAKTHROUGH — `Baatcheet-Wake v2` (`"Hey Mitter"`) Private `0.21 MB` ONNX!
- **Architecture:** `TemporalWakeCNN` (`53,201` params, preserves `"Hey" → "Mitter"` syllable order, 40-bin log-mel `1.5s`, **100% private, zero pretrained non-commercial weights!**)
- **Model File:** **`models/wake/hey_mitter_v2.onnx` = `0.2051 MB` (`210 KB`, `24×` smaller than `5 MB` cap!)** · **`0.45 ms/window`** CPU · `ONNX vs Torch diff = 1.19e-07`
- **Real Held-Out Val (`430` clips: `210` pos / `220` hard neg):**
  - **`v1` (`GlobalAvgPool`):** `F1 81.99%` · `FPR 34.09%` (`@0.50`)
  - **`v2` (`TemporalWakeCNN`):**
    - **`@0.50` (default):** **`Acc 98.37%` · `Prec 98.10%` · `Rec 98.57%` · `F1 98.34%` · `FPR 1.82%`** (`+16.35 pts F1`, **`18.7×` lower FPR!**)
    - **`@0.78` (TTS-guard):** **`Prec 99.50%` · `Rec 94.76%` · `FPR 0.45%`** (`fp=1/220`!)
    - **`@0.90` (strict):** **`Prec 100.0%` · `Rec 91.90%` · `FPR 0.00%`** (`fp=0/220`!)
  - *Honest caveat:* Val split uses synthetic TTS + real speech + OpenSLR 28 noise; real human-mic field FAR must still be measured on device!

## Complete 7/7 Live Scorecard (ALL 7 Cards Measured! 4 Languages: HI · Hinglish · EN · Maithili!)
| Pillar | Champion | Real Measured Score |
|---|---|---:|
| **STT #1 (Cloud)** | `Qwen3-ASR 1.7B` (`Apache-2.0`, `auto-lang`) | **`88.13%` Word / `95.12%` Char** (`en=98.33%`, `en-in=100%`, `hi=87.80%`) |
| **STT #2 (Phone HI)** | `IndicConformer-HI 120M int8 ONNX` (`MIT`, `137.7 MB`) | **`87.81%` (`200` clips) · `41.5s = 89.53%`** |
| **STT #3 (Phone MAI)** | `IndicConformer-Mai 120M int8 ONNX` (`MIT`, `131.3 MB`) | **`87.90%` Char (`88.12%` NFC+dedup) / `51.08%` Word (`60` clips, `RTF 0.22`)** |
| **Brain (Fine-Tuned!)** | `Qwen2.5-0.5B-Instruct` LoRA **v4** (`Apache-2.0`) | **`0% → 100.0%` JSON / `0% → 84.67%` Act (`0` leaks!)** · **v5 RUNNING (`11m+`)** |
| **Brain (Live Clock)** | `voice_lab_server.py` IST clock + `gemma3:4b` | **`0.002–0.032s` exact IST time/date**, `12/12 = 100%` zero drift |
| **TTS (`10` live voices)** | `Kokoro-82M` + `Indic-Tiny` + **`SYSPIN 30hr Maithili`** | `SYSPIN MAI` clause-chunked **`95.1%` Char**, `Indic-Parler` **`100%` HI/MAI short** |
| **Wake (`"Hey Mitter"`)** | **`TemporalWakeCNN v2` Private ONNX (`0.21 MB`!)** | **`F1 98.34%` · `Acc 98.37%` · `FPR 1.82%` (`@0.50`) · `0.00%` FPR (`@0.90`)** |

## Active & Next Queue
1. **RUNNING on Kaggle `GPU T4 x2`:** **`Baatcheet-Brain v5`** (`notebooka5ce722bd9` V14, `1,125` rows incl. `125` pure Maithili `MIT` chats, `trainable%: 1.7497`, `~11m+` done!)
2. **Next on Kaggle:** Launch **`Qwen3-ASR 1.7B` LoRA V4** ([notebook ready](notebooks/stt/baatcheet_stt_kaggle_qwen3_lora_v4.ipynb) — `StopIteration` fixed + `-100` loss masking!)
3. **Android App:** Install ready `app-power-debug.apk` (`indic_hi_female` `25×` TTS + no fake `"समझ नहीं आया"`) once phone wireless ADB reconnects + integrate `hey_mitter_v2.onnx` (`0.21 MB`!) for Phase 2 on-device wake!
