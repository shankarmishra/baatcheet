# Baatcheet — Live Autonomous Status (`2026-12-31 09:42 IST`)

**Monitor:** Every **`5 min`** (`*/5 * * * *`, 60 checks / 5h)  
**Private Repo:** `https://github.com/shankarmishra/baatcheet`

## LATEST MILESTONES (Just Completed!)
1. **`Baatcheet-STT · Maithili` — FIRST Real 60-Clip Native Benchmark (`CC-BY-4.0`, `RTF 0.2218`):**
   - Dataset: `Firoj112/maithili_syspin_female_tts_22050` shard 0 (`60` clips, `374.36s` audio, `83.04s` infer).
   - **Raw:** **`87.90%` Char Acc (`CER 0.1210`)** / **`51.08%` Word Acc (`WER 0.4892`)**.
   - **Root Cause Caught + Fixed:** CTC emitted doubled vowel matras (`दानाावला`, `नहिी`, `नेतााक`) + NFD nukta (`बढ़ैत`) + Maithili postposition joining (`वस्तु सभक` vs `वस्तुसभक`, `देश मे` vs `देशमे`). Added clean **`clean_indic_ctc_text()`** (NFC + doubled-matra collapse) → **`88.12%` Char / `51.47%` Word** (+ genuine cleaner text!).
2. **`Baatcheet-Wake` (`"Hey Mitter"`) — `316 → 1,050` Clean 16 kHz Positives (`68.8s`!):**
   - `100%` permissive (`383 Apache-2.0`, `667 CC-BY-4.0`, zero GPL/NC): `Indic-Tiny 609`, `Kokoro-82M 379`, **`SYSPIN Maithili 58`**, `Veena 4`, `OpenSLR 28` SNR `5–22 dB` + silence/gain jitter!
3. **`Qwen3-ASR 1.7B` LoRA V4 Notebook Ready & Syntax-Verified:**
   - Fixed V3 `StopIteration` (`ok_steps=0`): `apply_chat_template` dict fix, 1-clip full-traceback probe, `-100` prompt loss masking, `ok_steps >= 20` assert! Ready to launch right after `Brain v5`!
4. **Running Right Now on Kaggle `GPU T4 x2`:** **`Baatcheet-Brain v5`** (`notebooka5ce722bd9` **V14**, `1,125` rows = `1,000` v4 + **`125` pure Maithili `MIT` chats!**).

## Current Best Scorecard (4 Languages: HI · Hinglish · EN · Maithili!)
| Pillar | Champion | Real Measured Score |
|---|---|---:|
| **STT #1 (Cloud)** | `Qwen3-ASR 1.7B` (`Apache-2.0`, `auto-lang`) | **`88.13%` Word / `95.12%` Char** (`en=98.33%`, `en-in=100%`, `hi=87.80%`) |
| **STT #2 (Phone HI)** | `IndicConformer-HI 120M int8 ONNX` (`MIT`, `137.7 MB`) | **`87.81%` (`200` clips) · `41.5s = 89.53%`** |
| **STT #3 (Phone MAI)** | `IndicConformer-Mai 120M int8 ONNX` (`MIT`, `131.3 MB`) | **`87.90%` Char (`88.12%` NFC+dedup) / `51.08%` Word (`60` clips, `RTF 0.22`)** |
| **Brain (Fine-Tuned!)** | `Qwen2.5-0.5B-Instruct` LoRA **v4** (`Apache-2.0`) | **`0% → 100.0%` JSON / `0% → 84.67%` Act (`0` leaks!)** · **v5 RUNNING** |
| **Brain (Live Clock)** | `voice_lab_server.py` IST clock + `gemma3:4b` | **`0.002–0.032s` exact IST time/date**, `12/12 = 100%` zero drift |
| **TTS (`10` live voices)** | `Kokoro-82M` + `Indic-Tiny` + **`SYSPIN 30hr Maithili`** | `SYSPIN MAI` clause-chunked **`95.1%` Char**, `Indic-Parler` **`100%` HI/MAI short** |
| **Wake (`"Hey Mitter"`)** | `Indic-Tiny` + `Kokoro` + `SYSPIN MAI` + `OpenSLR 28` | **`1,050` 16 kHz WAVs** (ready for `openWakeWord` `<5 MB` ONNX!) |

## Next Queue
1. Collect **`Baatcheet-Brain v5`** (`1,125` rows incl. Maithili!) from Kaggle V14 (~20 min left)
2. Launch **`Qwen3-ASR 1.7B` LoRA V4** (`StopIteration` fixed → real `ok_steps > 0` Before→After!)
3. Install ready **`app-power-debug.apk`** (`indic_hi_female` `25×` TTS + no fake `"समझ नहीं आया"`) once phone wireless ADB reconnects
4. Prepare **`openWakeWord` ONNX (`<5 MB`)** notebook on `1,050` positives + TTS fine-tune prep (`sulabhkatiyar/indic-tts-mini-24k` + `SYSPIN` Maithili)
