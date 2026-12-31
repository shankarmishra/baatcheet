# Baatcheet — Live Autonomous Status (`2026-12-31 10:10 IST`)

**Monitor:** Every **`5 min`** (`*/5 * * * *`, 60 checks / 5h)  
**Private Repo:** `https://github.com/shankarmishra/baatcheet`

## LATEST BREAKTHROUGH — `Baatcheet-Brain v5` (`1,125` rows incl. Maithili `MIT`, **V14 `Successful`!**)
- **Kaggle Run:** `notebooka5ce722bd9` Version #14 (`GPU T4 ×2`, **`1790.8s`**, `516.13 MB` output saved privately!)
- **LoRA Config:** `8,798,208` / `502,830,976` params (**`1.7497%`** trainable, `Apache-2.0`)
- **Real Unseen Eval Progression (`0` risk leaks at every step!):**
  - Base (`169` eval): `0.0%` JSON / **`0.0%` Action** / **`0.0%` Maithili JSON (`22`)**
  - `v3` (`300` rows, `45` eval): `100.0%` JSON / **`71.11%` Action**
  - `v4` (`1,000` rows, `150` eval): `100.0%` JSON / **`84.67%` Action (`+13.56 pts`)**
  - **`v5` (`1,125` rows, `169` eval): `100.0%` JSON / `85.21%` Action (`+85.21 pts` over base!) / `100.0%` Maithili JSON (`22/22`!) / `0` risk leaks!!**

## Complete 7/7 Live Scorecard (ALL 7 Cards Measured! 4 Languages: HI · Hinglish · EN · Maithili!)
| Pillar | Champion | Real Measured Score |
|---|---|---:|
| **STT #1 (Cloud)** | `Qwen3-ASR 1.7B` (`Apache-2.0`, `auto-lang`) | **`88.13%` Word / `95.12%` Char** (`en=98.33%`, `en-in=100%`, `hi=87.80%`) |
| **STT #2 (Phone HI)** | `IndicConformer-HI 120M int8 ONNX` (`MIT`, `137.7 MB`) | **`87.81%` (`200` clips) · `41.5s = 89.53%`** |
| **STT #3 (Phone MAI)** | `IndicConformer-Mai 120M int8 ONNX` (`MIT`, `131.3 MB`) | **`87.90%` Char (`88.12%` NFC+dedup) / `51.08%` Word (`60` clips, `RTF 0.22`)** |
| **Brain (Fine-Tuned!)** | **`Qwen2.5-0.5B-Instruct` LoRA v5 (`Apache-2.0`)** | **`0% → 100.0%` JSON / `0% → 85.21%` Act / `100.0%` MAI JSON (`0` leaks!)** |
| **Brain (Live Clock)** | `voice_lab_server.py` IST clock + `gemma3:4b` | **`0.002–0.032s` exact IST time/date**, `12/12 = 100%` zero drift |
| **TTS (`10` live voices)** | `Kokoro-82M` + `Indic-Tiny` + **`SYSPIN 30hr Maithili`** | `SYSPIN MAI` **`95.1%` Char**, `130+ hrs CC-BY-4.0` clean corpus audited! |
| **Wake (`"Hey Mitter"`)** | **`TemporalWakeCNN v2` Private ONNX (`0.21 MB`!)** | **`F1 98.34%` · `Acc 98.37%` · `FPR 1.82%` (`@0.50`) · `0.00%` (`@0.90`)** |

## Active & Next Queue
1. **LAUNCHING NOW on Kaggle `GPU T4 ×2`:** **`Qwen3-ASR 1.7B` LoRA V4** (`notebookc70778c8df` — `StopIteration` fixed + `-100` loss masking!)
2. **Android App:** Install ready `app-power-debug.apk` (`indic_hi_female` `25×` TTS + no fake `"समझ नहीं आया"`) once phone wireless ADB reconnects + wire `hey_mitter_v2.onnx` (`0.21 MB`!)
3. **TTS Fine-Tune Prep:** `130+ hrs CC-BY-4.0` studio voices (`Rasa hi_F/hi_M` + `SYSPIN hi_lim_M/en_lim_F/en_lim_M` + `SYSPIN Maithili F`)
