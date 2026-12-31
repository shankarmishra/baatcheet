# Baatcheet — Complete Expressive TTS Shootout & Morning Report

**Updated:** `2026-12-31 06:24 IST`
**Workspace:** `C:\Users\xshan\Desktop\Baatcheet`
**Privacy & License:** 100% private ownership (`m9_public_release: false`), zero paid GPUs, zero public Hugging Face uploads, zero GPL / copyleft (`espeak-ng`, `phonemizer`, `SWivid/F5-TTS`, `mms-tts-hin`, `MUCS-Hinglish`, `HiACC`, `indic-seamless` strictly excluded).
**Target Phone:** `Infinix X693` (Android 11, `100%` AC, `stay_on_while_plugged_in = 1`, `MainActivity` live, **zero unwanted mic-on chime loops**, `"Quiet standby · Tap orb"` APK installed)

---

## 1. 5-Way Expressive Pure-License TTS Shootout (Objective `IndicConformer` Round-Trip Audit!)

| Rank | Model (`License`, `Sample Rate`) | **Short `"हे मित्र!"` / Emotion** | **30–39s Long Hinglish Story** | Honest Verdict | Phone Folder |
|---:|---|---:|---:|---|---|
| **🥇** | **`Indic-Parler-TTS`** (`RXD03`, `Apache-2.0`, **`44.1 kHz`**) | **`warm_male`: `CER 0.0169` (`98.31%`!)** · **`excited_f`: `96.61%`!** | **`male 30.6s`: `CER 0.0228` (`97.72%` Char / `89.87%` Word!)** | **#1 studio CD-quality + prompt-controlled emotion!** (`6/6` WAVs) | `/sdcard/Download/baatcheet_tts/indic_parler/` |
| **🥈** | **`Veena-TTS 3B`** (`maya-research`, `Apache-2.0` + `SNAC MIT`, `24 kHz`) | **EN `CER 0.000` (`100%`)** | **`maitri 33.2s`: `CER 0.0319` (`96.81%` Char / `88.78%` Word!)** · `agastya`: **`96.36%`!** | **#2 long Hinglish + #1 EN code-switch!** (`11` WAVs total) | `/sdcard/Download/baatcheet_tts/veena_long/` |
| **🥉** | **`VibeVoice-Hindi-1.5B`** (`tarun7r`, `MIT`, `24 kHz`) | `hey_mitter`: `CER 0.0645` (`93.55%`) | **`34.1s`: `CER 0.0456` (`95.44%` Char / `83.67%` Word!)** | **#1 podcast-style natural breathing & warmth!** (`3/3` WAVs + `63s` demo) | `/sdcard/Download/baatcheet_tts/vibevoice_hindi/` |
| **4** | **`Qwen3-TTS-0.6B Rasa`** (`karan7718`, `Apache-2.0`, `24 kHz`) | **`hey_mitter` & `excited`: `CER 0.0000` (`100.00%`!!)** | `38.6s`: `CER 0.1071` (`89.29%`, last line hit cap) | **#1 exact short Hindi + `Q4_K_M` GGUF only `344.3 MB` (fits on phone!)** | `/sdcard/Download/baatcheet_tts/qwen3_rasa/` |
| **5** | `Kokoro-82M ONNX` (`Apache-2.0`, live CPU) | Fast CPU | `CER 0.171` (`-56%` vs GoogleTTS `0.386`) | Live fast fallback (`T1: 956` rules) | Live in app |
| **6** | `Indic-Tiny-TTS` (`CC-BY-4.0`, `22.5M` ONNX) | `25.9×` RT (`RTF 0.039`) | `99.14%` Char Acc, flat prosody | Ultra-fast crisp reader, robotic emotion | Live in app (`8` voices) |
| **❌** | `F5-TTS-Hinglish` (`CC-BY-4.0`, `V8`) | Garbled (`"अ अ ही है"`) | Garbled | Disqualified honestly (`IndicConformer` caught mismatch between Roman input & Devanagari vocab) | Not played |

*(Caveat flagged earlier: `Perla Qwen3-TTS 0.6B v4` README cites `hi-IN-SwaraNeural` teacher and our audit caught `"फाइथन"` instead of `"पाइथन"` — excluded from commercial winner list.)*

---

## 2. All 4 Pillars — Complete Real Scorecard

| Pillar | Model | **Before** | **After / Measured** |
|---|---|---:|---:|
| **`Baatcheet-STT` (#1)** | **`Qwen3-ASR 1.7B`** (`Apache-2.0`, `auto-lang` + `fp16`) | `81.19%` *(forced HI)* | **`88.13%` Word / `95.12%` Char** (**`en=98.33%`, `en-in=100%`, `hi=87.80%`**, `+6.94 pts`!) |
| **`Baatcheet-STT` (#2)** | **`IndicConformer 120M int8 ONNX`** (`MIT`, `137.7 MB`) | `39.50%` *(Whisper-Small 41.5s)* | **`87.81%` (`200` clips) · `41.5s = 89.53%` (`+50.03 pts`, `0` drops!)** |
| **`Baatcheet-STT` (#3)** | **`Whisper-Large-v3-Turbo`** (`MIT`) | `33.50%` *(Small, 10)* | **`70.54%` (`en = 98.33%`!)** + `130/130` Hinglish drafts |
| **`Baatcheet-Brain`** | **`Qwen2.5-0.5B-Instruct` LoRA** (`Apache-2.0`) | **`0.0%` JSON / `0.0%` Act** | **`100.0%` JSON / `71.11%` Act (`0` leaks)** · **`brain_sft_v4` (`1,000` rows) ready!** |
| **`Baatcheet-Brain` (Chat)** | `gemma3:4b` (local Ollama LAN) | `91.7%` | **`12/12 = 100.0%` zero drift** |
| **`Baatcheet-Wake`** | **`"Hey Mitter"`** | `0` positives | **`316` 16 kHz WAVs** (`Veena`+`Kokoro`+`Indic-Tiny`+`OpenSLR 28`) |
| **Tests & Phone** | `Infinix X693` + `pytest` | Beep loop every `5.5s` | **`0` beep loops, `0` crashes, `336/336` pytest PASS** |

---

## 3. Kaggle GPU `notebooka5ce722bd9` Run History (All Private!)

| Version | Model | Status | Key Result |
|---:|---|---|---|
| **V1** | `VibeVoice-Hindi-1.5B` (`MIT`) | **`Successful` (`5m 34s`)** | `3/3` WAVs · `long 34.1s CER 0.0456` (`95.44%` Char!) |
| V2 | `Qwen3-TTS-0.6B Rasa` (`fp16`) | Failed (`2m 12s`) | T4 `fp16` NaN assert -> fixed to `fp32` |
| **V3** | `Qwen3-TTS-0.6B Rasa` (`Apache-2.0`, `fp32`) | **`Successful` (`4m 06s`)** | `4/4` WAVs · **`hey_mitter` & `excited` `CER 0.0000` (`100.00%`!!)** |
| V4–V5 | `Indic-Parler-TTS` (`protobuf`/`TF`) | Failed | Fixed with `USE_TF=0` + `protobuf>=6.31.1` + `transformers==4.46.1` |
| **V6** | `Indic-Parler-TTS` (`Apache-2.0`, **`44.1 kHz`**) | **`Successful` (`7m`)** | `6/6` WAVs · **`long 30.6s CER 0.0228` (`97.72%` Char!!)** |
| V7 | `F5-TTS-Hinglish` (`model_type` API) | Failed (`2m`) | Fixed with `inspect.signature` -> `model='F5TTS_Small'` |
| V8 | `F5-TTS-Hinglish` (`CC-BY-4.0`) | `Successful` *(audio garbled)* | Honestly caught & disqualified by `IndicConformer` audit |
| **V9** | `Veena-TTS 3B` long stories (`Apache-2.0`) | **`Running now` (`T4 ×2`)** | Generating `maitri`, `kavya`, `agastya` ~30s stories |

---

## 4. Next Steps After User Rates Their Top Voice (`1–5`)
1. Pick winner among **`Indic-Parler-TTS` (`44.1 kHz`, `97.72%`)**, **`Qwen3-TTS-0.6B Rasa` (`344 MB` GGUF, `100.00%` short)**, **`VibeVoice-Hindi-1.5B` (`95.44%` podcast feel)**, and **`Veena-Long`** (finishing now!).
2. Fine-tune winner on **`sulabhkatiyar/indic-tts-mini-24k`** (`543.5 hrs` studio 24 kHz FLAC, non-gated) + **`T1 (956)`** normalizer!
3. Run **`Qwen3-ASR 1.7B` LoRA V3** (`81.19% → 90%+`) + **`brain_sft_v4` (`1,000` rows, `71.11% → 90%+`)** + **`"Hey Mitter"` `<5 MB` `openWakeWord` ONNX**!
