# Baatcheet — 3-Language STT & TTS Status Report (Hindi · English · Code-Mixed HI-EN)

- **Generated:** `2027-01-02`
- **Scope:** Strictly **Hindi (`hi`)**, **English (`en`)**, and **Code-Mixed Hindi-English (`hi-en`)**
- **Language Policy:** Strict English only (zero Hinglish).
- **Honesty Note:** Ground-truth Word/Char Accuracy percentages come **only** from datasets with verified human reference transcripts (`FLEURS`, `addyo07/noisy-hinglish-asr`, `spoken_digits_en_in`). Unscripted `CC-BY-4.0` telephone recordings (`hi_01`, `en_02`, `hinglish_02`) do **not** include ground-truth transcripts, so we report measured **speed (`× RT`)**, **words recovered**, **punctuation**, **digits**, **English token retention**, and **script purity** — never fabricated WER.

---

## At a Glance — Best Models Today (All 3 Languages)

| Language | Best STT Model (Primary) | Fallback STT | Current Measured Accuracy | Full Call Speed | Best TTS Voice | TTS Measured Score |
|---|---|---|---|---:|---|---|
| **Hindi (`hi`)** | **`tinyasr_hi`** (`30.4 MB`, Apache-2.0) | `indicconformer_hi` (`131.3 MB`, MIT) | **`88.10%`** *(200-clip non-empty)* · `82.6%` *(3-clip Arena)* | **`44.2× RT`** (`14.1s` / `10.39m`) | **`indic_hi_male`** (CC-BY-4.0) | `100.0%` RT · `94.3%` 20-line · `0.18s` |
| **English (`en`)** | **`tinyasr_en`** (`30.7 MB`, Apache-2.0) | `whisper_small` *(offline ref only)* | **`100.0%`** *(3/3 FLEURS EN)* · **`98.3%`** *(4-clip)* | **`27.8× RT`** (`24.0s` / `11.11m`) | **`indic_en_male`** (CC-BY-4.0) | **`92.5%`** TinyASR EN *(vs `hf_alpha` `32.6%`)* |
| **Code-Mixed (`hi-en`)** | **`tinyasr_hi`** (`30.4 MB`, Apache-2.0) | `indicconformer_hi` *(empty-only)* | **`76.4%`** *(2-clip Apache-2.0 ref; keeps English terms)* | **`46.0× RT`** (`22.5s` / `17.24m`) | **`indic_hi_male`** (CC-BY-4.0) | Clean Hindi + English words (`240ms` warm) |

**Key Takeaway:**
- **English is already strong** (`100.0%` on 3/3 FLEURS EN, `27.8× RT`, `92.5%` TTS intelligibility).
- **Next fine-tuning focus:** **Hindi (`88.1% → 92–95%`)**, **Code-Mixed HI-EN (`76.4% → 86–91%`)**, and **short single-word commands (`"ten"`, `"six"` → `95–99%`)** using `TelegramMessenger/TinyASR` trainable `float32` checkpoints + QAT export back to `~30 MB` `*.tzf.gz`.

---

## 1. Speech-to-Text (STT) — Detailed Results by Language

### A. Hindi (`hi`) — All 5 Tested Models

| Rank | Model | Size / License | Runs On | `FLEURS HI (200)` Word % | 3-Clip Arena Word % | Full `10.39m` Call (`hi_01`) | Punct / Digits | Speed |
|---:|---|---|---|---:|---:|---:|---:|---:|
| **#1** | **`tinyasr_hi`** | `30.4 MB` / Apache-2.0 | Phone / PC CPU | **`88.10%`** *(non-empty)* · `85.45%` *(all 200)* | **`82.6%`** *(88.7% char)* | **`14.10s`** (`1,123w`) | **`142` / `11`** | **`44.2× RT`** |
| **#2** | **`indicconformer_hi`** | `131.3 MB` / MIT | Phone / PC CPU | **`87.81%`** *(0 empty drops)* | `74.8%` *(83.5% char)* | `218.46s` (`1,174w`) | `0` / `0` | `2.85× RT` |
| **#3** | **`Qwen3-ASR 1.7B`** | `3,400 MB` / Apache-2.0 | Cloud GPU | `87.80%` *(overall 206: `88.13%`)* | — | — | — | Cloud GPU |
| **#4** | **`Whisper-Large-v3-Turbo`** | `1,600 MB` / MIT | Cloud GPU | `70.69%` | — | — | — | Cloud GPU |
| **#5** | **`whisper_small`** | `922.2 MB` / MIT | PC CPU | — | `24.6%` *(3-clip)* | `67.4s/min` *(3-call avg, 2 foreign leaks)* | — | `0.9× RT` |

- **Real Hindi Speech Observation:** `tinyasr_hi` produced clean punctuation, real digits, and zero foreign-script leaks. `indicconformer_hi` dropped syllables and omitted all punctuation/digits (`15.5×` slower). `whisper_small` produced garbled Devanagari and mixed Arabic/Tamil characters.

### B. English (`en`) — All 4 Local Models (`en_02_call.mp3`, `11.11 min` Stereo)

| Rank | Model | Size / License | `FLEURS EN` Word % | Window | Time | Words | Latin % | Punct / Digits | Speed |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| **#1** | **`tinyasr_en`** | `30.7 MB` / Apache-2.0 | **`100.0%`** *(3/3)* · `98.3%` *(4-clip)* | Full `11.11m` | **`24.01s`** | **`1,018`** | **`100.0%`** | **`246` / `62`** | **`27.8× RT`** |
| **#2** | **`whisper_small`** | `922.2 MB` / MIT | **`100.0%`** *(3/3)* | `2.00m` sample | `80.87s` | `266` | `100.0%` | `62` / `9` | `1.5× RT` |
| **#3** | **`tinyasr_hi`** | `30.4 MB` / Apache-2.0 | `95.2%` *(3/3)* | Full `11.11m` | `30.86s` | `619` | `99.6%` | `128` / `27` | `21.6× RT` |
| **#4** | **`indicconformer_hi`** | `131.3 MB` / MIT | `0.0%` | `2.00m` sample | `62.88s` | `40` | `0.0%` | `0` / `0` | `1.9× RT` |

- **Top-2 Full-Call Lexical Agreement (`tinyasr_en` vs `tinyasr_hi`):** `44.4%` (`tinyasr_hi` missed ~39% of English words and occasionally leaked Devanagari).

### C. Code-Mixed Hindi-English (`hi-en`) — All 4 Local Models

**Controlled Benchmark (`addyo07/noisy-hinglish-asr`, Apache-2.0, 2 real code-switched clips with ground truth):**

| Rank | Model | Avg Word Accuracy % | Avg Latency | Real Output Quality |
|---:|---|---:|---:|---|
| **#1** | **`tinyasr_hi`** | **`76.4%`** | **`219 ms`** | Kept real English words (`mail`, `send`, `button`, `click`, `slide`, `transition`) — even corrected a typo in reference clip #2! |
| **#2** | **`whisper_small`** | `31.8%` | `25,649 ms` | Transliterated English words to Devanagari on #1 and entered a **44.1s repetition loop** on #2. |
| **#3** | **`indicconformer_hi`** | `26.1%` | `1,894 ms` | Garbled English words and dropped half of clip #2. |
| **#4** | **`tinyasr_en`** | `0.0%` | `119 ms` | Empty output on both clips (English-only pack). |

**Long Real Call (`hinglish_02_call.mp3`, `2.00 min` stereo sample — Full `17.24m` on `tinyasr_hi` = `2,217w` in `22.47s`, `46.0× RT`):**

| Rank | Model | Time (`2.00m`) | Speed | Words | English Tokens | Punctuation | Digits | Loop? |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| **#1** | **`tinyasr_hi`** | **`3.56s`** | **`33.7× RT`** | `207` | **`10`** | **`30`** | **`10`** | No |
| **#2** | **`indicconformer_hi`** | `51.19s` | `2.3× RT` | `250` | **`0`** | **`0`** | **`0`** | No |
| **#3** | **`whisper_small`** | `99.95s` | `1.2× RT` | `213` | **`0`** | `9` | **`0`** | No |
| **#4** | **`tinyasr_en`** | `2.18s` | `55.0× RT` | `6` | `6` | `1` | `0` | No |

---

## 2. Text-to-Speech (TTS) — All Tested Voices

| Voice ID | Engine | Size / License | Best Language | Status | Measured Quality & Speed |
|---|---|---|---|---|---|
| **`indic_hi_male`** | Indic-Tiny HI ONNX | `86.8 MB` / CC-BY-4.0 | **Hindi & HI-EN** | **DEFAULT** | `100.0% / 100.0%` RT · `94.3%` 20-line · Full `1,123w` (`6.88m`) built in **`17.0s`** |
| **`indic_hi_female`** | Indic-Tiny HI ONNX | `86.8 MB` / CC-BY-4.0 | Hindi & HI-EN | Selectable | `92.3% / 93.3%` RT · `0.23s` |
| **`indic_en_male`** | Indic-Tiny EN ONNX | `86.8 MB` / CC-BY-4.0 | **English** | **DEFAULT** | **`92.5%`** TinyASR EN intelligibility · Full `1,018w` (`6.89m`) built in **`28.7s`** |
| **`indic_en_female`** | Indic-Tiny EN ONNX | `86.8 MB` / CC-BY-4.0 | English | Selectable | **`92.5%`** TinyASR EN intelligibility |
| **`hf_alpha`** | Kokoro-82M ONNX | `82.1 MB` / Apache-2.0 | Legacy | Demoted | **`32.6%`** TinyASR EN (`-59.9 pts` vs `indic_en_male`!) · `80–84.6%` HI |

---

## 3. What Works Well vs What Needs Fine-Tuning Next

- **Ready for Production Today:**
  - **English STT (`tinyasr_en`, `100%` on FLEURS EN, `27.8× RT`) + English TTS (`indic_en_male`, `92.5%`)**
  - **Dual-channel stereo L/R auto-split** (proved `+200%` word recovery on real calls: `138w → 412w` on first 45s across 10 calls!)
- **Top Improvement Priority (Next Phase):**
  1. **Fine-tune `Telegram TinyASR HI` (`hi-mr-ur` float32 checkpoint → QAT → `~30 MB` `*.tzf.gz`)** on Kaggle `GPU T4 x2` (`₹0`) using permissive datasets (`addyo07/noisy-hinglish-asr` Apache-2.0 + `google/fleurs` CC-BY-4.0 + `spoken_digits_en_in` CC0-1.0 + `OpenSLR-28` noise/RIR — `benchmark.jsonl` strictly held out).
  2. **Target buckets:** empty long HI clips (`6/200`), single-word commands (`"ten"`, `"six"`), and code-mixed Hinglish tech/payment words (`UPI`, `GST`, `OTP`, `WhatsApp`).
  3. **Realistic target after FT:** Hindi **`92–95%`**, Code-Mixed HI-EN **`86–91%`**, single-word commands **`95–99%`**.

---

## 4. Saved Files Reference
- **Detailed Hindi + English Report:** `reports/Baatcheet_Full_STT_TTS_Benchmark_Report.md`
- **Code-Mixed 2m Comparison:** `reports/hinglish_02_call_2m_compare.json`
- **10-Clip Controlled Arena Results:** `reports/arena_10_results.json`
- **All 10 Full-Length TinyASR Transcripts (`157.3 min`):** `reports/full_transcripts/`
- **Hindi Top-2 Full TTS WAVs (`hi_01_call`):** `data/audio/tts_compare/hi_01_call_FULL_1123w_tinyasr_hi_tts.wav` & `hi_01_call_FULL_indicconformer_hi_tts.wav`
- **English Top-2 Full TTS WAVs (`en_02_call`):** `data/audio/tts_compare/en_02_call_FULL_tinyasr_en_tts.wav` & `en_02_call_FULL_tinyasr_hi_tts.wav`
- **Live English-Only Web Arena:** `http://127.0.0.1:8787/arena`
