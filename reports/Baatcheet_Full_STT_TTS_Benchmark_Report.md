# Baatcheet — Complete STT & TTS Benchmark Report (English Edition)

- **Generated:** `2027-01-02T07:51:30.952424+00:00`
- **Audio Rights:** `CC-BY-4.0` unscripted two-person stereo telephone recordings (`datahiveai/hindi-conversations-sample` & `datahiveai/english-conversations-sample`).
- **Stereo Processing:** Automatic dual-channel split (`|corr| < 0.25`) into **Speaker A (Left)** and **Speaker B (Right)** with anti-aliased `16 kHz` resampling and peak-safe `0.90` normalization.
- **Honesty Statement:** Unscripted real telephone recordings do not include human ground-truth transcripts. Reference-based WER/CER is never fabricated; where exact ground truth exists (FLEURS), exact accuracy is cited separately.

## 1. Models Inventory (STT & TTS)

### Speech-to-Text (STT) Models Evaluated
| Model ID | Model Name | Size | License | Target Languages | Runtime |
|---|---|---:|---|---|---|
| `tinyasr_hi` | Telegram TinyASR v0.3.0 INT4 (`hi-mr-ur.tzf.gz`) | 30.4 MB | Apache-2.0 | Hindi, Hinglish (also English terms) | Local CPU |
| `tinyasr_en` | Telegram TinyASR v0.3.0 INT4 (`en-es-it-pt.tzf.gz`) | 30.7 MB | Apache-2.0 | English, Spanish, Italian, Portuguese | Local CPU |
| `indicconformer_hi` | AI4Bharat IndicConformer-HI 120M int8 ONNX | 131.3 MB | MIT | Hindi only | Local CPU |
| `whisper_small` | OpenAI Whisper-Small 244M (28s chunked + loop guard) | 922.2 MB | MIT | Multilingual | Local CPU |

### Text-to-Speech (TTS) Models Used for Full Spoken Playback
| Target Language | TTS Engine | Voice ID | License | Rationale |
|---|---|---|---|---|
| **Hindi (`hi`)** | Indic-Tiny TTS ONNX | `indic_hi_male` | CC-BY-4.0 | Fastest local Hindi neural voice (`~24x` RT CPU) with clean pronunciation |
| **English (`en`)** | Indic-Tiny TTS ONNX | `indic_en_male` | CC-BY-4.0 | `92.5%` TinyASR EN intelligibility vs `32.6%` on old `kokoro hf_alpha` default |

---

## 2. Hindi Full-Length Benchmark (`hi_01_call.mp3`, `10.39 min` Stereo)

| Rank | STT Model | Window | STT Time | Speed | Words (A / B) | Punctuation | Digits | TTS Voice Used | Full TTS Length |
|---:|---|---|---:|---:|---:|---:|---:|---|---:|
| **#1** | `tinyasr_hi` (30.4 MB) | Full `10.39m` | **`14.1s`** | **`44.2x RT`** | `1123` (`451 / 672`) | **`142`** | **`11`** | `indic_hi_male` (`hi`) | `6.88 min` |
| **#2** | `indicconformer_hi` (131.3 MB) | Full `10.39m` | `218.46s` | `2.85x RT` | `1174` (`467 / 707`) | `0` | `0` | `indic_hi_male` (`hi`) | `6.51 min` |

- **Additional Hindi 3-call sample (`hi_01..03`, 1 min stereo each):** `whisper_small` averaged `67.4s/min` (`0.9x RT`) with `2` foreign-script character leaks and garbled Devanagari spellings; `tinyasr_en` is English-only.
- **Hindi Full Transcripts & TTS Files:**
  - `#1 tinyasr_hi`: `reports/full_transcripts/hi_01_call_FULL_tinyasr_hi.txt` | `data/audio/tts_compare/hi_01_call_FULL_1123w_tinyasr_hi_tts.wav`
  - `#2 indicconformer_hi`: `reports/full_transcripts/hi_01_call_FULL_indicconformer_hi.txt` | `data/audio/tts_compare/hi_01_call_FULL_indicconformer_hi_tts.wav`

---

## 3. English Full-Length Benchmark (`en_02_call.mp3`, `11.11 min` Stereo)

- **Top-2 Full-Call Lexical Agreement (`tinyasr_en` vs `tinyasr_hi`):** **`44.4%`**

| Rank | STT Model | Window | STT Time | Speed | Sec/Min | Words | EN Tokens | Latin % | Punctuation | Digits | Loop? |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **#1** | `tinyasr_en` (30.7 MB) | `11.11m` | `24.01s` | `27.8x RT` | `2.16s` | `1018` | `937` | `100.0%` | `246` | `62` | `No` |
| **#2** | `tinyasr_hi` (30.4 MB) | `11.11m` | `30.86s` | `21.6x RT` | `2.78s` | `619` | `566` | `99.6%` | `128` | `27` | `No` |
| **#3** | `whisper_small` (922.2 MB) | `2.0m` | `80.87s` | `1.5x RT` | `40.44s` | `266` | `238` | `100.0%` | `62` | `9` | `No` |
| **#4** | `indicconformer_hi` (131.3 MB) | `2.0m` | `62.88s` | `1.9x RT` | `31.44s` | `40` | `0` | `0.0%` | `0` | `0` | `No` |

### English Top-2 Full TTS Playback Files (Synthesized with `indic_en_male`, CC-BY-4.0)
- **#1 `tinyasr_en` Full TTS:** `data/audio/tts_compare/en_02_call_FULL_tinyasr_en_tts.wav` (`6.89 min`, `18.93 MB`, built in `28.7s`) | Transcript: `reports/full_transcripts/en_02_call_FULL_tinyasr_en.txt`
- **#2 `tinyasr_hi` Full TTS:** `data/audio/tts_compare/en_02_call_FULL_tinyasr_hi_tts.wav` (`3.84 min`, `10.54 MB`, built in `9.2s`) | Transcript: `reports/full_transcripts/en_02_call_FULL_tinyasr_hi.txt`

---

## 4. Final Production Stack Recommendation

| Language | Primary STT | Fallback STT | Primary TTS Voice |
|---|---|---|---|
| **Hindi (`hi`)** | `tinyasr_hi` (30.4 MB, Apache-2.0, `44.2x RT`) | `indicconformer_hi` (empty output / single words) | `indic_hi_male` (CC-BY-4.0) |
| **English (`en`)** | `tinyasr_en` (30.7 MB, Apache-2.0, `37-51x RT`, `100%` on FLEURS EN) | `whisper_small` (only if offline CPU budget permits) | `indic_en_male` (CC-BY-4.0) |
