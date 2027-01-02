# Baatcheet — Current STT/TTS Status & Detailed Roadmap to 95%+ Hindi and 86–91%+ Code-Mixed (HI-EN)

- **Date:** `2027-01-02`
- **Budget:** Zero-budget (`INR 0`) — Kaggle `GPU T4 x2` for training & QAT export, local CPU / Android for runtime
- **Active Scope:** Strictly **Hindi (`hi`)**, **English (`en`)**, and **Code-Mixed Hindi-English (`hi-en`)**
- **Language Policy:** Strict English only (zero Hinglish)

---

## 1. Realistic Accuracy Targets (Current vs Achievable)

| Slice | Current Best (`TinyASR`) | Target After Fine-Tuning | Realistic Ceiling Note |
|---|---:|---:|---|
| **Clean Read Hindi (`FLEURS hi-IN`)** | `88.1%` *(non-empty)* / `85.5%` *(all 200)* | **`92–95%+` Word** (`96–98%` Char) | Spelling variants & spoken-vs-numeric style |
| **Code-Mixed (`hi-en`)** | `76.4%` *(2-clip Apache-2.0 ref)* | **`86–91%` Word** | Mixed Devanagari vs Latin spelling conventions |
| **Short / Single-Word Commands** | `0.0%` *(TinyASR alone)* | **`95–99%`** | Solved via oversampled FT + `IndicConformer-HI` fallback |
| **Clean English (`FLEURS en-US`)** | **`100.0%`** *(3/3)* / `98.3%` *(4-clip)* | **`>= 98–99%`** | Maintain zero regression |
| **Real Noisy Phone Calls** | No human ground-truth ref | **`88–94%`** | Human transcribers themselves disagree 5–8% on overlapping casual speech |

---

## 2. Which Model to Fine-Tune (and Why)

| Model | Role | Decision | Reason |
|---|---|---|---|
| **`Telegram TinyASR HI` (`hi-mr-ur`)** | Primary HI + HI-EN STT (`30.4 MB`, Apache-2.0) | **FINE-TUNE (`float32` -> QAT -> `.tzf.gz`)** | Officially ships trainable `checkpoints/float32/` `.safetensors`, tokenizers, Lhotse/icefall scripts, and INT4 QAT export. Preserves `44x RT` CPU speed. |
| **`Telegram TinyASR EN` (`en-es-it-pt`)** | Primary EN STT (`30.7 MB`, Apache-2.0) | **KEEP FROZEN (Regression Gate Only)** | Already `100.0%` on 3/3 FLEURS EN and `27.8x RT` on full `11.11m` call. |
| **`IndicConformer-HI 120M int8`** | Fallback HI STT (`131.3 MB`, MIT) | **KEEP FROZEN (Empty-Output Fallback)** | Zero empty drops on Hindi; catches single-word failures when `TinyASR` returns empty. |
| **`Qwen3-ASR 1.7B`** | Cloud Teacher (`3.4 GB`, Apache-2.0) | **TEACHER / PSEUDO-LABELER ONLY** | Use on Kaggle GPU for consensus pseudo-labeling of unlabeled legal audio. Never ship 3.4 GB to phone. |
| **`Whisper-Small` / `Large-v3-Turbo`** | Evaluated Baselines | **SKIP / DROP** | Weak Hindi (`24.6%` / `70.7%`), loops, foreign-script leaks, slower than realtime on CPU. |

---

## 3. Permissive Data Collection Plan (100% Legal Licenses)

| Dataset | License | Target Use | Notes / Split Rule |
|---|---|---|---|
| `addyo07/noisy-hinglish-asr` | **Apache-2.0** | Train + Dev (`hi`, `hi-en`, `en`, clean + noisy splits) | Core code-mixed & noisy speech pack! Keep Arena eval clips strictly held out. |
| `google/fleurs` (`hi_in`, `en_us`, `en_in`) | **CC-BY-4.0** | Train (`train` split only) + Locked Eval | Strictly exclude all `benchmark.jsonl` (206 clips) & `sealed.jsonl` by SHA-256 + speaker ID. |
| `spoken_digits_en_in` | **CC0-1.0** | Train (`5x–10x` oversample) + Command Suite | Fixes single-word drops (`"ten"`, `"six"`, etc.). |
| `OpenSLR-28` (RIRs & noises) | **Apache-2.0** | On-the-fly Augmentation | Simulates room echo, fan, street, and phone-mic degradation. |
| `datahiveai/hindi-conversations-sample` | **CC-BY-4.0** | Real-call dev/eval + stereo L/R check | No ground-truth ref; used for speed/purity/agreement audits (separate L/R!). |
| `latentvoice/hindi-duplex-conversations-3k-hours` | **CC-BY-4.0** | Optional Scale-Up (100–300 hrs) | Pseudo-label only high-agreement chunks (`TinyASR HI` + `Qwen3-ASR` / `IndicConformer` consensus). |

**Anti-Leakage Hygiene (Non-Negotiable):**
1. Deduplicate by **audio SHA-256** and **normalized transcript hash**.
2. Enforce **speaker-disjoint** separation between Train, Dev, and Locked Eval.
3. Keep `benchmark.jsonl` (206 clips), `sealed.jsonl` (211 clips), and Arena HI-EN eval clips **100% read-only**.

---

## 4. Targeted Error-Bucket Mining (6 Buckets)

1. **Empty Long HI Utterances** (6/200 `FLEURS` clips) -> Chunk long speech into 8–20s VAD segments during training & verify zero truncation.
2. **Single-Word & Short Commands** (`"ten"`, `"six"`, `"call"`, `"open"`, `"Hey Avi"`) -> Oversample `8x` + synthetic short-utterance padding (0.2s–0.5s silence).
3. **Code-Mixed Tech / Payment Words** (`UPI`, `GST`, `OTP`, `WhatsApp`, `mail`, `send`, `button`, `click`, `slide`, `transition`, `Play Store`, `software`) -> Oversample `5x` with consistent Latin spelling normalization.
4. **Digits, Currency, Time & Dates** (`8:30`, `15.00 UTC`, `1,25,000`, `10-15`, phone numbers) -> Standardize training labels to canonical spoken/numeric policy.
5. **Quiet / Asymmetric Stereo Phone Channels** (e.g., Speaker B RMS < 0.04) -> Random gain augmentation (`-18 dB` to `+6 dB`) + automatic stereo L/R split + peak normalization.
6. **Background Noise & Room Reverb** -> `OpenSLR-28` RIR + babble/traffic noise at `SNR 5–20 dB`.

---

## 5. Kaggle `GPU T4 x2` Fine-Tuning & QAT Export Recipe

1. **Prepare Lhotse Manifests:** Convert all curated `train` / `dev` audio to 16 kHz mono PCM16 WAV with normalized labels and exact duration filters (`0.6s <= dur <= 22.0s`).
2. **Stage 1 — Float32 Fine-Tuning (`TelegramMessenger/TinyASR` `checkpoints/float32/`):**
   - Low learning rate (`1e-4 -> 1e-5` cosine decay with warmup)
   - SpecAugment + speed perturbation (`0.9x, 1.0x, 1.1x`) + noise/RIR augmentation
   - Save checkpoints every epoch; evaluate strictly on `dev` (never `locked_eval`)
   - Early stop on stagnant `dev` WER (typically 4–8 epochs)
3. **Stage 2 — Checkpoint Averaging:** Average top 3 `dev` checkpoints to stabilize generalization.
4. **Stage 3 — Quantization-Aware Training (QAT) & Export:** Export via `TinyASR` QAT recipe to INT4 `hi-mr-ur-baatcheet.tzf.gz` (`~30–35 MB`). Verify SHA-256 checksum & reload latency on CPU.
5. **Stage 4 — Free Inference-Time Multipliers (+2–4% at 0 MB cost):**
   - Automatic dual-channel stereo L/R split (`|corr| < 0.25`)
   - Automatic `IndicConformer-HI` empty-output fallback
   - Hotword biasing (`Hey Avi`, contact names, `UPI`, `GST`, `OTP`)

---

## 6. Structured Test Case Plan (6 Suites, 60+ Checks)

| Suite | Target Focus | Minimum Count | Key Pass Criteria |
|---|---|---:|---|
| **A. Clean Hindi** | `FLEURS hi-IN` read speech, matras, nuqta, conjuncts | 200 clips (locked) | **Word Acc `>= 92%` (target `95%+`)**, **Empty drops `<= 1/200`** |
| **B. Code-Mixed HI-EN** | Real `noisy-hinglish-asr` + UI/payment terms | 50 clips (held-out) | **Word Acc `>= 86%`**, **EN-token retention `>= 90%`** |
| **C. Single-Word Commands** | Digits `0–9`, `"Hey Avi"`, `"call"`, `"open"`, `"back"` | 40 clips | **Command Exact-Match `>= 95%`** (`TinyASR` + fallback) |
| **D. Digits, Time & Currency** | Phone numbers, `8:30`, `INR`, `10-15`, dates | 30 clips | **Numeric Token EM `>= 92%`**, zero digit corruption |
| **E. Robustness & Long Calls** | Noise (`5–15 dB` SNR), reverb, quiet channel, `10m+` stereo calls | 10 calls + 20 noisy | **0 repetition loops**, **0 foreign-script leaks**, stereo L/R active |
| **F. Regression & Performance** | `tinyasr_en`, latency, pack size, memory | 10 checks | **EN `>= 98%`**, **Speed `>= 35x RT` CPU**, **Model `<= 35 MB`**, **SHA-256 verified** |

---

## 7. Strict Promote / Revert Gate (`v2 Guide §20`)

Promote `hi-mr-ur-baatcheet.tzf.gz` to production **only if ALL gates pass simultaneously** on the untouched locked eval suite:
1. Overall Hindi Word Accuracy **strictly improves** over `88.10%` non-empty / `85.45%` all-200 baseline.
2. Empty-output drop count drops from `6/200` to `<= 1/200`.
3. Code-mixed `HI-EN` Word Accuracy improves over `76.4%`.
4. Single-word command suite passes `>= 95%` (combined with fallback).
5. Zero regression on English (`tinyasr_en`), zero repetition loops, zero foreign-script leaks.
6. Size `<= 35 MB` and CPU speed `>= 35x RT`.
- **If any gate fails -> REVERT immediately** and inspect the failing error bucket before the next training round.
