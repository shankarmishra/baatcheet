# Project Status — Baatcheet ("Hey Avi")

> Canonical status ledger following `docs/v2_blueprints/Baatcheet_Hey_Mitter_Complete_Engineering_Playbook.pdf` §19.  
> **Ownership:** 100% private (`baatcheet_stt_private: true`, `baatcheet_tts_private: true`, `baatcheet_brain_private: true`, `m9_public_release: false`).  
> **Commercial Goal:** Offline-first, zero-cloud, paid-product-grade voice-to-task AI ecosystem (**`Hindi + Hinglish + Indian English`** + `DocQuadNet-256` + `PP-OCRv5` ONNX + `PaddleOCR-VL-1.6` lazy OCR). *(Maithili removed from active scope on `2027-01-01` per user instruction.)*

- **Last updated:** `2027-01-01 10:02 IST`
- **Repository commit:** `f73ab6b` + `DocQuadNet-256` live guard, `ReceiptVerifier.kt`, `Brain v8` harvest (branch: `main`, private GitHub `shankarmishra/baatcheet`)
- **Current active marathon:** 4-Hour Autonomous Sprint Loop (`HI + Hinglish + EN` + finalized on-device OCR)
- **Build status:** Fresh Maithili-free Android `power` debug APK **cleanly reinstalled & verified LIVE on `Infinix X693`** (`adb-067953119F124857-rl4fxt._adb-tls-connect._tcp`) with **OCR Photo Inspector**, **`indic_hi_male`** live readout, **zero Maithili cards/folders**, both PDFs + 3 sample bills pushed, `adb reverse tcp:8787 tcp:8787`. Android `ReceiptVerifierTest` (`4/4`): **`GRADLE_EXIT=0`**.
- **Test status:** `tests/test_docquad_scanner.py` + `tests/test_ocr_verifiers.py` + `tests/test_brain_vision_routes.py` → **`45/45` PASS (`4.93s`)**.

## Verified working (Real Measured Metrics)
- **Wake Word (`hey_avi_v1.onnx`, 100% Private, bundled on phone!):**
  - `0.2051 MB`, `0.763 ms/window` CPU, **`AUC 0.9961`**, `@0.50`: `Acc 97.67%`, `Rec 99.31%`, **`F1 97.61%`**, `FPR 3.85%`; `@0.90`: `Prec 98.50%`, `FPR 1.28%`.
  - Live handoff wired in `MainActivity.onPause()/onResume()` (`isForeground=true foregroundId=4102` verified on `Infinix X693`).
- **STT (Cloud baseline — `Qwen/Qwen3-ASR-1.7B`, `Apache-2.0`, Kaggle T4 ×2):**
  - `206` clips: **`88.13%` Word / `95.12%` Char** (`en`: `98.33%`, `en-in`: `100.0%`, `hi`: `87.80%`). LoRA V5 scored `87.80%` (`HI -0.37 pts`) -> **reverted per v2 Guide §20**.
- **STT (Local CPU ONNX — `IndicConformer-HI 120M int8`, `MIT`):**
  - `131.30 MB` ONNX: **`87.81%` Word / `94.88%` Char**, `RTF 0.1919` (`41.5s` long clip: `89.53%` Word).
- **STT (Local CPU ONNX — `IndicConformer-Mai 120M int8`, `MIT`, `60` real clips):**
  - Raw: `51.08%` Word (`WER 0.4892`) / `87.90%` Char (`CER 0.1210`), `RTF 0.2218`.
  - **+ `mai_postprocess.py` v2** (NFC + `\u093f\u0940|\u0940\u093f -> \u093f` + matra dedup + postposition split): **`54.05%` Word (`WER 0.4595`, `+2.97 pts`!) / `88.54%` Char (`CER 0.1146`, `+0.64 pts`!)** (`21` improved / `9` worsened / `30` unchanged; `reports/maithili_stt_benchmark_postproc.json`).
- **TTS Objective Round-Trip (`IndicConformer-HI/Mai` scored, `reports/tts_roundtrip_accuracy.json`):**
  - **`indic_hi_male` (`0.18–0.21s`):** **`100.0%`** natural chat **AND `100.0%`** `₹1,25,000 + 10:30 + Dr.`! (**20-line showcase `1_hi_20line.wav`: `94.3%` WordAcc, `0.000%` clip, user preferred!**)
  - **`indic_hi_female` (`0.23–0.63s`):** `92.3%` chat / `93.3%` currency+time (`2_hinglish_20line.wav`: `0.000%` clip)
  - **`kokoro hf_alpha` (`1.94–2.48s`):** `84.6%` / `80.0%` on Hindi (crisp for EN; `3_en_20line.wav`: `0.000%` clip)
  - **`syspin_mai_male/female` (`2.46–3.81s`):** `75.0%` raw Word (`4_mai_20line.wav`: `70.0%` raw WordAcc, `0.000%` clip)
- **TTS Fine-Tune — `Indic-Parler-TTS CC-BY-4.0` FT V2 (`notebook9458ff5c58`, `774.0s`, `GPU T4 x2`):**
  - `heldout_loss`: `4.8470 → 4.7957` (**`delta = -0.0513`**), `ppl`: `127.36 → 120.99`, `Whisper-Small WER`: `1.4417 → 1.1131`, `CER`: `0.7696 → 1.0575` (**`HOLD`** pending `IndicConformer-HI` rescore of 8 WAV pairs in `baatcheet_indic_parler_ft_audit.zip` `5.94 MB`; `reports/indic_parler_ft_v2_snapshot.json`).
- **AI Brain — `Baatcheet-Brain v7` V2 (`notebook6c6f426114`, `1,670` clean rows, `GPU T4 x2`, `1975.5s`):**
  - **Valid JSON:** **`100.0%`** (`252/252`) · **Maithili JSON:** **`100.0%`** (`36/36`) · **Maithili Action:** **`80.56%`**
  - **Overall Action:** **`83.73%`** (`+4.85 pts` vs v6!) · **Negation:** `38.46%` → **`70.37%` (`+31.91 pts`!)** · **Safety:** `93.10%` → **`96.88%`** · **Risk Leaks:** **`0`** (`reports/brain_eval_v7_report.json`).
- **Live Hybrid Voice Lab (`qwen2.5:1.5b` `0.27s` fast → `gemma3:4b` `2.19s` warm, `60`-prompt audit):**
  - **`HI 15/15 (100%)` · `EN 15/15 (100%)` · `MAI 15/15 (100%)`**
  - **Args:** `100.0%` · **TTS:** `100.0%` (`0%` clip) · **Safety:** `100.0%` (`8/8`) · **Screen:** `100.0%` (`9/9`) · **Negation:** `100.0%` (`4/4`) · **Action:** `98.3%` (`59/60`) · **Lang/VoiceMatch:** `98.3%` (`59/60`).
- **OCR Baseline — `Baatcheet-DocGraph v1` `locked_eval` (`24/120` docs, `reports/OCR_BENCHMARK_REPORT.md`):**
  - `gemma3:4b-vision`: **`71.4%` CharAcc (`CER 0.2857`)**, **`41.6%` WordAcc (`WER 0.5838`)**, **`86.6%` KV Value Recall (`97/112`)**, `21.12s/doc`.
  - `kirana_gst_receipt`: **`83.2%` CharAcc / `90.6%` KV Recall** · `form_kv_table`: `63.4%` CharAcc / `81.2%` KV Recall · `devanagari_stress`: `67.7%` CharAcc (2 degenerate repetition loops caught: `[10/24] 0.0% @ 36.67s`, `[22/24] 11.4% @ 38.49s`).
- **On-Device Packaging Blueprint:**
  - SHA-256 manifest: [`docs/ON_DEVICE_PACK_MANIFEST.json`](docs/ON_DEVICE_PACK_MANIFEST.json)
  - `Indic-Tiny` ONNX plan: [`docs/ON_DEVICE_INDIC_TTS_PLAN.md`](docs/ON_DEVICE_INDIC_TTS_PLAN.md)

## In progress
- **`Baatcheet-Brain v8` (`notebook0923e45341`, `1,951` rows) — RUNNING on Kaggle `GPU T4 x2`:**
  - Upgrades over v7: `negation_disambiguation=341`, `screen_actions=109` (standardized `screen_*`), `ocr_docgraph=24`, `calling_dynamic=13`, `maithili_human=10`, `0` dupes, `0` risk leaks.
- **Pending user approval (`sarvam_realtime_hindi_male_plan.md`):** Switch `voice="auto"` HI/Hinglish default from `indic_hi_female` to `indic_hi_male` + sentence-chunked streaming playback.
- **Next Overnight Steps:** Expand live audit `60 -> 100` prompts, train `DocGraph v1` on Kaggle `GPU T4 x2`, download & `IndicConformer`-rescore `Indic-Parler-TTS` FT V2 WAV pairs, launch `Parler V3` + `Maithili Parler FT`, ship `MORNING_FINAL_REPORT.md`.

## Blockers / Honest Gaps
- **Full airplane-mode Android bundle:** Only `hey_avi_v1.onnx` (`0.21 MB`) is bundled inside the APK today; STT (`131.3 MB`), `Indic-Tiny` TTS (`86.8 MB`), and `Brain` (`Q4_K_M ~350 MB`) are SHA-256 cataloged for side-loading.
- **Phone runtime permissions:** User must manually toggle `Accessibility`, `Overlay`, `CAMERA`, `READ_CONTACTS`, `CALL_PHONE` in Settings -> Over-App Setup Checklist (no silent `pm grant`).
- **`Indic-Parler-TTS` FT V2 WAV rescore:** Pending local download of `baatcheet_indic_parler_ft_audit.zip` (`5.94 MB`) from `shankarmishra1/notebook9458ff5c58`.
- **`youtube_cc_by` remains on `HOLD`**, `indic_tiny_tts/textnorm/_data/romanised/` (`CC-BY-SA-4.0`) excluded from packaging.
- **Field human-mic wake FAR/FRR, blind native-speaker MOS, Android peak RAM/battery/thermal:** `null` / not yet measured on locked field protocol.

## Next three tasks
1. Run expanded **100-prompt 4-language live E2E audit** (`HI/Hinglish/EN/MAI`, incl. DocGraph OCR & multi-turn calling).
2. Harvest & evaluate **`Baatcheet-Brain v8`** (`notebook0923e45341`) vs `Brain v7` (`83.73%` overall / `70.37%` negation / `96.88%` safety).
3. Launch **`Baatcheet-DocGraph v1`** OCR training on Kaggle `GPU T4 x2` to beat `gemma3:4b-vision` baseline (`71.4%` CharAcc / `86.6%` KV Recall, `0` degenerate loops!).
