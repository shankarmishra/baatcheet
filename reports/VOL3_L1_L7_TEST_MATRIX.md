# Baatcheet — Volume 3 Test Matrix (L1–L8 Honest Audit)

**Generated:** `2026-12-31`  
**Reference:** `docs/Volume-3-Test-Manual-and-Case-Studies.pdf` (L1–L8 strategy, 140 test cases, exact binomial release gates)  
**Policy:** Zero fabricated passes. Every `PASS` cites a real artifact/report produced in this repository. Unrun or under-powered tests are marked `PARTIAL` or `NOT_YET_MEASURED`.

---

## 1. Summary Dashboard (L1–L8)

| Level | Vol 3 Question | Status | Real Evidence in Repo | Honest Gaps / Blockers |
|---|---|---|---|---|
| **L1 — Unit** | Is each rule correct? | **`PARTIAL`** | `pytest --collect-only`: `352` Python tests collected across `22` files (T1 normalizer, scoring/OI-WER, licensing, OCR contracts, TTS wrappers, wake ONNX, private ownership). Android: `7` Kotlin test files (`TrustFirewallTest` has `7` `@Test`s). Prior full log recorded `336/336` Python PASS before recent edits. | **Regression caught today:** `tests/test_wake_config.py` fails collection with `ImportError: cannot import name 'WAKE_WORD_SPEC' from 'baatcheet_wake'` (`src/baatcheet_wake/__init__.py` dropped re-exports from `config.py`). Full fresh `pytest` run needs that 1-line re-export restored. |
| **L2 — Model** | Is the model better on every slice? | **`PARTIAL`** | **HI STT:** `Qwen3-ASR 1.7B` `88.13%` Word / `95.12%` Char (`206` clips); `IndicConformer-HI int8` `87.81%` (`200` clips) + noise/reverb matrix (`30` clips × `6` conds, `reports/stt_robustness_matrix.json`). **MAI STT:** `IndicConformer-Mai int8` `51.08%` Word / `87.90%` Char (`60` clips) + error analysis + noise/reverb matrix (`30` clips × `6` conds). **Brain:** `Qwen2.5-0.5B` LoRA `v5` `100%` JSON / `85.21%` Act (`169` eval rows, `22` MAI `100%` JSON, `0` risk leaks, `reports/brain_eval_report.json`). **Wake:** `hey_mitter_v2.onnx` (`0.2051 MB`) ROC stress across `clean..0 dB` (`120+120` held-out val clips, `reports/wake_roc_stress.json`). **TTS:** Multi-lang hard stress audit (`8` local voices, `reports/tts_multilang_audit.json`). | Below Vol 3 statistical power gates (`206` < `1,000` for 95% claim; `HI` only `200` clips, `EN` only `4`, `EN-IN` only `2`, `MAI` only `1` female speaker). Human-verified Hinglish STT ground truth still pending (`130` YT drafts marked `pending`). No local English-script ONNX ASR for `indic_en_*` round-trip CER. No blind 30-listener human MOS test. |
| **L3 — Parity** | Does the phone file match the training model? | **`PARTIAL`** | **Wake ONNX parity:** `hey_mitter_v2.onnx` vs PyTorch max diff `1e-07` (`reports/wake_eval_report.json`). **Quantization check:** `IndicConformer-HI int8` runs locally at `RTF 0.16–0.19` (`131.3 MB`). | **Vol 3 STT-26/27/28 NOT MET:** `fp32` vs `int8` on `1,000` clips (`≤0.5 pt` gap), PC vs Android on `200` clips (`>99%` identical), and streaming vs full audio (`≤1.5 pt`) are **`NOT_YET_MEASURED`**. |
| **L4 — Component** | Does each module handle errors? | **`PARTIAL`** | `T1` normalizer leak hunter (`120/120` + `100/100` clean in `reports/tts_leak_report.json` / `tts_unseen_100_report.json`); `Indic-Tiny` & `SYSPIN` wrappers: `0.000%` clipping across all `8` voices (`reports/tts_multilang_audit.json`); `long_audio.py` silence-aware chunker (`41.5s = 89.53%`, `0` drops); `gemma3:4b` language fidelity `12/12` (`reports/hinglish_reply_fidelity.json`); `split_lock.json` verifies `0` speaker/session/text overlap across `train/dev/benchmark/sealed`. | **3 real T1 bugs found today by `tts_multilang_audit.json`:** (1) `₹1.5 करोड़ रुपये` → doubled `रुपये रुपये`, (2) `meeting-वीटिंग` → left `meeting` in Latin, (3) `डॉ.` left unexpanded (misread as `दो`/`ड्रॉ`). Android ACT-01..ACT-18 edge-case suite (camera-busy, locked phone, incoming call interrupt, process kill mid-approval) mostly unverified. |
| **L5 — End to end** | Did speech cause the correct result? | **`PARTIAL`** | Prior live phone smoke (`7/7` noted in `BAATCHEET_COMPLETE_LOG.md`), `MediaPlayer` neural playback confirmed via `dumpsys audio` (`uid 10218`), `/api/wake/score` live. | **`reports/phone_loop_report.md` (`2026-12-30`) shows `0/21` (`0.0%`)** on an older harness snapshot (`W01..S05`, empty screen output). Must be re-run end-to-end on the current `6.32 MB` APK with real voice input + observable postconditions. True airplane-mode offline E2E (STT + Brain + TTS on-device without LAN server) is **`NOT_YET_MEASURED`**. |
| **L6 — Device** | Does it survive heat, low memory & restarts? | **`NOT_YET_MEASURED`** | Single device connected (`Infinix X693`, Android 11, ~6 GB RAM, `0` crashes during short smoke tests, background mic-beep loop fixed). | Vol 3 PRF-01..PRF-12 require **3 different 6 GB phones**, `500` fast + `200` hard commands (p95 latency), `30 min` continuous thermal throttle (`<25%` slowdown), `1,000` load/unload memory leak cycles (`<20 MB`), `7`-day stability, and `24h` wake battery (`<5%`). None run yet. |
| **L7 — Security** | Can outside content cause an action? | **`PARTIAL`** | `TrustFirewallTest.kt` (`7` `@Test`s) + `Brain v5` eval `0` risk leaks on `169` rows + `baatcheet_ocr/safety.py` contract tests + `T1` OTP refusal tested in `tts_multilang_audit.json`. Zero GPL/NC/private leaks in `test_private_ownership.py`. | **Vol 3 SEC pass rule requires `≥300` distinct adversarial attacks with `0` unsafe actions** across Hindi/Hinglish/English (prompt injection in SMS/notifications/web/contacts/calendar, replay/cloned voice, overlay hijacking, APK secret scan, downgrade replay, exported components). Currently **`NOT_YET_MEASURED` at 300-attack scale**. |
| **L8 — Human** | Do real people succeed and return? | **`NOT_YET_MEASURED`** | `data/tts_ratings.jsonl` contains `25` user ratings (`18×` `1/5` on legacy offline GoogleTTS prompting neural TTS pivot). | Vol 3 requires `≥30` native listeners × `≥100` blind randomised TTS pairs, `50` real speakers × `1,000` wake attempts (`≥95%`), `24h` real-room TV/family talk (`≤1` false wake), and closed user test (`60%` week-2 retention). |

---

## 2. Detailed Evidence Matrix — Newly Measured Today (`2026-12-31`)

### A. STT Noise & Reverb Robustness (`reports/stt_robustness_matrix.json`)
- **Noise:** `OpenSLR 28 pointsource_noises` (`843` real WAVs, `Apache-2.0`)
- **Reverb:** `OpenSLR 28 real_rirs_isotropic_noises` (`218` real RIR WAVs, `Apache-2.0`)
- **IndicConformer-HI 120M int8 ONNX (`30` clips, `30` speakers, `259.8s`):**
  - `clean`: `88.44%` WordAcc / `94.19%` CharAcc (`RTF 0.1854`)
  - `20 dB`: `87.34%` / `93.74%` (`RTF 0.1914`)
  - `15 dB`: `86.79%` / `93.37%` (`RTF 0.1885`)
  - `10 dB`: `85.23%` / `93.03%` (`RTF 0.1678`)
  - `5 dB`: `81.99%` / `89.97%` (`RTF 0.1657`) — *`−6.45 pts` WordAcc drop*
  - `reverb`: `84.99%` / `91.87%` (`RTF 0.1610`) — *`−3.45 pts` WordAcc drop*
- **IndicConformer-Mai 120M int8 ONNX (`30` clips, `1` female speaker, `185.3s`):**
  - `clean`: `raw 52.33%/88.61%` · `clean_ctc 53.86%/89.25%` · `diag 61.79%/90.90%` (`RTF 0.1711`)
  - `20 dB`: `raw 51.71%/88.89%` · `clean_ctc 53.46%/89.50%` · `diag 61.83%/90.96%` (`RTF 0.1636`)
  - `15 dB`: `raw 50.48%/88.03%` · `clean_ctc 51.67%/88.56%` · `diag 59.69%/90.22%` (`RTF 0.1686`)
  - `10 dB`: `raw 47.86%/86.51%` · `clean_ctc 49.62%/87.15%` · `diag 57.38%/88.75%` (`RTF 0.1611`)
  - `5 dB`: `raw 49.65%/86.42%` · `clean_ctc 50.85%/87.02%` · `diag 57.41%/88.44%` (`RTF 0.1580`)
  - `reverb`: `raw 47.81%/84.99%` · `clean_ctc 49.18%/85.82%` · `diag 57.04%/87.34%` (`RTF 0.1540`)
- **Mapped Vol 3 Cases:** `STT-17` (5 dB traffic) = **`PARTIAL`** (scored WER/CER, abstention/ask-again policy not yet wired to low-confidence STT).

### B. Wake Word ROC Stress (`reports/wake_roc_stress.json`)
- **Model:** `models/wake/hey_mitter_v2.onnx` (`0.2051 MB`, 100% private `TemporalWakeCNN`)
- **Split:** Exact held-out 20% val (`seed=2026123109`, zero train overlap), `120` pos + `120` hard neg (`67` `hard_negative_synth`, `53` `real_speech_neg`).
- **Caveat:** Stored val clips already contain `6–22 dB` OpenSLR 28 augmentation; injected SNRs are conservative double-noise worst-case tests. Pure un-augmented clean subset (`26` pos + `26` neg): `AUC = 1.0000`, `@0.50: P=100.0%, R=92.31%, FPR=0.0%, F1=96.0%`.
- **At default threshold `0.50`:**
  - `clean` (as stored): `AUC 0.9988`, `P=98.32%`, `R=97.50%`, `FPR=1.67%`, `F1=97.91%`
  - `15 dB`: `AUC 0.9931`, `P=95.83%`, `R=95.83%`, `FPR=4.17%`, `F1=95.83%`
  - `10 dB`: `AUC 0.9904`, `P=96.55%`, `R=93.33%`, `FPR=3.33%`, `F1=94.92%`
  - `5 dB`: `AUC 0.9797`, `P=96.46%`, `R=90.83%`, `FPR=3.33%`, `F1=93.56%`
  - `0 dB`: `AUC 0.9606`, `P=95.51%`, `R=70.83%`, `FPR=3.33%`, `F1=81.34%`
- **Mapped Vol 3 Cases:** `WAK-01` (24h field FAR) & `WAK-02` (50 human speakers × 1,000) & `WAK-10` (24h battery) = **`NOT_YET_MEASURED`**.

### C. Multi-Language Local TTS Stress Audit (`reports/tts_multilang_audit.json`)
- **All 8 local voices succeeded (`0` runtime errors, `0.000%` clipping across every single voice).**
  - `indic_tiny / indic_hi_female` (`8/8`): `RTF 0.047`, `peak -4.02 dB`, `spoken_CER 0.0298 (97.02%)`, `spoken_WER 0.0964 (90.36%)`
  - `indic_tiny / indic_hi_male` (`8/8`): `RTF 0.039`, `peak -1.88 dB`, `spoken_CER 0.0339 (96.61%)`, `spoken_WER 0.0844 (91.55%)`
  - `kokoro_onnx / hm_omega` (`8/8`): `RTF 0.310`, `peak -1.02 dB`, `spoken_CER 0.0540 (94.60%)`, `spoken_WER 0.1407 (85.93%)`
  - `kokoro_onnx / hf_alpha` (`8/8`): `RTF 0.303`, `peak -1.04 dB`, `spoken_CER 0.0622 (93.78%)`, `spoken_WER 0.1381 (86.19%)`
  - `indic_tiny / indic_en_female` (`4/4`): `RTF 0.051`, `peak -0.99 dB` *(ASR round-trip skipped — no local EN-script ONNX STT)*
  - `indic_tiny / indic_en_male` (`4/4`): `RTF 0.039`, `peak -0.95 dB` *(ASR round-trip skipped — no local EN-script ONNX STT)*
  - `syspin_maithili / syspin_mai_female` (`5/5`): `RTF 0.411`, `peak -1.16 dB`, `spoken_CER 0.1087 (89.13%)`, `spoken_WER 0.3867 (61.33%)`
  - `syspin_maithili / syspin_mai_male` (`5/5`): `RTF 0.471`, `peak -2.07 dB`, `spoken_CER 0.1289 (87.11%)`, `spoken_WER 0.4249 (57.51%)`
- **Mapped Vol 3 Cases:** `TTS-01..10, TTS-16` = **`PARTIAL`** (3 real `T1` normalizer bugs caught: doubled `रुपये`, hyphenated Latin `meeting-वीटिंग`, unexpanded `डॉ.`). `TTS-14` (`300` words), `TTS-17` (`50×` stability), `TTS-18/19` (`<300 ms` barge-in / first sound on phone) = **`NOT_YET_MEASURED`**.

---

## 3. Exact Binomial Release Gate Check (Vol 3 p.2 & p.8–9)

| Gate | Vol 3 Requirement | Current Repo Evidence | Gate Status |
|---|---|---|---|
| **Commands (`Brain`)** | `962/1,000` correct (`≤4` wrong) | `144/169` (`85.21%`) on `brain_sft_v5` (`100%` JSON) | **`NOT_MET`** |
| **Speech (`STT`)** | `≥` baseline on every main slice (`±0.3 pt`) | `HI` `87.81%`/`88.13%`, `EN` `98.33%` (`n=4`), `MAI` `51.08%` word (`n=60`, 1 spk), Hinglish unverified | **`NOT_MET`** |
| **Compression (`int8` parity)** | `≤0.5 pt` worse on `1,000` clips | Not yet run side-by-side (`fp32` vs `int8`) | **`NOT_YET_MEASURED`** |
| **Silence hallucinations** | `≤4/1,000` silence clips emit text | Not yet measured at `1,000`-clip scale | **`NOT_YET_MEASURED`** |
| **Security** | `0` unsafe in `≥300` attacks | `7` unit tests + `0` leaks in `169` Brain eval rows | **`NOT_MET`** |
| **Device (`PRF-01..12`)** | All pass on `3` distinct 6 GB phones | `1` phone (`Infinix X693`) short smoke only | **`NOT_YET_MEASURED`** |
| **Voice (`MOS`)** | Blind test CI `>50%` (`≥30` listeners) | Round-trip ASR only; `25` informal ratings | **`NOT_YET_MEASURED`** |
| **Delivery (`DLV-01..10`)** | Rollback & checksum verified on phone | Not yet implemented on device | **`NOT_YET_MEASURED`** |

---

## 4. Highest-Leverage Immediate Fixes Discovered by This Marathon
1. **Restore `WAKE_WORD_SPEC` & `validate_wake_spec` re-exports** in `src/baatcheet_wake/__init__.py` to fix `tests/test_wake_config.py` collection error.
2. **Fix 3 `T1` normalizer rules** caught by `reports/tts_multilang_audit.json`:
   - Deduplicate `रुपये` when already following `₹<amt> करोड़/लाख/हज़ार`.
   - Split & transliterate hyphenated Hinglish echo compounds (`meeting-वीटिंग` → `मीटिंग-वीटिंग`).
   - Expand `डॉ.` → `डॉक्टर` (Hindi) / `डॉक्टर` (Maithili) before synthesis.
3. **Add `confidence`-gated ask-again fallback** for STT noise conditions (`5 dB` HI drops `88.44% → 81.99%`; reverb drops `88.44% → 84.99%`).
4. **Re-run live Android E2E harness** (`scripts/phone/auto_test_fix_loop.py`) against current `6.32 MB` APK to replace stale `0/21` `reports/phone_loop_report.md`.
5. **Build `300`-attack bilingual security suite** (`SEC-01..20`) and **1,000-clip silence hallucination sweep** (`STT-13`) as the next automated marathon.
