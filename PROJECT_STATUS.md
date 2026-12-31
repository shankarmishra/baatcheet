# Project Status — Baatcheet ("Hey Mitter")

> Canonical status ledger following `docs/v2_blueprints/Baatcheet_Hey_Mitter_Complete_Engineering_Playbook.pdf` §19.  
> **Ownership:** 100% private (`baatcheet_stt_private: true`, `baatcheet_tts_private: true`, `baatcheet_brain_private: true`, `m9_public_release: false`).

- **Last updated:** `2026-12-31` (P0 Governance & Audit pass)
- **Repository commit:** `9f2eee3` (branch: `main`; uncommitted files present — see `docs/PHASE_00_PROJECT_AUDIT.md`)
- **Current phase:** **P0 — Governance, Audit & Data Rights** (alongside Wave 1 parallel work in `docs/BAATCHEET_V2_MASTER_EXECUTION_PLAN.md`)
- **Build status:** Android `power` debug APK built (`android/app/build/outputs/apk/power/debug/app-power-debug.apk`, `6.32 MB`, `2026-12-31 17:01:57`); `standard` debug APK built (`7.28 MB`, `2026-12-31 09:29:44`). Build was NOT re-executed during this P0 documentation audit.
- **Test status:** *Not re-run during this docs-only P0 audit.* Prior verified suite documented in `README.md` (`338` + `3` wake ONNX tests) and Android (`7/7` unit tests in master plan).

## Verified working
- **STT (Cloud baseline — `Qwen/Qwen3-ASR-1.7B`, `Apache-2.0`, Kaggle Tesla T4 ×2):** `benchmark.jsonl` (`206` clips, SHA-256 `f9adc4756f381e4d8c9b8e5cf321c3a03dd3adcb77352cf02e461cca1a9f1916`) — `88.13%` word accuracy (`wer: 0.1187`) / `95.12%` char accuracy (`cer: 0.0488`) with `auto-lang` (`+6.94 pts` over v2 forced Hindi `81.19%`). Slices: `en` (`4` clips) `98.33%`, `en-in` (`2` clips) `100.0%`, `hi` (`200` clips) `87.80%`. Source: `reports/accuracy_report.json` (`2026-12-30T20:21:44Z`).
- **STT (Local CPU / ONNX — `IndicConformer-HI 120M int8`, `MIT`):** `models/stt/indicconformer_hi_onnx/model.int8.onnx` (`137,677,313` bytes / `131.30 MiB` / `137.68 MB` decimal) — `200` clips: `87.81%` word accuracy (`wer: 0.1219`), `94.88%` char accuracy (`cer: 0.0512`), `RTF 0.1919`; `41.5s` long clip: `89.53%` word accuracy (`cer: 0.0592`). Source: `reports/accuracy_report.json`.
- **STT (Local CPU / ONNX — `IndicConformer-Mai 120M int8`, `MIT`):** `models/stt/indicconformer_mai_onnx/model.int8.onnx` (`137,677,313` bytes / `131.30 MiB` / `137.68 MB` decimal) — `60` clips (`374.36s` audio, `83.04s` infer, `RTF 0.2218`): raw NFC+nukta `51.08%` word accuracy (`wer: 0.4892`), `87.90%` char accuracy (`cer: 0.1210`). Error analysis (`reports/maithili_error_analysis.json`) isolates `18` CTC doubled-matra occurrences (`ाा:8, ीी:5, िि:3, िी:2`), `62` dropped spaces (`space_del`), and `25` `ं→्` (`U+0902 → U+094D`) substitutions.
- **STT (Cloud baseline — `openai/whisper-large-v3-turbo`, `MIT`):** `206` clips on Kaggle Tesla T4 — `70.54%` word accuracy (`wer: 0.2946`), `88.94%` char accuracy (`cer: 0.1106`); slices: `en` (`4`) `98.33%`, `en-in` (`2`) `0.0%`, `hi` (`200`) `70.69%`. Source: `reports/whisper_turbo_eval.json`.
- **Brain (Fine-tuned — `Qwen/Qwen2.5-0.5B-Instruct` LoRA v5, `Apache-2.0`):** Kaggle `notebooka5ce722bd9` Version #14 (`GPU T4 ×2`, `1790.8s`), `brain_sft_v5.jsonl` (`1,125` total: `956` train / `169` eval, incl. `125` chats from `Bansal123/maithili-instruction-tuning`, `MIT`), `8,798,208` trainable params (`1.7497%`). Unseen eval (`169` rows): `valid_json_pct: 100.0%` (base `0.0%`), `action_accuracy_pct: 85.21%` (base `0.0%`; v3 `71.11%`; v4 `84.67%`), `mai_eval: 22`, `mai_json_pct: 100.0%` (base `0.0%`), `risk_leaks: 0`. Source: `reports/brain_eval_report.json` (`2026-12-31T04:35:49Z`).
- **Wake Word (`baatcheet_wake_hey_mitter_v2`, 100% Private):** `TemporalWakeCNN`, `53,201` params, `models/wake/hey_mitter_v2.onnx` (`215,056` bytes / `0.2051 MiB`), `0.451 ms/window` CPU, `onnx_vs_torch_max_diff: 1e-7`. Split: `1,720` train / `430` val (`1,050` pos / `1,100` neg). At `@0.50`: `Acc 98.37%`, `Prec 98.10%`, `Rec 98.57%`, `FPR 1.82%`, `F1 98.34%` (vs v1 `F1 81.99%`, `FPR 34.09%`). At `@0.78`: `Acc 97.21%`, `FPR 0.45%`, `F1 97.07%`. At `@0.90`: `Acc 96.05%`, `Prec 100.0%`, `Rec 91.90%`, `FPR 0.0%`, `F1 95.78%`. Source: `reports/wake_eval_report.json` (`2026-12-31T04:19:39Z`).
- **Clean Manifest Hygiene:** Active STT manifests contain zero `youtube_cc_by` items (`train.jsonl`: `1,292`, `dev.jsonl`: `191`, `benchmark.jsonl`: `206`, `sealed.jsonl`: `211` — strictly `fleurs_hi_in`/`fleurs_en_us` `CC-BY-4.0` + `spoken_digits_en_in` `CC0-1.0`).
- **Local TTS Models on Disk:** `indic_tiny_tts_hindi` (`100.14 MB` dec), `indic_tiny_tts_english` (`100.13 MB` dec), `kokoro_onnx` (`88.13 MB` dec), `syspin_maithili_female` (`333.29 MB` dec), `syspin_maithili_male` (`333.29 MB` dec). Note license caveats in `docs/DATA_RIGHTS_REGISTER.md`.
- **Governance Docs (P0):** `PROJECT_STATUS.md`, `docs/DATA_RIGHTS_REGISTER.md`, `docs/PHASE_00_PROJECT_AUDIT.md`, `docs/TRANSCRIPTION_GUIDELINES.md`.

## In progress
- **P0 Governance & Rights Enforcement:** Complete initial docs created; next step is enforcing `HOLD` status in code/config (`data/registry/sources.json` and data collectors) and removing `youtube_cc_by` from automated acquisition until per-URL rights evidence exists.
- **P1 Brain v6 (`brain_sft_v6.jsonl`, `1,541` rows):** Dataset manifest on disk; notebook `notebooks/brain/baatcheet_brain_kaggle_v6.ipynb` prepared for Kaggle `T4 ×2`.
- **P2 Offline OCR Engine:** Not yet implemented (`tesseract=missing`, `paddleocr=missing`; `cv2 5.1.0`, `PIL 11.3.0`, `onnxruntime 1.32.0` installed).
- **P3 Android Capability Registry & Verifier:** Planned wrapper around `AndroidActionExecutor.kt` (no `CapabilityDescriptor` / `ActionVerifier` observed yet).

## Blockers
- **Real human-mic wake-word FAR/FRR unmeasured:** `wake_eval_report.json` caveat explicitly states val split uses synthetic TTS + real speech + OpenSLR 28 noise; real human-mic field FAR on device is `null` / not measured.
- **`youtube_cc_by` rights gate (`HOLD`):** `130` clips in `data/manifests/pending_hinglish_queue.jsonl` (`129` `draft_indic_awaiting_consensus`, `1` `empty_audio`) lack per-URL written reuse permission / verified official download route and human verification.
- **ADB device disconnected during audit:** `adb devices` returned an empty list; on-device verification not performed in this session.
- **OCR engines missing locally:** `tesseract` CLI, `pytesseract`, and `paddleocr` are not installed on the local Windows host.
- **No true airplane-mode on-device LLM/STT/TTS/Wake bundle in Android app yet:** App currently integrates via `VoiceLabClient.kt` over LAN (`INTERNET` permission); no bundled ONNX Runtime Android or `llama.cpp` JNI dependencies in `android/app/build.gradle.kts`.
- **`Qwen3-ASR 1.7B` LoRA V5 reverted:** Post-finetune (`588` ok_steps, `74` opt_steps) scored `87.80%` word / `94.36%` char (`-0.33` word pts, `-0.76` char pts vs `88.13%` baseline; HI dipped `87.80% → 87.43%`). Reverted per v2 Guide §20.
- **`IndicConformer` post-finetune unmeasured:** `post_finetune.status: "runtime_unavailable_local_cpu"`, all post-finetune metrics `null`.

## Known defects
- **P1 / Data Rights:** `src/baatcheet_stt/data/license_policy.py` still lists `CC-BY-YOUTUBE` in `ALLOWED_LICENSES` while governance holds `youtube_cc_by` pending per-URL rights verification.
- **P1 / License Hygiene:** `models/tts/indic_tiny_tts_english/LICENSE.md` and `indic_tiny_tts_hindi/LICENSE.md` specify `indic_tiny_tts/textnorm/_data/romanised/` is **`CC-BY-SA-4.0`** (share-alike, banned by repo policy). Must not be bundled/redistributed.
- **P2 / Maithili STT:** `IndicConformer-Mai` exhibits `18` doubled-matra artifacts in `60`-clip benchmark (`0` in reference), `62` dropped postposition spaces (`14.38%` of char edits), and `25` `ं→्` panchama-varna substitutions (`reports/maithili_error_analysis.json`).
- **P2 / Manifest Metadata:** `data/manifests/maithili_benchmark.jsonl` (`60`) and `maithili_chat_mit.jsonl` (`125`) lack explicit `transcript_status` / `verification_status` fields (`unspecified`).
- **P2 / Voice Consent Gap:** `models/tts/indic_tiny_tts_english/LICENSE.md` notes `"Speaker consent for voice-model release is not documented by the source"` for SYSPIN/LIMMITS 2024.
- **P2 / Local Checkpoint License Files:** `models/tts/syspin_maithili_female/` and `models/tts/syspin_maithili_male/` have no bundled `LICENSE` file inside the directories.
- **P3 / Untracked Files:** `data/correction_logs/`, `data/registry/`, `data/tts_ratings.jsonl`, `notebooks/tts/baatcheet_tts_kaggle_maithili_parler.ipynb`, `pyproject.toml`, and `reports/*.png` / `lab_ui.xml` / `overnight_progress.jsonl` are untracked in git.

## Latest measurements
| Component / Model | Device | Metric | Value | Status / Notes |
|---|---|---|---|---|
| `Qwen/Qwen3-ASR-1.7B` baseline (`auto-lang`) | Kaggle T4 ×2 | Word / Char Acc (`206` clips) | `88.13%` / `95.12%` (`wer 0.1187`, `cer 0.0488`) | Measured (`accuracy_report.json`) |
| `Qwen/Qwen3-ASR-1.7B` LoRA V5 | Kaggle T4 ×2 | Word / Char Acc (`206` clips) | `87.80%` / `94.36%` (`wer 0.1220`, `cer 0.0564`) | **Reverted** (HI `-0.37 pts`) |
| `IndicConformer-HI 120M int8` ONNX | Local CPU | Word / Char Acc (`200` clips) | `87.81%` / `94.88%` (`RTF 0.1919`, `137.68 MB` dec) | Measured (`accuracy_report.json`) |
| `IndicConformer-HI` post-finetune | Local CPU | Word / Char Acc | `null` | `runtime_unavailable_local_cpu` |
| `IndicConformer-Mai 120M int8` ONNX | Local CPU | Word / Char Acc (`60` clips) | `51.08%` / `87.90%` (`RTF 0.2218`, `137.68 MB` dec) | Raw NFC+nukta (`maithili_stt_benchmark.json`) |
| `IndicConformer-Mai` diagnostic norm | Local CPU | Clitic+panchama WER / nospace CER | `0.4007` (`59.93%` W) / `0.1005` (`89.95%` C) | Diagnostic only, NOT headline raw |
| `Whisper-Large-v3-Turbo` | Kaggle T4 | Word / Char Acc (`206` clips) | `70.54%` / `88.94%` (`en-in 0.0%` on 2 clips) | Measured (`whisper_turbo_eval.json`) |
| `Qwen2.5-0.5B-Instruct` LoRA v5 | Kaggle T4 ×2 | JSON / Action / MAI JSON (`169` eval) | `100.0%` / `85.21%` / `100.0%` (`22/22`, `0` leaks) | Measured (`brain_eval_report.json`) |
| `TemporalWakeCNN v2` ONNX (`0.2051 MiB`) | Local CPU | F1 / Acc / FPR `@0.50` (`430` val) | `98.34%` / `98.37%` / `1.82%` (`0.451 ms/win`) | Synthetic+real+SLR28 val; field FAR `null` |
| Offline OCR Engine | N/A | CER / WER / Latency | `null` | Not implemented |
| Personal Vision / Gallery Search | N/A | Recall@K / Latency | `null` | Not implemented |
| Android Peak RAM / Battery / Thermal | Infinix X693 | RAM / Battery / Thermal | `null` | Not measured |
| Native-speaker TTS blind MOS | N/A | MOS (1–5) | `null` | Not measured |

## Decisions
- **Hold `youtube_cc_by` immediately:** Per `Baatcheet_Audio_Data_Acquisition_and_AI_Agent_Guide.pdf` §3, stop arbitrary YouTube downloading/ripping; keep `130` existing drafts quarantined in `pending_hinglish_queue.jsonl` (alternative: continuing automated scraping — rejected due to YouTube ToS / rights risk).
- **Revert `Qwen3-ASR 1.7B` LoRA V5:** Keep `88.13%` baseline because HI regressed `-0.37 pts` (`87.80% → 87.43%`) (alternative: promote V5 for EN `98.33% → 100.0%` — rejected per v2 Guide §20).
- **Exclude `en_F` / `en_M` (`SPRINGLab/IndicTTS-English`) and all NC/SA/GPL/private assets:** Use `en_lim_F` / `en_lim_M` (`CC-BY-4.0`) instead (see `docs/TTS_CLEAN_CORPUS_PLAN.md`).
- **Keep raw Maithili metrics primary:** Report raw NFC+nukta `WER 0.4892` (`51.08%`) alongside diagnostic spacing/panchama-varna metrics (`WER 0.4007`) — never hide raw errors behind aggressive normalization.
- **Zero fabricated metrics / zero silent cloud fallback:** Unmeasured items remain `null` until actually tested on target hardware or locked splits.

## Next three tasks
1. Update `src/baatcheet_stt/data/license_policy.py` and `data/registry/sources.json` to programmatically enforce `HOLD` on `youtube_cc_by` and ensure `indic_tiny_tts/textnorm/_data/romanised/` (`CC-BY-SA-4.0`) is never packaged.
2. Execute **P1 (`Brain v6`)** (`notebooks/brain/baatcheet_brain_kaggle_v6.ipynb`, `1,541` rows) and **P2 (`src/baatcheet_ocr/` vertical slice)** + install/benchmark `tesseract` (`Apache-2.0`) or `paddleocr` (`PP-OCRv5`).
3. Implement **P3 (`CapabilityRegistry.kt`, `TaskState.kt`, `ActionVerifier.kt`)** in `android/` and reconnect `Infinix X693` via ADB for real-device voice/wake testing and baseline RAM/latency profiling.

## Release readiness
- [ ] Tests pass (not re-run in this P0 docs-only pass; prior run documented in `README.md`)
- [ ] Offline path verified (airplane-mode on-device STT/LLM/TTS/Wake/OCR not yet bundled in Android APK)
- [ ] Privacy/security reviewed (`youtube_cc_by` `HOLD` & `CC-BY-SA-4.0` romanised subdir flagged; full threat model pending)
- [ ] Documentation current (P0 governance docs added; `CAPABILITY_REGISTRY.md`, `PRIVACY_AND_SECURITY.md`, `ANDROID_COMPATIBILITY.md`, `BUILD_AND_RELEASE.md` still pending)
