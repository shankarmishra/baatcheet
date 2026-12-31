# Baatcheet v2 Blueprints — Complete Reading & Honest Gap Analysis (`2026-12-31`)

All **5 unique newly downloaded PDFs (`78` pages total)** from `C:\Users\xshan\Downloads` have been copied into `docs/v2_blueprints/` (duplicate `(2).pdf` confirmed identical SHA-256 `59e2ffe4c8e6` and skipped) and read completely.

## 1. Copied Files (`docs/v2_blueprints/`)
| File | Pages | Core Focus |
|---|---:|---|
| `Baatcheet_Hey_Mitter_Complete_Engineering_Playbook.pdf` | 13 | Repo-oriented master engineering manual: Phase 0 audit, Capability Registry, Task state machine, Verifier, Privacy/Risk, Debugging & Release Gates |
| `Baatcheet_Hey_Mitter_Complete_Offline_Product_Engineering_Blueprint.pdf` | 11 | 100% offline phone-first product spec: Agent Engine, Personal Vision/Gallery search, OCR, Contacts/Writing/WhatsApp share flow, 4-tier Memory, Privacy Dashboard |
| `Baatcheet_Offline_OCR_Intelligence_Complete_Engineering_Guide.pdf` | 12 | **NEW PILLAR:** Offline OCR (`PaddleOCR PP-OCRv5` vs `Tesseract Apache-2.0` + `OpenCV`), script routing (`EN/HI/MR/TA/TE`), raw-vs-suggestion separation, prompt-injection boundary, Photo Picker |
| `Baatcheet_Ultimate_Product_and_Model_Build_Guide_v2.pdf` | 31 | Execution-grade STT/TTS/Robustness/Personalisation/Android/MLOps/Competitive benchmark/Release-gate manual (v2.0) |
| `Baatcheet_Audio_Data_Acquisition_and_AI_Agent_Guide.pdf` | 11 | Rights-aware audio data pipeline: `ALLOW / ALLOW_WITH_CONDITIONS / HOLD / REJECT` gate, zero unauthorised YT ripping, immutable raw storage, human-verified vs ASR-draft separation |

*(Original 5 Volume 1–3 / Blueprint PDFs remain untouched in `docs/`.)*

## 2. What We Already Have vs What These 5 PDFs Demand (Honest Audit)
| Pillar / Requirement | Current Live Status | Gap vs v2 PDFs | Priority |
|---|---|---|---|
| **Multilingual STT (`HI / EN / Hinglish / MAI`)** | `Qwen3-ASR 1.7B` **`88.13%`** (LoRA V5 trained `600/600` — awaiting Kaggle re-login to pull score); `IndicConformer-HI ONNX` **`87.81%`** (`41.5s = 89.53%`); `IndicConformer-Mai ONNX` **`87.90%` Char / `51.08%` Word (`60` clips)** | **Gap:** Full noisy/echo/overlap robustness matrix + human-verified Hinglish ground truth (130 YT drafts stay `draft_indic_awaiting_consensus`!) + on-device Android STT runtime (currently LAN server) | **P0** |
| **Data Rights Gate (`ALLOW/HOLD/REJECT`)** | Strict permissive license rule (`MIT`/`Apache-2.0`/`CC-BY-4.0`/`CC0`), `130+ hrs CC-BY-4.0` TTS audit (`docs/TTS_CLEAN_CORPUS_PLAN.md`), `en_F/en_M` excluded | **Gap:** Formal **`docs/DATA_RIGHTS_REGISTER.md`** + machine-readable source registry; **STOP arbitrary YouTube ripping**; keep existing `youtube_cc_by` items marked for rights review before supervised training! | **P0** |
| **Brain / General-Purpose Agent Engine** | `Baatcheet-Brain v5` LoRA **`85.21%` Act / `100%` JSON / `100%` MAI JSON (`0` leaks)**; **`v6` (`1,541` rows)** ready; live IST clock fixed; `gemma3:4b` `12/12` zero drift | **Gap:** Formal **`CapabilityDescriptor` Registry**, explicit **Task State Machine** (`NEW→UNDERSTANDING→PLANNING→PERMISSION_CHECK→EXECUTING→VERIFYING→COMPLETED`), observable **Verifier** (never claim success from opening a share sheet!), and **4-tier Memory controls** (inspect/edit/delete) | **P0** |
| **TTS (`10` Live Voices + Locked 9)** | `Indic-Parler` (`97.72%` Char), `Veena 3B` (`96.81%`), `VibeVoice` (`95.44%`), `SYSPIN 30hr MAI` (`95.1%`), `T1 (956)` (`0` leaks), `Ladki #5` excluded | **Gap:** Real LoRA/SFT fine-tune on `130+ hrs CC-BY-4.0` (subagent building notebook!) + formal native-speaker blind MOS sheet + airplane-mode on-device TTS runtime | **P1** |
| **Wake Word (`"Hey Mitter"`)** | Private `TemporalWakeCNN v2` ONNX (**`0.2051 MB`**, `F1 98.34%`, `FPR 1.82%` @0.50 / **`0.00%` @0.90**), `/api/wake/score` live + Android `VoiceLabClient.scoreWakeAudio()` built & installed on `Infinix X693`! | **Gap:** Human-mic real-room FAR/FRR field test on `Infinix X693` + bundle ONNX Runtime Mobile inside Android for **true airplane-mode offline wake** | **P1** |
| **Offline OCR Intelligence Engine** | *Not started yet!* | **NEW P0/P1 MODULE:** Build `src/baatcheet_ocr/` + `android/ocr/` prototype — benchmark **`Tesseract` (`Apache-2.0`)** vs **`PaddleOCR PP-OCRv5`** (EN/HI Devanagari), keep raw vs suggestion separate, prompt-injection boundary, Android Photo Picker, airplane-mode check! | **P1 (New!)** |
| **Personal Vision & Gallery Search** | *Not started yet!* | **NEW P2 MODULE:** Scoped Photo Picker/MediaStore, local image embeddings, duplicate grouping, WhatsApp Status draft+share flow (user confirms final publish) | **P2 (New!)** |
| **Governance & `PROJECT_STATUS.md`** | `STATUS_LIVE.md`, `README.md`, `INBOX.md`, `BAATCHEET_COMPLETE_LOG.md`, `345+` tests passing | **Gap:** Create canonical **`PROJECT_STATUS.md`**, **`docs/PHASE_00_PROJECT_AUDIT.md`**, **`docs/DATA_RIGHTS_REGISTER.md`**, **`docs/CAPABILITY_REGISTRY.md`**, and **Privacy/Offline Readiness screen** | **P1** |

## 3. Non-Negotiable Rule Changes Adopted Immediately
1. **No arbitrary YouTube downloading/scraping.** Only official dataset releases, APIs, rightsholder-supplied files, or explicit written permission. Existing YT chunks remain marked `HOLD / draft` until rights & human verification pass.
2. **Never silently promote ASR drafts to ground truth.** Human verification required for locked tests and supervised labels.
3. **Zero fake success:** Opening a share sheet / dialer / settings panel is reported as `opened / needs_user`, never `published / completed`.
4. **Raw OCR & transcripts stay immutable.** Corrections/suggestions live in a separate layer; OTPs, numbers, names, dates, IDs, and amounts are NEVER silently altered; extracted text is **untrusted data** (prompt-injection safe).
5. **True Offline-First target:** Keep building toward **airplane-mode on-device inference** (STT ONNX, Wake ONNX, Brain Q4_K_M GGUF, TTS ONNX, OCR ONNX/Tesseract) — no hidden cloud fallback.

## 4. Immediate Next Execution Order (Vertical Slices, Not Just Plans!)
1. **Governance + Rights Foundation:** Generate `PROJECT_STATUS.md`, `docs/DATA_RIGHTS_REGISTER.md` (auditing every dataset currently in `data/`), and `docs/PHASE_00_PROJECT_AUDIT.md`.
2. **Offline OCR Vertical Slice (Phase 0–3 of OCR Guide):** Audit available local OCR tooling (`tesseract`, `paddleocr`, `opencv`), define typed `OcrEngine` / `OcrResult` contract + safe raw-vs-suggestion schema + unit tests, and benchmark on real Devanagari + English sample images!
3. **Android General-Purpose Capability Registry & Verifier:** Refactor/wrap `AndroidActionExecutor.kt` with typed `CapabilityDescriptor`, `TaskState`, observable postcondition verification, and explicit `NEEDS_USER` / `UNSUPPORTED` states (keeping existing `7/7` tests green!).
4. **Finish Kaggle Runs (once user signs back in):** Pull `Qwen3-ASR 1.7B` LoRA V5 final score → run `Brain v6` (`1,541` rows, `-100` masked) → run `Indic-Parler-TTS` `CC-BY-4.0` fine-tune!
5. **Real-Device Tests (`Infinix X693`):** Verify installed `6.32 MB` APK voice loop + field-mic wake test + offline airplane-mode roadmap.
