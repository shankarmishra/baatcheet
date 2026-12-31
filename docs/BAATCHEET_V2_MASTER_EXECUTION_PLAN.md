# Baatcheet / "Hey Mitter" — Complete Unified Master Execution Plan (v2.0)

**Generated:** `2026-12-31 17:15 IST`  
**Grounded in:** ALL **10 PDFs** inside `docs/` (`5` original Vol 1–3 Blueprints + `5` new `2026-12-31` v2 PDFs = `78` new pages) + **live audited repo state** (`C:\Users\xshan\Desktop\Baatcheet`, commit `ecc7d24+`).  
**Non-negotiables:** `100%` private ownership (`m9_public_release: false`) · **₹0 budget** (free local CPU + free Kaggle `GPU T4 ×2`) · **Strictly permissive licenses ONLY** (`MIT`, `Apache-2.0`, `CC-BY-4.0`, `CC0-1.0`) · **Zero paid/hosted AI APIs, zero silent cloud fallback** · **Airplane-mode offline-first target** · **Zero fabricated metrics**.

---

## 1. Honest Current Baseline (Every Single Real Measured Number Right Now)

| Pillar | Best Live / Measured Engine | License & Footprint | Real Measured Result | Honest Status / Gap |
|---|---|---|---|---|
| **STT #1 (Cloud)** | `Qwen3-ASR 1.7B` (`auto-lang`, `fp16`) | `Apache-2.0` (`~3.4 GB`) | **`88.13%` Word / `95.12%` Char** (`en=98.33%`, `en-in=100%`, `hi=87.80%`) | LoRA V5 (`588` steps, `loss 0.4365→0.1675`) hit `en=100%` but `hi` dipped `-0.37 pts` (`87.80%`) → **reverted per v2 Guide §20!** Needs real Hinglish/noisy data + lower LR |
| **STT #2 (Phone HI)** | `IndicConformer-HI 120M int8 ONNX` | `MIT` (**`137.7 MB`**) | **`87.81%` (`200` clips) · `41.5s = 89.53%`** (`RTF 0.19`) | Live on Voice Lab LAN; needs on-device Android ONNX Runtime embedding for airplane mode |
| **STT #3 (Phone MAI)** | `IndicConformer-Mai 120M int8 ONNX` | `MIT` (**`131.3 MB`**) | Raw **`87.90%` Char / `51.08%` Word** → norm **`WER 0.4007` (`59.93%` Word, `89.95%` nospace Char)** | Root cause found: `62` dropped postposition spaces + `ं→्` (`25×`) panchama-varna conjuncts! |
| **STT #4 (Cloud)** | `Whisper-Large-v3-Turbo` | `MIT` | **`70.54%`** (`en=98.33%`, `hi=70.69%`) | Drafted `130` YT Hinglish clips (currently `HOLD / draft`) |
| **Brain (Fine-Tuned)** | `Qwen2.5-0.5B-Instruct` LoRA **v5** | `Apache-2.0` (`~350 MB` Q4_K_M target) | **`0% → 100.0%` JSON / `85.21%` Act / `100.0%` MAI JSON (`22/22`, `0` leaks)** | **`Brain v6` (`1,541` rows, `-100` masked loss!) ready to launch on Kaggle NOW!** Still needs `Q4_K_M` GGUF + on-device `llama.cpp` |
| **Brain (Chat + Clock)** | `gemma3:4b` (LAN) + live IST clock | Local PC | **`12/12 = 100%`** zero drift + **`0.002–0.032s` exact IST time/date** | Local PC LAN only; target = on-device quantized LLM |
| **TTS (`10` Live Voices)** | `Indic-Parler` (`44.1 kHz`) · `Veena-3B` · `VibeVoice` · `Kokoro` · `Indic-Tiny` · **`SYSPIN 30hr MAI`** | `Apache-2.0` / `CC-BY-4.0` / `MIT` | `Indic-Parler 97.72%`, `Veena 96.81%`, `SYSPIN MAI 95.1%`, `T1 (956)` `0` leaks | **`Indic-Parler` `CC-BY-4.0` FT notebook ready!** Needs blind native MOS + on-device TTS runtime |
| **Wake (`"Hey Mitter"`)** | **`TemporalWakeCNN v2`** (100% Private!) | Private (**`0.2051 MB`**, `0.45 ms/win`) | **`F1 98.34%` · `Acc 98.37%` · `FPR 1.82%` @0.50 · `0.00%` @0.90** | Live `/api/wake/score` + **Android `VoiceLabClient.scoreWakeAudio()` installed on `Infinix X693`!** Needs real-room human-mic FAR/FRR + bundled ORT Mobile |
| **OCR Intelligence** | *Not started* | Target: `Tesseract Apache-2.0` + `PaddleOCR PP-OCRv5` | `null` (not measured) | `cv2 5.1.0`, `PIL 11.3.0`, `onnxruntime 1.32.0`, `ffmpeg` already installed! `tesseract` / `paddleocr` missing |
| **Personal Vision / Gallery** | *Not started* | Scoped Photo Picker + local embeddings | `null` (not measured) | Phase 8+ after OCR & Capability Engine |
| **Android App (`Infinix X693`)** | Native Kotlin (`app-power-debug.apk`, **`6.32 MB`**) | Private | **Installed & live, `0` crashes**, `7/7` unit tests PASS | Needs **Capability Registry + Verifier + Offline Readiness screen + airplane-mode runtimes** |

---

## 2. Exact Master Gap Map Across ALL 10 PDFs

1. **Governance & Phase-0 Hygiene (`Playbook §4/§18`, `Guide v2 §3/§21`, `Audio Guide §12`):**
   - **Missing:** Canonical `PROJECT_STATUS.md`, `docs/PHASE_00_PROJECT_AUDIT.md`, formal `docs/DATA_RIGHTS_REGISTER.md` (with `ALLOW / ALLOW_WITH_CONDITIONS / HOLD / REJECT` on every source in `data/registry/sources.json`), `docs/TRANSCRIPTION_GUIDELINES.md`.
2. **Strict Data Rights Shift (`Audio Guide §3`, `Guide v2 §4`):**
   - **Immediate action:** Mark `youtube_cc_by` as **`HOLD` (pending per-video written/verified reuse evidence)** — STOP arbitrary YouTube ripping! Focus strictly on **`ALLOW`** corpora (`FLEURS CC-BY-4.0`, `OpenSLR 28 Apache-2.0`, `SYSPIN CC-BY-4.0`, `AI4Bharat Rasa CC-BY-4.0`, `Bansal123 Maithili MIT`, `gradient-queen digits CC0-1.0`, and gated `IndicVoices / Kathbath / Lahaja / Svarah` under Shankar1162).
   - **ASR-draft ≠ ground truth:** Keep all model-generated drafts (`pending_hinglish_queue.jsonl`) strictly out of locked test sets & supervised labels until human-reviewed.
3. **General-Purpose Agent Engine (`Playbook §7–§8`, `Offline Blueprint §4–§6`):**
   - **Missing:** Typed **`CapabilityDescriptor`** registry, explicit **Task State Machine** (`NEW → UNDERSTANDING → CLARIFICATION → PLANNING → PERMISSION_CHECK → EXECUTING → VERIFYING → COMPLETED | PARTIAL | NEEDS_USER | FAILED | CANCELLED`), observable **Verifier** (opening share sheet / dialer ≠ completed!), **4-tier Memory separation** (Session / Task / Preferences / Approved Facts — inspectable, editable, deletable!).
4. **Offline OCR Intelligence Engine (`OCR Guide §0–§22`):**
   - **Missing (brand new pillar!):** `src/baatcheet_ocr/` + `android/ocr/` with `OcrEngine` interface, `OpenCV` quality analyzer (blur/skew/contrast — **original first!**), script router (`EN/HI/MR/TA/TE`), raw-vs-suggestion separation (**never silently alter numbers/names/dates/OTPs/IDs!**), **prompt-injection boundary** (extracted text = untrusted data!), Photo Picker scoped input, single-page PDF renderer.
5. **True Offline On-Device Inference (`Offline Blueprint §3/§16`, `Playbook §10`):**
   - Current Android app calls `Voice Lab` over Wi-Fi LAN (`192.168.1.22:8787`). Next major milestone = **airplane-mode on-device packs** (downloadable separately from APK with SHA-256 verification + rollback!):
     - Wake: `hey_mitter_v2.onnx` (`0.21 MB`) via ONNX Runtime Android
     - STT: `IndicConformer-HI` (`137.7 MB`) / `Mai` (`131.3 MB`) int8 ONNX
     - Brain: `Baatcheet-Brain v6` merged LoRA → `Q4_K_M` GGUF (`~350 MB`) via `llama.cpp` JNI
     - TTS: `Indic-Tiny-TTS` ONNX (`CC-BY-4.0`) + future quantized `Indic-Parler` / `SYSPIN`
     - OCR: `Tesseract Apache-2.0` / `PP-OCRv5` ONNX/LiteRT

---

## 3. Dependency-Ordered Execution Roadmap (12 Concrete Phases)

| Phase | Track / Focus | Exact Deliverables & Exit Gate | Runs Where | Priority |
|---|---|---|---|---|
| **P0** | **Governance & Rights Audit** | `PROJECT_STATUS.md`, `docs/PHASE_00_PROJECT_AUDIT.md`, `docs/DATA_RIGHTS_REGISTER.md` (`youtube_cc_by` → `HOLD`), `docs/TRANSCRIPTION_GUIDELINES.md`, zero secrets/models in git | Local PC | **NOW (Wave 1)** |
| **P1** | **Brain v6 Fine-Tune (`1,541` rows)** | Run `baatcheet_brain_kaggle_v6.ipynb` (`-100` masked loss!) → beat `v5` **`85.21%`**, check `mai_json_pct`, `negation_accuracy_pct`, `safety_refusal_accuracy_pct`, **`0` risk leaks** → merge & export **`Q4_K_M` GGUF** | **Kaggle `T4 ×2`** | **NOW (Launching!)** |
| **P2** | **Offline OCR Vertical Slice (`Phase 0–4`)** | `src/baatcheet_ocr/` (`OcrEngine` contract, `ImageQualityAnalyzer` via `cv2 5.1.0`, `PromptInjectionGuard`, raw-vs-suggestion schema, Unicode normalization, synthetic EN+HI Devanagari golden test fixtures + unit tests) → benchmark `Tesseract` / `PP-OCRv5` when installed | Local PC | **NOW (Wave 1)** |
| **P3** | **Android Capability Engine & Verifier** | `CapabilityRegistry.kt`, `TaskState.kt`, `ActionVerifier.kt` wrapping `AndroidActionExecutor.kt` — every action returns `VERIFIED / NEEDS_USER / FAILED / UNSUPPORTED` (NO fake success on share sheet/dialer!), unit + contract tests, APK rebuild + install on `Infinix X693` | Local PC + **Phone** | **NOW (Wave 1)** |
| **P4** | **TTS Fine-Tune (`Indic-Parler CC-BY-4.0`)** | Run `baatcheet_tts_kaggle_indic_parler_finetune.ipynb` (`hi_F`, `hi_M`, `en_lim_F`, `en_lim_M`, `960` clips, `<35m`) → honest Before/After loss + SNR + Whisper CER audit + listen test on `Infinix X693` | **Kaggle `T4 ×2`** + Phone | **Wave 2 (after Brain v6)** |
| **P5** | **Maithili Post-Processor & STT Polish** | Integrate safe Maithili NFC + doubled-matra + panchama-varna optional normalizer (`WER 0.4892 → 0.4007` diag), expand locked Maithili & Hinglish **human-verified** benchmark (`100+` clips), test noisy/echo/distance robustness matrix (`OpenSLR 28` RIRs!) | Local PC | **Wave 2** |
| **P6** | **Qwen3-ASR 1.7B LoRA V6 (Targeted)** | Train ONLY on **non-FLEURS permissive real Hinglish + noise-augmented speech** (`lr=5e-6..1e-5`, cosine warmup) — only keep if it beats **`88.13%`** baseline with **zero HI regression!** | **Kaggle `T4 ×2`** | **Wave 2** |
| **P7** | **4-Tier Memory & Privacy Dashboard** | Android + core schema separating `Session`, `TaskState`, `Preferences`, `ApprovedFacts` (view/edit/disable/delete, encrypted store, zero OTP/password storage) + Offline Readiness screen | Local PC + **Phone** | **Wave 3** |
| **P8** | **On-Device Offline Packs (`Airplane Mode`)** | Bundle ORT Mobile (`hey_mitter_v2.onnx` `0.21 MB`!) + downloadable model-pack manager (SHA-256 verify + atomic rollback): `IndicConformer int8`, `Brain Q4_K_M`, `Indic-Tiny TTS`, `OCR` — pass **full airplane-mode test on `Infinix X693`!** | Local PC + **Phone** | **Wave 3** |
| **P9** | **Real-World Wake Field Test** | Record opt-in real-room `Hey Mitter` + TV/traffic/confusable negatives on `Infinix X693` → measure real FAR/day & FRR (replace synthetic-only caveat!) | **Phone** | **Wave 3** |
| **P10** | **Personal Vision, Gallery & Writing Flows** | Scoped Photo Picker/MediaStore local embeddings, duplicate grouping, grounded description, WhatsApp Status caption drafting + voice edits (`"shorter"`, `"no emoji"`) + supported share flow (user taps Publish!) | Local PC + **Phone** | **Wave 4** |
| **P11** | **Fair Competitive Benchmark & Release Gate** | Identical locked test set comparison (`Qwen3-ASR` vs `IndicConformer` vs `Whisper` + blind native-speaker TTS MOS + security/injection/revocation/thermal/battery tests + signed release build) | Local + Kaggle + **Phone** | **Wave 4** |

---

## 4. Parallel Execution Waves (Active Right Now!)

- **Wave 1 (Launching Immediately in Parallel):**
  1. **Kaggle `GPU T4 ×2`:** Launch **`Baatcheet-Brain v6`** (`1,541` rows, `-100` masked loss!)
  2. **Subagent A (`Governance & Rights Auditor`):** Create `PROJECT_STATUS.md`, `docs/PHASE_00_PROJECT_AUDIT.md`, `docs/DATA_RIGHTS_REGISTER.md`, and `docs/TRANSCRIPTION_GUIDELINES.md` (flagging `youtube_cc_by` as `HOLD` honestly!).
  3. **Subagent B (`Offline OCR Engineer`):** Build `src/baatcheet_ocr/` complete vertical slice (contracts, `cv2` quality analyzer, script detector, raw-vs-suggestion merger, prompt-injection guard, Devanagari+EN synthetic golden test harness, full pytest suite!).
  4. **Subagent C (`Android Capability Engine Engineer`):** Build `CapabilityRegistry.kt`, `TaskState.kt`, `ActionVerifier.kt` + unit tests + Gradle `testPowerDebugUnitTest assemblePowerDebug`!
- **Wave 2 (Immediately After Wave 1):**
  - Collect **`Brain v6`** score → launch **`Indic-Parler-TTS` `CC-BY-4.0` fine-tune** on Kaggle `T4 ×2` → test new APK on `Infinix X693` → build noise/echo STT robustness matrix (`OpenSLR 28`)!

---

## 5. Exact Definition of Done (Every Phase Must Pass)
1. Working tested code (NOT plans alone).
2. Exact reproducible commands, pinned versions, and real measured metrics (`null` where unmeasured).
3. Zero `HOLD` / `REJECT` / NC / GPL sources inside any training or evaluation manifest.
4. Zero fake success claims (share sheet ≠ published, draft ≠ verified ground truth, loss drop ≠ accuracy gain).
5. Private GitHub (`shankarmishra/baatcheet`) updated cleanly — zero secrets, tokens, private recordings, APKs, or weights committed!
