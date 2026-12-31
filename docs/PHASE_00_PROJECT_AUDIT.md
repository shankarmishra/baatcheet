# Phase 0 — Project Audit (`docs/PHASE_00_PROJECT_AUDIT.md`)

> Baseline repository audit following `docs/v2_blueprints/Baatcheet_Hey_Mitter_Complete_Engineering_Playbook.pdf` §4 & `Baatcheet_Audio_Data_Acquisition_and_AI_Agent_Guide.pdf` §12.  
> **Audit date:** `2026-12-31`  
> **Repository root:** `C:\Users\xshan\Desktop\Baatcheet`  
> **Branch / HEAD:** `main` @ `9f2eee3`  
> **Ownership:** 100% private (`m9_public_release: false`)  
> **Mode:** Read-only inspection (no files deleted, no git commits/pushes, no builds re-run).

---

## 1. Git Working Tree State (Before P0 Docs)
Untracked paths observed via `git status --short`:
- `data/correction_logs/`
- `data/registry/` (`sources.json`)
- `data/tts_ratings.jsonl`
- `notebooks/tts/baatcheet_tts_kaggle_maithili_parler.ipynb`
- `pyproject.toml`
- `reports/baatcheet_v4_*.png` .. `reports/baatcheet_v10_indic87.png`
- `reports/lab_ui.xml`
- `reports/overnight_progress.jsonl`

---

## 2. Actual Directory Tree & Sizes

### Top-level
```
Baatcheet/
├── android/            # Native Kotlin Gradle project (:app, :core; flavors: standard, power)
├── data/               # 6.32 GB total (excluded from git)
│   ├── audio/          # 67,503 files, 6,299.26 MB (decimal: raw 1,451.37 MB, processed 1,251.43 MB,
│   │                   #   augmentation 3,783.83 MB, wake 106.63 MB, maithili_bench 11.98 MB)
│   ├── correction_logs/# 2 files
│   ├── manifests/      # 28 files, 21.29 MB
│   └── registry/       # 1 file (sources.json, 196 lines)
├── design/             # Design assets / Figma SVG & fonts
├── dist/               # Local distribution outputs
├── docs/               # 5 original PDFs + docs/v2_blueprints/ (5 PDFs) + markdown plans/audits
├── models/             # Local ONNX / PyTorch checkpoints (see §4)
├── notebooks/          # 22 Kaggle/Colab notebooks (root: 4, brain: 5, stt: 4, tts: 8, wake: 1)
├── reports/            # JSON/MD eval reports + screenshots + tts_samples/
├── scripts/            # cloud/ (7), data/ (1), overnight/ (16), phone/ (2)
├── src/                # Python packages (baatcheet_lab, baatcheet_stt, baatcheet_tts, baatcheet_wake)
├── tests/              # 21 pytest modules + conftest.py
├── INBOX.md
├── PROJECT_STATUS.md   # Added in P0
├── pyproject.toml      # package: baatcheet-stt 0.1.0, python>=3.12, zero pinned deps
├── README.md
└── STATUS_LIVE.md
```

### Python Source (`src/`) & Android Source (`android/`)
- **`src/baatcheet_lab/`**: `voice_lab_server.py` (817 lines, `ThreadingHTTPServer`), `static/index.html`
- **`src/baatcheet_stt/`**: `indic_onnx.py`, `long_audio.py`, `correction/` (`cli.py`, `loop.py`, `stt_adapters.py`, `text_utils.py`, `verifier.py`), `data/` (`audio_prep.py`, `cli.py`, `collectors.py`, `license_policy.py`, `manifest.py`, `source_registry.py`, `zero_token_collectors.py`), `scoring/` (`bootstrap.py`, `metrics.py`, `normalizer.py`), `training/` (`cli.py`, `dry_run.py`, `exporters.py`, `notebook_preflight.py`, `reporting.py`, `splitter.py`)
- **`src/baatcheet_tts/`**: `cli.py`, `exception_dict.py`, `g2p_hi.py`, `indic_tiny.py`, `kokoro_ipa.py`, `numbers_hi.py`, `syspin_maithili.py`, `t1_normalizer.py`, `data/exceptions_seed.json`
- **`src/baatcheet_wake/`**: `config.py`, `onnx_detector.py`
- **`src/baatcheet_ocr/`**: **Does NOT exist yet**
- **`android/core/src/main/kotlin/com/baatcheet/assistant/core/`**: `actions/PhoneAction.kt`, `model/Contracts.kt`, `policy/TrustFirewall.kt`, `router/W01CommandRouter.kt`, `state/ConversationStateMachine.kt`, `wake/WakeWordMatcher.kt` (+ 4 unit test files)
- **`android/app/src/main/kotlin/com/baatcheet/assistant/`**: `actions/AndroidActionExecutor.kt`, `assistant/AssistantController.kt`, `BaatcheetInteractionService.kt`, `BaatcheetRecognitionService.kt`, `BaatcheetSessionService.kt`, `lab/VoiceLabClient.kt`, `speech/SpeechInterfaces.kt`, `ui/MainActivity.kt` (+ flavor `EditionCapabilities.kt`, 1 contract test)

---

## 3. Observed Entry Points
| Layer | Entry Point | Role |
|---|---|---|
| Local HTTP Server | `src/baatcheet_lab/voice_lab_server.py` | Local LAN STT/TTS/Wake/Chat sandbox (`ThreadingHTTPServer`) |
| STT CLI / Data / Train | `src/baatcheet_stt/data/cli.py`, `correction/cli.py`, `training/cli.py` | Ingestion, correction loop, manifest prep, reporting |
| TTS CLI | `src/baatcheet_tts/cli.py` | Local normalization & synthesis CLI |
| Wake ONNX Detector | `src/baatcheet_wake/onnx_detector.py` | `TemporalWakeCNN v2` CPU ONNX inference |
| Android Launcher / Assist | `com.baatcheet.assistant.ui.MainActivity` | `ACTION_MAIN` / `ACTION_ASSIST`, `singleTop` |
| Android Default Assistant | `BaatcheetInteractionService`, `BaatcheetSessionService`, `BaatcheetRecognitionService` | `VoiceInteractionService` / `RecognitionService` shell |
| Cloud GPU Scripts | `scripts/cloud/finetune_qwen3_asr.sh`, `finetune_indicconformer.sh`, `evaluate_cloud_stt.py` | Kaggle/cloud STT fine-tuning & eval |

---

## 4. Active Local Models — Exact Disk Sizes & Licenses

*(Sizes measured excluding `.cache/` and `__pycache__/`.)*

| Local Path | Files | Exact Bytes | Decimal MB | MiB | License | Verified Caveats |
|---|---:|---:|---:|---:|---|---|
| `models/stt/indicconformer_hi_onnx/` (`model.int8.onnx`) | 4 (1 onnx) | `137,680,948` (`137,677,313`) | `137.68` | `131.30` | `MIT` | Base: `ai4bharat/indicconformer_stt_hi_hybrid_ctc_rnnt_large` |
| `models/stt/indicconformer_mai_onnx/` (`model.int8.onnx`) | 4 (1 onnx) | `137,680,912` (`137,677,313`) | `137.68` | `131.30` | `MIT` | Base: `ai4bharat/indicconformer_stt_mai_hybrid_ctc_rnnt_large` |
| `models/tts/indic_tiny_tts_english/` (3 ONNX: `flow_decoder 18.28 MiB`, `text_encoder 16.87 MiB`, `vocoder 51.64 MiB`) | 87 | `100,128,935` | `100.13` | `95.49` | `CC-BY-4.0` weights / `MIT` Vocos & code **EXCEPT `textnorm/_data/romanised/` = `CC-BY-SA-4.0`** | SYSPIN/LIMMITS 2024 source notes **speaker consent for voice-model release undocumented** |
| `models/tts/indic_tiny_tts_hindi/` (3 ONNX: `flow_decoder 18.28 MiB`, `text_encoder 16.88 MiB`, `vocoder 51.64 MiB`) | 87 | `100,137,139` | `100.14` | `95.50` | `CC-BY-4.0` weights (AI4Bharat Rasa) / `MIT` Vocos & code **EXCEPT `textnorm/_data/romanised/` = `CC-BY-SA-4.0`** | Exclude `textnorm/_data/romanised/` from redistribution |
| `models/tts/kokoro_onnx/` (`model_q8f16.onnx` `82.05 MiB` + 4 voices `0.50 MiB` ea) | 7 | `88,126,086` | `88.13` | `84.04` | `Apache-2.0` (upstream Kokoro-82M) | No local `LICENSE` file inside `models/tts/kokoro_onnx/` |
| `models/tts/syspin_maithili_female/` (`mt_female_vits_30hrs.pt`) | 4 | `333,291,989` | `333.29` | `317.85` | `CC-BY-4.0` (per manifest) | No local `LICENSE` file inside dir; verify speaker consent |
| `models/tts/syspin_maithili_male/` (`mt_male_vits_30hrs.pt`) | 4 | `333,286,166` | `333.29` | `317.85` | `CC-BY-4.0` (per manifest) | No local `LICENSE` file inside dir; verify speaker consent |
| `models/wake/hey_mitter_v1.onnx` (+ `.onnx.data`) | 2 | `172,033` | `0.17` | `0.16` | Private (legacy) | Superseded by v2 (`FPR 34.09%`) |
| `models/wake/hey_mitter_v2.onnx` | 1 | `215,056` | `0.22` | `0.21` | 100% Private | Single-file opset-17 ONNX; `0.451 ms/win` CPU |

*Note on remote/cloud models:* `Qwen/Qwen3-ASR-1.7B` (`Apache-2.0`), `Qwen/Qwen2.5-0.5B-Instruct` (`Apache-2.0`), `openai/whisper-large-v3-turbo` (`MIT`), `RXD03/indic-parler-tts` (`Apache-2.0`), and `maya-research/veena-tts` (`Apache-2.0`) run on Kaggle GPU, not stored locally inside `models/`.

---

## 5. Local Toolchain Audit (Verified Live)

| Tool / Package | Observed Version / Status | Notes |
|---|---|---|
| Python | `3.12.10` | Active local runtime |
| `cv2` (OpenCV) | `5.1.0` | Ready for OCR image quality / preprocessing |
| `PIL` (Pillow) | `11.3.0` | Ready |
| `onnxruntime` | `1.32.0` | CPU EP active locally |
| `torch` | `2.14.0+cpu` | CPU-only locally (no local CUDA) |
| `numpy` | `2.5.2` | Ready |
| `soundfile` | `0.14.0` | Ready |
| `transformers` | `5.17.0` | Ready |
| `pytest` | `9.1.1` | Test runner |
| `fastapi` / `uvicorn` | `0.141.1` / `0.53.0` | Installed (note: `voice_lab_server.py` uses stdlib `http.server`) |
| `ffmpeg` | `9.0.2-full_build-www.gyan.dev` | Installed |
| `yt-dlp` | `2026.08.19` | Installed (**DO NOT use for arbitrary YouTube ripping**) |
| `java` | OpenJDK `17.0.20` (LTS) | Matches Android `compileOptions` Java 17 |
| `adb` | `1.0.41` | Installed; **no device attached** during audit |
| `tesseract` (CLI) | **`missing`** | Required for Phase 2 local OCR baseline (`Apache-2.0`) |
| `pytesseract` | **`missing`** | Missing |
| `paddleocr` | **`missing`** | Missing |
| `librosa` | **`missing`** | Missing |
| `peft` / `datasets` | **`missing`** | Cloud/Kaggle only |
| `silero_vad` | **`missing`** | Missing locally |

---

## 6. Android Build & APK Status
- **Config:** `compileSdk = 35`, `minSdk = 26`, `targetSdk = 35`, `versionName = "0.1.0"`, Java/Kotlin target `17`, `viewBinding = true`, `allowBackup = false`.
- **Dependencies:** `:core`, `core-ktx:1.16.0`, `appcompat:1.7.0`, `material:1.13.0`, `kotlinx-coroutines-{android,core}:1.8.0`, `junit:4.13.2`, `kotlin-test-junit:2.2.10`. **Zero** on-device ML runtimes (`onnxruntime-android`, `llama.cpp`, `tesseract`, `litert`) currently linked!
- **Permissions (`AndroidManifest.xml`):** `RECORD_AUDIO`, `CAMERA`, `SET_ALARM`, `ACCESS_NOTIFICATION_POLICY`, `MODIFY_AUDIO_SETTINGS`, `INTERNET`. No `READ_MEDIA_IMAGES` / Photo Picker / `READ_CONTACTS` declared yet.
- **Built APKs on disk:**
  - `android/app/build/outputs/apk/power/debug/app-power-debug.apk` — **`6.32 MB`** (`2026-12-31 17:01:57`)
  - `android/app/build/outputs/apk/standard/debug/app-standard-debug.apk` — **`7.28 MB`** (`2026-12-31 09:29:44`)
- **Live device state:** `adb devices` empty during audit (on-device install/crash/RAM/thermal checks not verified in this session).

---

## 7. Top Risks & Gaps (Prioritized)
1. **P0 — Data-rights enforcement gap in code:** `src/baatcheet_stt/data/license_policy.py` still permits `CC-BY-YOUTUBE` in `ALLOWED_LICENSES`. `youtube_cc_by` (`130` clips in `pending_hinglish_queue.jsonl`) must be enforced as `HOLD` until per-URL rights evidence exists.
2. **P0 — Hidden `CC-BY-SA-4.0` data inside local TTS packages:** Both `models/tts/indic_tiny_tts_english/` and `indic_tiny_tts_hindi/` contain `indic_tiny_tts/textnorm/_data/romanised/` (`CC-BY-SA-4.0`). Must never be bundled or redistributed.
3. **P1 — No true airplane-mode on-device inference in Android APK:** App currently relies on `VoiceLabClient.kt` + `INTERNET` (LAN server). Needs bundled ORT Mobile (`hey_mitter_v2.onnx`, `IndicConformer int8`), `llama.cpp` JNI (`Brain Q4_K_M`), local TTS, and local OCR.
4. **P1 — Synthetic-only wake validation:** `TemporalWakeCNN v2` (`F1 98.34%`) has zero real human-mic field FAR/FRR measurement yet.
5. **P1 — Missing general-purpose Agent Capability Engine & Verifier:** No typed `CapabilityDescriptor` registry, `TaskState` machine, observable `ActionVerifier`, or 4-tier inspectable Memory store in `android/`.
6. **P1 — Missing Offline OCR pillar:** Neither `src/baatcheet_ocr/` nor local OCR engines (`tesseract`, `paddleocr`) exist yet.
7. **P2 — Unpinned Python dependencies:** `pyproject.toml` has `dependencies = []` (no lockfile / pinned runtime versions for reproducibility).
8. **P2 — Missing local `LICENSE` / consent documentation:** `syspin_maithili_{female,male}/` and `kokoro_onnx/` lack bundled license files, and SYSPIN/LIMMITS 2024 lacks documented speaker consent for voice-model release.
9. **P2 — Untracked local artifacts & missing `verification_status`:** `maithili_benchmark.jsonl` (`60`) and `maithili_chat_mit.jsonl` (`125`) lack explicit `verification_status`; `reports/*.png`, `data/registry/`, and `pyproject.toml` remain untracked in git.
10. **P3 — Duplicate / superseded artifacts:** `models/wake/hey_mitter_v1.onnx*` remains alongside `v2` (do not delete without explicit approval).
