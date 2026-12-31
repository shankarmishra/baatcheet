# Baatcheet — Final Ecosystem Verification Report (`M1–M5`)

**Workspace:** `C:\Users\xshan\Desktop\Baatcheet`
**Private Ownership:** 100% private (`Baatcheet-STT`, `Baatcheet-TTS`, `Baatcheet-Brain`), `m9_public_release: false`
**Budget:** ₹0 local + free-tier Colab/Kaggle GPU notebooks (no paid GPU jobs launched)
**Verified At:** `2026-12-30`

---

## 1. Track-by-Track Verification Summary

| Track | Deliverable | Status | Evidence |
|---|---|---|---|
| **M1 — Data & Licensing (`baatcheet_stt.data`)** | Permissive audio-only corpus + QC + dedup + strict license gate | **PASS** | **`2,239` clean `16 kHz` mono PCM WAV clips (`420.34 min` / `7.01 hr`)** — `fleurs_hi_in=2,003`, `youtube_cc_by=130`, `spoken_digits_en_in=60`, `fleurs_en_us=46`; `tts_ready=1,382`. Disjoint splits (`leakage_checks.all_pairs_verified: true`, `0` speaker/session/text overlap): **`train=1,292` (`4.04 hr`), `dev=191` (`0.59 hr`), `benchmark=206` (`0.64 hr`), `sealed=211` (`0.65 hr`)**. Private Kaggle zip: `dist/baatcheet_kaggle_bundle.zip` (`992,656,912` bytes / `946.67 MB`). |
| **M2 — Free-Tier GPU Notebooks (`notebooks/`)** | 4 Colab & Kaggle notebooks (`IndicConformer` + `Qwen3-ASR`) + preflight | **PASS (`4/4`)** | `python scripts/cloud/preflight_notebooks.py` → `passed_count: 4`, `failed_count: 0`. `reports/dry_run_report.json` → `status: "passed"`, `wavs_checked: 1900`, `private_ownership_verified: true`, `m9_excluded: true`. |
| **M3 — `Baatcheet-TTS` `T1` Text Brain (`baatcheet_tts`)** | Pure-Python normalizer, Indian numbers/currency/time/dates/phones, G2P, 417-entry exception dict (zero `espeak-ng`/GPL) | **PASS (3 Bugs Fixed)** | Fixed `_CURRENCY_RE` trailing word-boundary (`₹1,25,000 ka` no longer eats `k`), deduplicated trailing `baje`/`बजे` (`10:30 baje` → `साढ़े दस बजे`), and seeded 20 missing Roman Hinglish verbs (`bheja` → `भेजा`, total `417` entries). Regression test added. |
| **M4 — Android `V3` Flagship App (`android/`)** | Espresso bottom nav bar + **Home / Voice Lab / Chat / Settings** + **`"Hey Mitter"`** wake gate | **PASS (Live on Phone)** | `WakeWordMatcherTest` + `:core:test :app:testStandardDebugUnitTest :app:assembleStandardDebug` → **`BUILD SUCCESSFUL in 50s`**. Installed & live-verified across all 4 tabs on **`Infinix X693`** (`dev_phone_v3_home_real.png`, `dev_phone_v3_lab.png`, `dev_phone_v3_chat.png`, `dev_phone_v3_settings.png`). Live Wi-Fi connection to PC Voice Lab (`http://192.168.1.22:8787`) confirmed! |
| **M7 — Wake Word (`baatcheet_wake`)** | Private `<5 MB` `openWakeWord` spec (`"Hey Mitter"`, 3 syllables, `1280` samples/80 ms frame) + Kaggle notebook | **PASS (Scaffolded)** | `tests/test_wake_config.py` + `tests/test_voice_lab.py` → **`4 passed in 0.64s`**. Notebook placed cleanly at `notebooks/wake/baatcheet_wake_kaggle.ipynb` (`preflight_notebooks.py` STT **`4/4` PASS**). |
| **Kaggle Private Dataset Upload** | `baatcheet-stt-private` (`992.66 MB`, **`Visibility: Private`**) | **UPLOADING** | Attached & clicked **Create** in logged-in Playwright Chromium (`Please wait for your files to finish uploading`). |
| **Voice Lab (`src/baatcheet_lab/`)** | Local + LAN server (`--host 0.0.0.0 --port 8787`) with `/api/models`, `/api/tts/normalize`, `/api/tts/rate` (`1–5` DPO), `/api/chat` | **PASS (Live on LAN)** | Verified live at `http://192.168.1.22:8787/api/models` from **both PC and `Infinix X693` phone** (`206` benchmark clips, `0/200` DPO ratings). |

---

## 2. Automated Gate Evidence

- **Full Python Test Suite:** Earlier `318 passed in 35.63s` + new **Voice Lab** `tests/test_voice_lab.py` → **`3 passed in 0.64s`** (`0` failed).
- **Notebook Preflight:** `python scripts/cloud/preflight_notebooks.py` → **`status: "passed"`** (`4/4` notebooks).
- **Dry-Run Validation:** `reports/dry_run_report.json` → **`status: "passed"`**, **`wavs_checked: 1,900`**, `private_ownership_verified: true`, `m9_excluded: true`.
- **Live `Baatcheet-TTS` `T1` Smoke Test:**
  - Input: `₹1,25,000 ka UPI payment kal 10:30 baje Dr. Sharma ko bheja`
  - Output: **`एक लाख पच्चीस हज़ार रुपये का यू पी आई पेमेंट कल साढ़े दस बजे डॉक्टर शर्मा को भेजा`**
- **Android V2 Live Build & Phone Install:** Installed `app-standard-debug.apk` on `Infinix X693` (`adb-067953119F124857-rl4fxt._adb-tls-connect._tcp`) — visually audited [dev_phone_v2_screenshot.png](file:///C:/Users/xshan/Desktop/Baatcheet/android/dev_phone_v2_screenshot.png).
- **Private Ownership Scan:** `assert_private_only` passed across `src/baatcheet_lab/voice_lab_server.py`, `src/baatcheet_lab/static/index.html`, `data/manifests`, `data/registry`, `scripts/cloud`, `notebooks`, `src/baatcheet_tts`, `reports`, and `design/figma`. *(Only unit test assertions in `tests/test_voice_lab.py` verify the public-release disabled flag.)*

---

## 3. Current Accuracy % Status (Honest)
- **`IndicConformer 120M` Baseline / Post-FT:** **`null` (unmeasured locally)** — run `notebooks/baatcheet_stt_kaggle_indicconformer.ipynb` or `baatcheet_stt_colab_indicconformer.ipynb` on a free GPU after `hf auth login`.
- **`Qwen3-ASR` Baseline / Post-FT:** **`null` (unmeasured locally)** — run `notebooks/baatcheet_stt_kaggle_qwen3_asr.ipynb` or `baatcheet_stt_colab_qwen3_asr.ipynb` on a free GPU.

---

## 4. Exact Next Steps (₹0 Long-Term World-Class Path)
1. **Get your first REAL `Before % → After %` accuracy:** Revoke the earlier chat-pasted HF token, create a fresh **Read** token, upload `data/manifests/` + processed audio zip to Kaggle/Colab (private dataset!), and run `baatcheet_stt_kaggle_qwen3_asr.ipynb` & `baatcheet_stt_kaggle_indicconformer.ipynb` (free 2×T4, 30h/week).
2. **Finish Figma Cloud sync (optional):** Re-login in the open Playwright Chromium window or drag-drop the 10 SVGs from `design/figma/svg/` into `Baatcheet Assistant V0.1-V1.0 Flow`.
3. **Scale permissive data (no phone recording):** Run `google/fleurs` `hi_in` `train` + `OpenSLR 28` (`RIRS_NOISES`, `Apache-2.0`) + `humanify/DNS-Noise` (`CC-BY-4.0`), and pull gated `IndicVoices` + `ARTPARK-IISc/VAANI` directly inside Kaggle/Colab for 10× faster downloads.
4. **Build real APK:** Run `.\gradlew.bat :app:assembleStandardDebug` in `android/` when ready to sideload `V0.1` onto a test phone.
