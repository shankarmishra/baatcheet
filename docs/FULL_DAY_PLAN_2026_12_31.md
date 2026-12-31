# Baatcheet — Full-Day Autonomous Execution Plan (`2026-12-31`, HI + Hinglish + EN + Maithili)

## Goal
Move from **strong multi-model prototype** → **product-ready, world-class, 100% private 4-language voice assistant** across **Hindi · Hinglish · Indian English · Maithili (`mai`)** — ₹0 budget, zero GPL, zero public uploads.

> Honesty note: No ML model hits literal 101% error-free accuracy on open-world human speech. Our real engineering bar is **>92–95% Word Accuracy (`>97%` Char)** on Hindi/Hinglish/EN/Maithili STT, **>90% JSON action accuracy** with **`0` risk leaks** on Brain, and **<0.05 CER with genuine human prosody** across our **9 locked voices** (`5 Male + 4 Female`).

---

## Execution Tracks (Running In Order / Parallel!)

### Track 1 — Phone Live Verification (`Infinix X693`, Priority #1!)
1. Install fixed `app-power-debug.apk` (`BUILD_EXIT=0`).
2. Confirm `dumpsys audio` plays real `MediaPlayer` audio (zero silent drop, zero looping mic chime).
3. Test real **Hindi / Hinglish / English** commands + open-ended chat (`"Thinking…"` → real reply → speaks aloud → re-listens on tap).
4. Push `family_vote_pack/baatcheet_10_voice_blind_vote.mp3` + morning briefing WAV to `/sdcard/Download/baatcheet_tts/`.

### Track 2 — Maithili (`mai`) 4th-Language Bootstrap (`MIT` / `Apache-2.0` / `CC-BY-4.0`)
1. Download **`OpenVoiceOS-Model-Exports/ai4bharat-indicconformer-mai-onnx`** (`MIT`, `gated=False`) → benchmark locally!
2. Create `notebooks/tts/baatcheet_tts_kaggle_maithili_parler.ipynb` testing **`Indic-Parler-TTS`** (`95.36%` native Maithili!) across `Rohit` & `Divya` voices + audit via **`IndicConformer-Mai`**.
3. Wire Maithili detection/routing cleanly alongside `hi` / `hi-en` / `en`.

### Track 3 — Continuous Permissive Data Bot (`scripts/overnight/permissive_data_bot.py`)
1. Auto-collect permissive audio (`CC-BY-4.0`, `CC0-1.0`, `MIT`, `Apache-2.0`, `CC-BY-YOUTUBE`) across **Hindi, Hinglish, Indian English, and Maithili** — audio-only, strict license gate, deduplicated.
2. Auto-transcribe drafts with **`IndicConformer` (`HI` & `MAI`)** + **`Whisper-Turbo` (`EN`)** + flag low-agreement clips for review.
3. Promote verified transcripts into `train.jsonl` (never leaking into `benchmark.jsonl` or `sealed_test.jsonl`!).

### Track 4 — True Fine-Tuning Runs (Kaggle `GPU T4 ×2`, Private!)
1. **`Baatcheet-Brain v4` (`1,000` rows):** Run self-contained `Qwen2.5-0.5B-Instruct` LoRA (`brain_sft_v4.jsonl`, embedded/attached) → target **`71.11% → 85–92%+`** Action Accuracy, **`100%`** JSON, **`0`** risk leaks!
2. **`Baatcheet-STT Qwen3-ASR 1.7B` LoRA V4:** Fix `StopIteration` inside `proc(...)` loop (`ok_steps > 0` verified!) → push **`88.13% → 91%+`** real Before→After!
3. **`Baatcheet-TTS` Human Quality & Maithili Test:** Generate clean `Indic-Parler` **Maithili + Hindi** multi-mood set (`Rohit`, `Aman`, `Divya`, `Ananya`) + `Veena` Hinglish expansion (`Agastya`, `Vinaya`, `Maitri`, `Kavya`) — excluding dropped `Qwen3-Rasa hi_f`.

### Track 5 — Private GitHub Sync & Automated Quality Guard
1. Private GitHub repo **`shankarmishra/baatcheet`** (`--private`, zero public exposure, strict `.gitignore` excluding weights/audio/secrets).
2. Keep `README.md`, `OVERNIGHT_MORNING_REPORT.md`, `BAATCHEET_COMPLETE_LOG.md`, and `accuracy_report.json` synced after every major measured milestone!
3. Keep `pytest` green (`336+` tests, zero GPL/copyleft AST guard).
