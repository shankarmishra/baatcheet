# Baatcheet (`"Hey Mitter"`) — Private Voice-to-Task AI Ecosystem

> **📬 Two-Way Inbox (Write instructions or ask questions anytime from phone!):** [`INBOX.md`](INBOX.md)  
> **📊 Live Status:** [`STATUS_LIVE.md`](STATUS_LIVE.md)  
> **100% Private Ownership (`m9_public_release: false`)**  
> **Languages:** Hindi · Hinglish (Code-Mixed) · Indian English · **Maithili (`mai`)**  
> **Budget:** ₹0 (free local CPU + free Kaggle `GPU T4 ×2`)  
> **License Rule:** Strictly permissive only (`MIT`, `Apache-2.0`, `CC-BY-4.0`, `CC0-1.0`). Zero GPL / `espeak-ng` / `phonemizer` / copyleft / non-commercial weights.

**Updated:** `2026-12-31 09:05 IST`

---

## 1. Complete Live Scorecard (Start → Now, 100% Real Measured)

| Pillar | Model (`License`, `Size`) | Where | **Start / Before** | **Now / Measured** | Key Breakthrough |
|---|---|---|---:|---:|---|
| **`Baatcheet-STT` (#1)** | **`Qwen3-ASR 1.7B`** (`Apache-2.0`) | Kaggle `T4 ×2` | `81.19%` *(forced HI)* | **`88.13%` Word / `95.12%` Char** | **`+6.94 pts`** via `auto-lang` + `fp16` (**`en=98.33%`, `en-in=100.0%`, `hi=87.80%`**) |
| **`Baatcheet-STT` (#2)** | **`IndicConformer 120M int8 ONNX`** (`MIT`, **`137.7 MB`**) | **Local CPU + Phone-Ready** | `39.50%` *(Whisper-Small 41.5s)* | **`87.81%` (`200` clips) · `41.5s = 89.53%`** | **`+50.03 pts`**, `0` dropped clauses, `RTF 0.19`, **live on `POST /api/stt/transcribe`** |
| **`Baatcheet-STT` (#3)** | **`Whisper-Large-v3-Turbo`** (`MIT`) | Kaggle `T4 ×2` | `33.50%` *(Small, 10)* | **`70.54%`** (`en = 98.33%`) | Also auto-drafted **`130/130`** YT CC-BY Hinglish clips |
| **`Baatcheet-STT` (#4 Mai)** | **`IndicConformer-Mai 120M int8 ONNX`** (`MIT`) | Local CPU + Phone-Ready | — | *Downloading / verifying* | **4th language: Maithili (`mai`) on-device STT!** |
| **`Baatcheet-Brain`** | **`Qwen2.5-0.5B-Instruct` LoRA v4** (`Apache-2.0`) | Kaggle `T4 ×2` | **`0.0%` JSON / `0.0%` Act** | **`100.0%` JSON / `84.67%` Act (`0` leaks)** | **`+13.56 pts` over v3 (`71.11%`)**, `1,000` rows / `150` unseen eval! |
| **`Baatcheet-Brain` (Chat)** | `gemma3:4b` (local Ollama LAN) | Local PC | `91.7%` *(1 drift)* | **`12/12 = 100.0%`** zero cross-lang drift | Strict Devanagari-matched natural Indian replies |
| **`Baatcheet-TTS` (Live CPU)** | `Kokoro-82M` (`Apache-2.0`) + `Indic-Tiny-TTS` (`CC-BY-4.0`) | Local CPU / App | `CER 0.386` *(GoogleTTS)* | **`CER 0.171`** (`Kokoro`) / **`25.9×` RT** (`Indic-Tiny`) | `T1` normalizer **`956` rules (`0` leaks)**, **`8` live voices** |
| **`Baatcheet-TTS` (Studio)** | **`Indic-Parler-TTS`** (`44.1 kHz`) · **`Veena-TTS 3B`** · **`VibeVoice-1.5B`** | Kaggle `T4 ×2` | Flat robotic | **`97.72%`** · **`96.81%`** · **`95.44%`** Char | Audited via `IndicConformer` + direct listening |
| **`Baatcheet-Wake`** | **`"Hey Mitter"`** | Phase 1 Fuzzy → Phase 2 ONNX | `0` positives | **`316` 16 kHz WAVs** | `Veena` + `Kokoro` + `Indic-Tiny` + `OpenSLR 28` noise/reverb |

---

## 2. Locked Voice Lineup (`9` Kept Voices — `Ladki #5 / Qwen3-Rasa` Dropped)

Saved canonically in `data/manifests/locked_voice_lineup.json`:

### Male (`5` Kept)
| Code | Voice | Model (`License`, `Rate`) | Role |
|---|---|---|---|
| **A** | **`Rohit`** | `RXD03/indic-parler-tts` (`Apache-2.0`, `44.1 kHz`) | Deep warm Hindi & **Maithili (`95.36%`!)** |
| **B** | **`Aman`** | `RXD03/indic-parler-tts` (`Apache-2.0`, `44.1 kHz`) | Calm empathy |
| **C** | **`Agastya`** | `maya-research/veena-tts` (`Apache-2.0`, `24 kHz`) | Warm Hinglish code-switch (`96.36%` Char) |
| **D** | **`Vinaya`** | `maya-research/veena-tts` (`Apache-2.0`, `24 kHz`) | English-Hindi mix |
| **E** | **`Indic-Tiny Male`** | `sulabhkatiyar/indic-tiny-tts-hindi` (`CC-BY-4.0`, `24 kHz`) | Ultra-fast CPU fallback (`25.9×` RT) |

### Female (`4` Kept)
| Code | Voice | Model (`License`, `Rate`) | Role |
|---|---|---|---|
| **F** | **`Divya`** | `RXD03/indic-parler-tts` (`Apache-2.0`, `44.1 kHz`) | Warm Hindi & **Maithili** |
| **G** | **`Ananya`** | `RXD03/indic-parler-tts` (`Apache-2.0`, `44.1 kHz`) | Excited / cheerful |
| **H** | **`Maitri`** | `maya-research/veena-tts` (`Apache-2.0`, `24 kHz`) | Warm Hinglish chat (`96.81%` Char, EN `0.000` CER) |
| **I** | **`Kavya`** | `maya-research/veena-tts` (`Apache-2.0`, `24 kHz`) | Hinglish storytelling |

### Excluded / Disqualified (Honest Audits)
- **`J / Qwen3-TTS-0.6B Rasa hi_f`** — dropped per user preference (`"ladki 5 sahi nhi laga"`).
- **`F5-TTS-Hinglish` (`CC-BY-4.0`)** — garbled output caught by `IndicConformer` audit.
- **`Perla Qwen3-TTS 0.6B v4`** — `"फाइथन"` bug caught + README cites `hi-IN-SwaraNeural` teacher.

---

## 3. Maithili (`mai`) 4th-Language Stack (100% Pure Licenses)

- **On-device STT:** `OpenVoiceOS-Model-Exports/ai4bharat-indicconformer-mai-onnx` (`MIT`, `gated=False`)
- **Studio TTS (`44.1 kHz`):** `RXD03/indic-parler-tts` (`Apache-2.0` — officially supports Maithili with **`95.36%`** native score, #3 best of 21 languages!)
- **TTS Datasets:** `Firoj112/maithili_syspin_female_tts_22050` (`CC-BY-4.0`), `SYSPIN/tts_vits_coquiai_Maithili{Male,Female}` (`CC-BY-4.0`)
- **Instruction Data:** `Bansal123/maithili-instruction-tuning` (`MIT`)

---

## 4. What We Built & Fixed (Not Just Benchmarks!)

1. **Unwanted phone mic-on chime loop → `0` loops:** disabled looping background `SpeechRecognizer` in Standby (`MainActivity.kt`), added `"Quiet standby · Tap orb"`.
2. **Android 4-bug voice fix (`app-power-debug.apk` rebuilt `BUILD_EXIT=0`):**
   - Eliminated fake `"समझ नहीं आया"` flash/audio → quiet `"Thinking…"` until real `gemma3:4b` replies.
   - Switched default neural voice `hf_alpha` (`~10s`) → `indic_hi_female` (`~0.8s`, `25×` faster) + explicit HTTP/fetch error logs.
   - Added Hindi/Hinglish silence timeouts (`1800ms / 1400ms / 1200ms`).
   - Added `forceReset = true` + `>12s` stuck-state recovery so tapping orb/mic always listens.
3. **Long-audio STT breakthrough (`src/baatcheet_stt/long_audio.py`):** silence-aware chunker pushed `41.5s` Hindi from `39.50%` → **`89.53%` (`+50.03 pts`, `0` dropped clauses)**.
4. **Live Voice Lab (`src/baatcheet_lab/voice_lab_server.py`):** `POST /api/stt/transcribe`, `8` live TTS voices (`Kokoro-82M` + `Indic-Tiny-TTS`), dynamic `T1 (956)` label, `6` real-time model cards.
5. **Private Brain SFT scaled 3.3×:** `brain_sft_v3.jsonl` (`300`) → **`brain_sft_v4.jsonl` (`1,000` rows, exact `500/200/200/100` Vol 1 §9 mix, `0` risk leaks)**.
6. **Wake word (`"Hey Mitter"`) scaled 4.1×:** **`76` → `316`** `16 kHz` WAVs (`Veena` + `Kokoro` + `Indic-Tiny` + `OpenSLR 28 RIRS_NOISES`).
7. **Automated tests:** **`336/336` pytest PASS** (including strict zero-GPL / zero-copyleft AST checks!).

---

## 5. Remaining Phases & Roadmap

- [ ] **Phase A — Live Phone Verification (`Infinix X693`):** Verify fixed APK (`mic → Thinking… → real reply → MediaPlayer audio → re-listen`).
- [ ] **Phase B — `Qwen3-ASR 1.7B` True LoRA Fine-Tune (`88.13% → 91%+`):** Fix `StopIteration` inside `proc(...)` loop + promote **`130`** drafted YT Hinglish clips.
- [ ] **Phase C — `Baatcheet-Brain` `v4` (`1,000` rows, `71.11% → 90%+`):** Kaggle LoRA SFT → merge → export `Q4_K_M` GGUF (`~350 MB` `llama.cpp` on-device).
- [ ] **Phase D — Expressive Multi-Voice TTS Fine-Tune (`9` locked voices + Maithili):** Fine-tune **`Indic-Parler-TTS`** (Hindi + **Maithili**) & **`Veena-TTS`** (Hinglish) on **`sulabhkatiyar/indic-tts-mini-24k` (`543.5 hrs` FLAC)** + **`Firoj112/maithili_syspin_female_tts_22050`** + **`T1 (956)`**, audited via `IndicConformer` (`HI` + `MAI`).
- [ ] **Phase E — Silent Private Wake Word (`<5 MB` ONNX):** Expand `316` → `1,000+` `"Hey Mitter"` positives → train `openWakeWord` ONNX.
- [ ] **Phase F — Continuous Permissive Data Bot:** Auto-collect, deduplicate, `IndicConformer`-verify, and score Hindi/Hinglish/EN/Maithili speech continuously into `data/manifests/`.

See full chronological log: [`reports/BAATCHEET_COMPLETE_LOG.md`](reports/BAATCHEET_COMPLETE_LOG.md) · Morning Report: [`reports/OVERNIGHT_MORNING_REPORT.md`](reports/OVERNIGHT_MORNING_REPORT.md) · Today's plan: [`docs/FULL_DAY_PLAN_2026_12_31.md`](docs/FULL_DAY_PLAN_2026_12_31.md).
