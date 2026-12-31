# Baatcheet (`"Hey Mitter"`) — Private Voice-to-Task AI Ecosystem

> **📬 Two-Way Inbox (Write instructions or ask questions anytime from phone!):** [`INBOX.md`](INBOX.md)  
> **📊 Live Status:** [`STATUS_LIVE.md`](STATUS_LIVE.md)  
> **🎙️ Clean TTS Corpus Audit (`130+ hrs CC-BY-4.0`):** [`docs/TTS_CLEAN_CORPUS_PLAN.md`](docs/TTS_CLEAN_CORPUS_PLAN.md)  
> **100% Private Ownership (`m9_public_release: false`)**  
> **Languages:** Hindi · Hinglish (Code-Mixed) · Indian English · **Maithili (`mai`)**  
> **Budget:** ₹0 (free local CPU + free Kaggle `GPU T4 ×2`)  
> **License Rule:** Strictly permissive only (`MIT`, `Apache-2.0`, `CC-BY-4.0`, `CC0-1.0`). Zero GPL / `espeak-ng` / `phonemizer` / copyleft / non-commercial weights.

**Updated:** `2026-12-31 10:55 IST`

---

## 1. Complete 7/7 Live Scorecard (Start → Now, 100% Real Measured)

| Pillar | Model (`License`, `Size`) | Where | **Start / Before** | **Now / Measured** | Key Breakthrough |
|---|---|---|---:|---:|---|
| **`Baatcheet-STT` (#1)** | **`Qwen3-ASR 1.7B`** (`Apache-2.0`) | Kaggle `T4 ×2` | `81.19%` *(forced HI)* | **`88.13%` Word / `95.12%` Char** *(LoRA V5 `AFTER` eval running!)* | **`+6.94 pts`** via `auto-lang`; **`base_m.thinker` LoRA V5 trained `600/600` (`skipped=0`, `avg_loss=0.2328`)!** |
| **`Baatcheet-STT` (#2)** | **`IndicConformer-HI 120M int8 ONNX`** (`MIT`, **`137.7 MB`**) | **Local CPU + Phone-Ready** | `39.50%` *(Whisper-Small 41.5s)* | **`87.81%` (`200` clips) · `41.5s = 89.53%`** | **`+50.03 pts`**, `0` drops, `RTF 0.19`, drafted **`130/130`** YT Hinglish clips (`RTF 0.159`) |
| **`Baatcheet-STT` (#3)** | **`Whisper-Large-v3-Turbo`** (`MIT`) | Kaggle `T4 ×2` | `33.50%` *(Small, 10)* | **`70.54%`** (`en = 98.33%`) | Also auto-drafted **`130/130`** YT CC-BY Hinglish clips |
| **`Baatcheet-STT` (#4 Mai)** | **`IndicConformer-Mai 120M int8 ONNX`** (`MIT`, **`131.3 MB`**) | **Local CPU + Phone-Ready** | *Unbenchmarked* | **`87.90%` Char (`88.12%` NFC+dedup) / `51.08%` Word (`60` clips, `RTF 0.22`)** | Live on `POST /api/stt/transcribe?lang=mai`; fixed CTC doubled matras (`दानाावला`→`दानावला`, `नहिी`→`नहि`)! |
| **`Baatcheet-Brain`** | **`Qwen2.5-0.5B-Instruct` LoRA v5** (`Apache-2.0`) | Kaggle `T4 ×2` | **`0.0%` JSON / `0.0%` Act** | **`100.0%` JSON / `85.21%` Act / `100.0%` MAI JSON (`22/22`, `0` leaks)** | `v3: 71.11%` → `v4: 84.67%` → **`v5: 85.21%`** (`1,125` rows, `169` unseen eval, `1.75%` LoRA!) |
| **`Baatcheet-Brain` (Chat + Clock)** | `gemma3:4b` + Live IST Clock | Local PC | `91.7%` *(wrong time)* | **`12/12 = 100.0%`** zero drift + **`0.002–0.032s` exact IST time/date** | Fixed LLM clock hallucination permanently |
| **`Baatcheet-TTS` (`10` Live Voices)** | `Kokoro-82M` + `Indic-Tiny` + **`SYSPIN 30hr Maithili`** | Local CPU / App | `CER 0.386` *(GoogleTTS)* | **`CER 0.171`** (`Kokoro`), **`25.9×` RT** (`Indic-Tiny`), **`95.1%` Char** (`SYSPIN MAI`) | `T1` normalizer **`956` rules (`0` leaks)** + `130+ hrs CC-BY-4.0` clean corpus audited! |
| **`Baatcheet-TTS` (Studio)** | **`Indic-Parler-TTS`** (`44.1 kHz`) · **`Veena-TTS 3B`** · **`VibeVoice-1.5B`** | Kaggle `T4 ×2` | Flat robotic | **`97.72%`** · **`96.81%`** · **`95.44%`** Char | Audited via `IndicConformer` + direct listening |
| **`Baatcheet-Wake`** | **`"Hey Mitter"` `TemporalWakeCNN v2` Private ONNX (`0.21 MB`!)** | **Local CPU + Phone-Ready** | `v1: F1 81.99%, FPR 34.09%` | **`F1 98.34%` · `Acc 98.37%` · `FPR 1.82%` (`@0.50`) · `0.00%` (`@0.90`)** | `1,050+ / 1,100-` clips, **`0.45 ms/win`**, **`POST /api/wake/score` live (`pos 0.99998`, `neg 0.00119`)**! *(Field mic test next.)* |

---

## 2. Locked Voice Lineup (`9` Kept Voices — `Ladki #5 / Qwen3-Rasa` Dropped)

Saved canonically in `data/manifests/locked_voice_lineup.json`:

### Male (`5` Kept)
| Code | Voice | Model (`License`, `Rate`) | Role |
|---|---|---|---|
| **A** | **`Rohit`** | `RXD03/indic-parler-tts` (`Apache-2.0`, `44.1 kHz`) | Deep warm Hindi & studio fallback |
| **B** | **`Aman`** | `RXD03/indic-parler-tts` (`Apache-2.0`, `44.1 kHz`) | Calm empathy |
| **C** | **`Agastya`** | `maya-research/veena-tts` (`Apache-2.0`, `24 kHz`) | Warm Hinglish code-switch (`96.36%` Char) |
| **D** | **`Vinaya`** | `maya-research/veena-tts` (`Apache-2.0`, `24 kHz`) | English-Hindi mix |
| **E** | **`Indic-Tiny Male`** | `sulabhkatiyar/indic-tiny-tts-hindi` (`CC-BY-4.0`, `24 kHz`) | Ultra-fast CPU fallback (`25.9×` RT) |

### Female (`4` Kept)
| Code | Voice | Model (`License`, `Rate`) | Role |
|---|---|---|---|
| **F** | **`Divya`** | `RXD03/indic-parler-tts` (`Apache-2.0`, `44.1 kHz`) | Warm Hindi |
| **G** | **`Ananya`** | `RXD03/indic-parler-tts` (`Apache-2.0`, `44.1 kHz`) | Excited / cheerful |
| **H** | **`Maitri`** | `maya-research/veena-tts` (`Apache-2.0`, `24 kHz`) | Warm Hinglish chat (`96.81%` Char, EN `0.000` CER) |
| **I** | **`Kavya`** | `maya-research/veena-tts` (`Apache-2.0`, `24 kHz`) | Hinglish storytelling |

### Native Mithila Maithili (`mai`) Live Stack (`CC-BY-4.0` / `MIT` — Zero GPL!)
- **On-device STT:** `IndicConformer-Mai 120M int8 ONNX` (`MIT`, `131.3 MB`) — **`87.90%` Char (`88.12%` NFC+dedup) / `51.08%` Word** (`60` clips, `RTF 0.22`)
- **Live Native TTS:** **`SYSPIN 30hr` Male & Female** (`CC-BY-4.0`, clause-chunked **`91.3–95.1%` Char**) — live in Voice Lab (`10` voices total!)
- **Studio TTS Dataset:** `Firoj112/maithili_syspin_female_tts_22050` (`CC-BY-4.0`, `~30 hrs`, shard 0 verified)
- **Chat SFT:** `Bansal123/maithili-instruction-tuning` (`MIT`, **`125` pure chats → `100.0%` JSON on `22/22` unseen eval in Brain v5!**)

### Excluded / Disqualified (Honest Audits)
- **`J / Qwen3-TTS-0.6B Rasa hi_f`** — dropped per user preference (`"ladki 5 sahi nhi laga"`).
- **`F5-TTS-Hinglish` (`CC-BY-4.0`)** — garbled output caught by `IndicConformer` audit.
- **`Perla Qwen3-TTS 0.6B v4`** — `"फाइथन"` bug caught + README cites `hi-IN-SwaraNeural` teacher.
- **`IndicTTS-English en_F/en_M`** — custom non-`CC-BY` licence (excluded; use `en_lim_F/en_lim_M` `CC-BY-4.0`!).

---

## 3. Major Engineering Builds Completed

1. **Private On-Device Wake Word (`src/baatcheet_wake/onnx_detector.py`):**
   - `1,050` positives + `1,100` hard negatives (`Indic-Tiny` + `Kokoro` + `SYSPIN Maithili` + `OpenSLR 28` SNR `5–22 dB`).
   - **`TemporalWakeCNN v2`** (`0.2051 MB` single-file opset-17 ONNX, `0.45 ms/win`, zero non-commercial weights): **`F1 81.99% → 98.34%`**, **`FPR 34.09% → 1.82%` (`0.00%` @ `0.90`)**, live at `POST /api/wake/score`!
2. **Multi-Language Indic ONNX STT + CTC Matra Fix (`src/baatcheet_stt/indic_onnx.py`):**
   - Silence-aware long-audio chunker (`41.5s: 39.5% → 89.53%`) + `clean_indic_ctc_text()` (NFC + impossible vowel matra collapse `दानाावला`→`दानावला`, `नहिी`→`नहि`).
   - Drafted **`130/130`** real YT CC-BY Hinglish clips (`34.8 min`, `RTF 0.1589`).
3. **Private Brain Fine-Tuning Progression (`Qwen2.5-0.5B-Instruct` LoRA):**
   - `Base: 0.0%` → `v3 (300): 71.11%` → `v4 (1,000): 84.67%` → **`v5 (1,125 incl. Maithili): 85.21%` + `100.0%` MAI JSON (`22/22`)**, **`0` risk leaks!**
4. **Qwen3-ASR 1.7B True LoRA Root-Cause Fix (`notebooks/stt/baatcheet_stt_kaggle_qwen3_lora_v5.ipynb`):**
   - Diagnosed `base_m` (`_forward_unimplemented`) → wrapped **`base_m.thinker`** directly! Live run achieved **`600/600` (`skipped=0`, `avg_loss=0.2328`)**, currently evaluating all `206` disjoint clips!
5. **Android App Fixes (`app-power-debug.apk`, `BUILD_EXIT=0`):**
   - Zero standby mic-on beep loop, no fake `"समझ नहीं आया"` flash, `indic_hi_female` `25×` faster TTS, generous HI/Hinglish silence timeouts, `forceReset = true` recovery. Ready to install when wireless ADB reconnects!
6. **Tests:** Full suite **`338 passed`** + new Wake ONNX tests **`3 passed`** (**`341+` green**, zero GPL!).

---

## 4. Remaining Phases & Roadmap

- [ ] **Phase A — Collect `Qwen3-ASR 1.7B` LoRA V5 (`AFTER_V5_LORA` vs `88.13%`):** Running now on Kaggle `GPU T4 ×2`!
- [ ] **Phase B — Dual-STT Hinglish Consensus:** Pull `Whisper-Turbo` drafts from Kaggle + compare with `130` `IndicConformer` drafts → promote verified Hinglish clips into `train.jsonl`.
- [ ] **Phase C — Expressive Multi-Voice TTS Fine-Tune (`9` locked voices + Maithili):** Fine-tune **`Indic-Parler-TTS`** & **`Veena-TTS`** on verified **`130+ hrs CC-BY-4.0`** corpus ([`docs/TTS_CLEAN_CORPUS_PLAN.md`](docs/TTS_CLEAN_CORPUS_PLAN.md)).
- [ ] **Phase D — Live Phone Verification (`Infinix X693`):** Install ready `app-power-debug.apk` once ADB reconnects + wire `hey_mitter_v2.onnx` (`0.21 MB`) + human-mic wake FAR validation.

See full chronological log: [`reports/BAATCHEET_COMPLETE_LOG.md`](reports/BAATCHEET_COMPLETE_LOG.md) · Morning Report: [`reports/OVERNIGHT_MORNING_REPORT.md`](reports/OVERNIGHT_MORNING_REPORT.md) · Live Scorecard: [`STATUS_LIVE.md`](STATUS_LIVE.md).
