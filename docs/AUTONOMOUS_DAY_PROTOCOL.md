# Baatcheet — Autonomous All-Day Execution & Decision Protocol (`2026-12-31`)

**User Status:** Away from laptop all day (`09:00 – 18:00+ IST`)  
**Private Repo:** `https://github.com/shankarmishra/baatcheet` (`--private`)  
**Monitor:** `*/10 * * * *` active (`task-3043`, auto-checks Kaggle, Voice Lab, `C:` disk, `Infinix X693`, and GitHub doc sync)

---

## 1. Hour-by-Hour Execution Schedule

| Window (IST) | Primary Track | Exact Deliverable | Success Gate |
|---|---|---|---|
| **`09:00 – 09:45`** | **TTS Maithili (`mai`) + Fixed HI (`V10`)** | Collect `Indic-Parler-TTS` `44.1 kHz` Maithili + grammar-fixed Hindi WAVs (`Rohit`, `Divya`, `Ananya`), audit via **`IndicConformer-Mai`** + **`IndicConformer-HI`**, push to phone | `CER <= 0.08`, zero garbled audio |
| **`09:45 – 10:30`** | **`Baatcheet-Brain v4` (`1,000` rows LoRA)** | Run self-contained `baatcheet_brain_kaggle_v4_1000.ipynb` (`Qwen2.5-0.5B-Instruct`, `Apache-2.0`) on Kaggle `T4 ×2` | Valid JSON `100%`, Action **`71.11% → 85%+`**, **`0` risk leaks** |
| **`10:30 – 11:30`** | **Permissive Data Expansion Bot** | Run license-gated audio collectors (`HI`, `Hinglish`, `EN`, `Maithili`), deduplicate, auto-draft via `IndicConformer` (`HI`/`MAI`) | Zero `SA`/`NC`/`GPL`, disjoint from `benchmark`/`sealed` |
| **`11:30 – 12:30`** | **`Baatcheet-STT Qwen3-ASR 1.7B` LoRA V4** | Fix `StopIteration` inside `proc(...)` loop (`ok_steps > 0` verified!), run **real Before→After** on `206` clips | Real `ok_steps >= 100`, **`88.13% → 90%+`** |
| **`12:30 – 13:30`** | **Android Polish (`indic_hi_female` + `wake` copy)** | Switch `MainActivity.kt` explicit `neuralVoiceProvider` from slow `hf_alpha` (`~10s`) to fast `indic_hi_female` (`~0.8s`), verify live `MediaPlayer` playback + Maithili STT endpoint `/api/stt/transcribe?lang=mai` | `BUILD_EXIT=0`, `0` crashes, `neural_ok` logged |
| **`13:30 – 15:00`** | **Maithili + Hindi Research & TTS/STT Dataset Prep** | Inspect `Firoj112/maithili_syspin_female_tts_22050` (`CC-BY-4.0`) & `sulabhkatiyar/indic-tts-mini-24k` (`543.5 hrs` FLAC) metadata, build LoRA fine-tune prep notebook for locked `9` voices (`Indic-Parler` + `Veena`) | Pure `CC-BY-4.0` / `Apache-2.0` / `MIT`, zero leakage |
| **`15:00 – 16:30`** | **Wake Word (`"Hey Mitter"`) Expansion** | Expand `316` → `1,000+` `16 kHz` positives using `Veena` + `Indic-Parler` + `Indic-Tiny` + `OpenSLR 28`, verify `openWakeWord` training notebook | `>=1,000` positives, balanced SNRs |
| **`16:30 – 18:00`** | **End-of-Day QA, Report & Private GitHub Push** | Full `pytest` suite, refresh `README.md` + `OVERNIGHT_MORNING_REPORT.md` + `BAATCHEET_COMPLETE_LOG.md`, secret-scan, push to `shankarmishra/baatcheet` | `340+` tests PASS, `0` secrets, live phone green |

---

## 2. Autonomous Decision Rules (Zero User Interruption Needed!)

1. **TTS Quality Gate:** Every generated TTS clip is audited objectively via `IndicConformer` (`HI` or `MAI`). If `CER > 0.12` or output is garbled, disqualify/fix immediately — never report unverified quality as a win.
2. **Kaggle Run Failure Rule:** On failure, read exact `scriptVersionId` log → apply targeted root-cause fix (`fp32`, `USE_TF=0`, `protobuf`, `torchao`, API signature) → retry up to 2 times → if upstream library broken, log honestly and move to next priority track.
3. **Model Promotion Rule:** Only update `accuracy_report.json` / Voice Lab cards with **real measured outputs** (`post_finetune` ONLY when `ok_steps > 0`).
4. **Disk & Device Guard:** Keep `C:` free disk `>= 25 GB` (prune temp caches if needed). If wireless ADB disconnects, keep local/Kaggle/GitHub work running and never touch lockscreen/auth.
5. **Hard Privacy & Safety Invariants:**
   - ₹0 spend (no paid APIs/GPUs)
   - `m9_public_release: false` (private GitHub & Kaggle only)
   - Zero GPL / `espeak-ng` / `phonemizer` / `CC-BY-SA` / `CC-BY-NC`
   - Zero secrets/tokens/models/audio committed to GitHub
   - Locked voice lineup respected: `9` kept voices (`5 Male + 4 Female`), dropped `Qwen3-Rasa hi_f` stays excluded!
