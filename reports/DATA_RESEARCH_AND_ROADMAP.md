# Baatcheet-STT & TTS — Deep Data Research & Exact Hours Roadmap

> **Golden Rule:** For a **100% privately owned** `Baatcheet` model (`Baatcheet-STT`, `Baatcheet-TTS`, `Baatcheet-Brain`), **never** mix `CC-BY-SA`, `CC-BY-NC`, `GPL`, academic-only, or Sarvam/Gemini API outputs into training data. **Quality + speaker/noise diversity beats raw random hours every time.**

---

## 1. Exact Target Hours — Kitna Chahiye? (Per Blueprint Vol 1 §4 & §6)

### A. For `Baatcheet-STT` (Target Mix: Phone Voice Assistant)
| Slice | Mix % | Pilot Target | Strong V1 Target | Best-in-Class Target | Why It Matters |
|---|---:|---:|---:|---:|---|
| **Hinglish (code-switched)** | **45%** | 10–25 h | 50–100 h | **200–300 h** | Your real moat — no clean commercial Hinglish phone-call dataset exists openly! |
| **Hindi (clean + spontaneous)** | **30%** | 10–20 h | 100–200 h | **300–500 h** | Prevents Hindi regression when fine-tuning Hinglish (Vol 1 §14 `TRN-07`). |
| **Indian English / English** | **15%** | 5–10 h | 50 h | **50–100 h** | Keeps English app names, commands (`cancel`, `download`, `settings`) crisp. |
| **Silence / Noise / TV / Short (< 4s)** | **10%** | 2–5 h | 20 h | **20–40 h** | Stops hallucinations on fan/TV/traffic and fixes short command (`हाँ`, `रुको`, `torch`) drop-off! |
| **TOTAL** | **100%** | **~25–60 h** | **~220–370 h** | **~570–940 h** | `16 kHz` mono 16-bit PCM ≈ **`115 MB / hour`** (`~100h = 11.5 GB`, fits easily in `117 GB` free!). |

### B. For `Baatcheet-TTS` (Studio + Pocket Voice)
- **Pilot Bake-off (`T2`):** `Rasa` (`50.8h`, `CC-BY-4.0`) + `SYSPIN` (`~54.9h/spk`, `CC-BY-4.0`) — **₹0 studio cost**.
- **Your Own Brand Voice (`T4`):** **1 professional bilingual speaker**, `48 kHz / 24-bit`, **10–20 hours** (70% natural conversation, 30% reading) — *after a 30-min pilot check!*
- **Pocket Voice Distillation (`M6`):** 10–20h real + 30–50h filtered teacher-generated audio (same voice).

---

## 2. Kidhar Se Kya Mil Sakta Hai? (Complete Verified Map)

### Tier 1 — Ready RIGHT NOW (Zero HF Token, `CC-BY-4.0` / `CC0` / `CC-BY-YOUTUBE`)
| Source | Type / Content | License | Size / Hours | Status |
|---|---|---|---|---|
| **Verified `CC-BY` YouTube Audio-Only** | Hinglish & Hindi podcasts, talks, conversations (`bestaudio`, no video!) | `CC-BY-YOUTUBE` | **105 clips collected** (`task-301` + `task-309`) | **Active — Collecting** |
| **`google/fleurs` (`hi_in` dev + test + train)** | Clean Hindi speech + **human ground-truth transcripts** | `CC-BY-4.0` | `dev`: 126 MB, `test`: 238 MB, `train`: 1.2 GB (~10h+ total) | **Active — `task-329`** |
| **`google/fleurs` (`en_us` dev)** | Clean English speech + human transcripts | `CC-BY-4.0` | `dev`: 163 MB | **Active — `task-329`** |
| **`gradient-queen/spoken-digits-indian-english`** | Indian English spoken digits `1–10` (M/F) | `CC0-1.0` | 212 MB (1,878 clips) | **Ready to pull** (great for OTP/numbers!) |
| **`humanify/DNS-Noise`** | Real background noise + RIR/mic IR banks | `CC-BY-4.0` | ~2.7 GB | **Ready to pull** (for 5–25 dB SNR augmentation!) |
| **`OpenSLR 28` (`RIRS_NOISES`)** | Room impulse responses + indoor/outdoor noise | `Apache-2.0` | ~1.3 GB | **Ready to pull** (NOT banned `SLR104`/`118`!) |
| **`edinburghcstr/ami` (`ihm`)** | Multi-speaker conversational English meetings | `CC-BY-4.0` | ~15 GB full (subset usable) | Optional later for Cloud GPU |

### Tier 2 — Gold-Standard Indian Corpora (After `hf auth login` in Your Terminal)
| Source | Content | License | Access Status on `Shankar1162` |
|---|---|---|---|
| **`ai4bharat/IndicVoices`** | Spontaneous conversational Hindi (`65h+` train) | `CC-BY-4.0` | **Already Approved!** |
| **`ai4bharat/Shrutilipi`** | Large-scale Hindi ASR (`~1,620h`) | `CC-BY-4.0` | **Already Approved!** |
| **`ai4bharat/Rasa`** | Expressive Hindi TTS (`50.8h`) | `CC-BY-4.0` | **Already Approved!** |
| **`ARTPARK-IISc/VAANI`** | Massive real-world district-wise Indian speech & Hindi accents | `CC-BY-4.0` | Gated `auto` (click Agree on HF) |
| **`ARTPARK-IISc/Vaani-transcription-part`** | Transcribed Vaani subset | `CC-BY-4.0` | Gated `auto` (click Agree on HF) |
| **`ai4bharat/Kathbath`** | Multi-speaker Hindi ASR corpus | `CC-BY-4.0` | Gated `auto` (click Agree on HF) |
| **`ai4bharat/Lahaja`** | Multi-accent Indian English | **`MIT`** | Gated `auto` (click Agree on HF) |
| **`ai4bharat/Svarah`** | Indian English ASR benchmark | Check card (`lic=None` in API) | Verify card before pulling |
| **`iisc_syspin_s1_0_corpus`** (via AIKosh) | Clean Hindi TTS studio corpus (`~54.9h/spk`) | `CC-BY-4.0` | Free AIKosh account |
| **`RESPIN-S1.0` (IISc / SPIRE Lab)** | 10,000+ hrs dialect-rich Indian speech (incl. Hindi) | `CC-BY-4.0` | Check exact mirror/card (`rimrafadii/respin-iisc`) |
| **Mozilla Common Voice (`hi`)** | Crowdsourced Hindi read speech | `CC0-1.0` | Moved to Mozilla Data Collective (Oct 2025) |

### Tier 3 — Your Secret Weapon (No Public Dataset Can Replace This!)
- **50h → 200–300h of your OWN consented Hinglish phone audio** (commands, names, numbers, OTP phrasing, traffic/fan/room noise, 8 kHz phone calls, short `< 4s` utterances).
- Even **1–5 hours** of your real voice + friends' voices with **signed `consent.json`** outperforms 50 hours of clean studio read speech on phone commands!

### Strictly Excluded (RED LIST — Do NOT Touch!)
| Dataset / Source | Why Excluded |
|---|---|
| `MUCS Hinglish` (`openslr.org/104`, `dianavdavidson/MUCS-Hinglish`) | **`CC-BY-SA-4.0`** (share-alike risk!) |
| `addyo07/noisy-hinglish-asr` Hinglish splits | Built from `MUCS-Hinglish` (`CC-BY-SA-4.0`)! |
| `HiACC` (`zenodo/15551669`) | `CC-BY-NC` in paper |
| `Gram Vaani` (`openslr.org/118`) | Academic-only |
| `Trelis/CoSHE-500` | **`CC-BY-NC-4.0`** |
| `naradatum/hinglish-code-switched-conversations-v1` | **`CC-BY-NC-4.0`** |
| `auraCodes/indian-english-hindi-tts-60min` | Built using **Sarvam ASR output** (EULA conflict!) |
| `ketav/hindi-youtube-asr-transcripts` | Unverified non-CC YouTube channels |
| `espeak-ng` | **`GPL`** |
| Non-CC YouTube videos / Gemini / Sarvam outputs | Copyright / EULA violation |

---

## 3. Recommended Execution Order (Best-of-the-Best Efficiency)
1. **Now (Zero Token, Running):** Merge YouTube `CC-BY` (`105` clips) + `google/fleurs` (`hi_in` dev+test + `en_us` dev) into `data/manifests/curated_manifest.jsonl`.
2. **Next (5 mins):** Authenticate `hf auth login` in your terminal + click **Agree** on `ARTPARK-IISc/VAANI`, `ai4bharat/Kathbath`, and `ai4bharat/Lahaja` (`MIT`).
3. **Pull Noise + Short Digits (Optional, ~1–3 GB):** `OpenSLR 28` (`RIRS_NOISES`, `Apache-2.0`) + `gradient-queen/spoken-digits-indian-english` (`CC0-1.0`) + `humanify/DNS-Noise` (`CC-BY-4.0`).
4. **Pull Gated Conversational Hindi (`IndicVoices` + `VAANI`)** directly on your **Cloud GPU instance** (saves local disk & downloads at 10× speed!).
5. **Run `M2` Correction Loop → `M3` Splits → Cloud GPU Baseline & Fine-Tune** (`Qwen3-ASR-1.7B` + `IndicConformer 120M`) to get real **Before % vs After %** accuracy!
