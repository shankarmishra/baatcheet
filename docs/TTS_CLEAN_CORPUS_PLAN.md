# Clean `CC-BY-4.0` TTS Fine-Tuning Corpus Audit (`2026-12-31`)

**Goal:** Human-level Hindi + Hinglish + Indian English + Maithili TTS fine-tuning on **100% permissive `CC-BY-4.0` studio audio** (zero NC, zero SA, zero GPL, zero private/401 repos).

## Verified `CC-BY-4.0` Studio Voices (`~130+ hrs` Total)
| Voice ID | Language | Source Repo | Hours | License | Status |
|---|---|---|---:|---|---|
| `hi_F` | Hindi (F) | `sulabhkatiyar/indic-tts-mini-24k` (AI4Bharat Rasa) | `19.22 h` | **`CC-BY-4.0`** | Verified non-gated |
| `hi_M` | Hindi (M) | `sulabhkatiyar/indic-tts-mini-24k` (AI4Bharat Rasa) | `17.75 h` | **`CC-BY-4.0`** | Verified non-gated |
| `hi_lim_M` | Hindi (M) | `sulabhkatiyar/indic-tts-mini-24k` (SYSPIN/LIMMITS) | `21.25 h` | **`CC-BY-4.0`** | Verified non-gated |
| `en_lim_F` | Indian EN (F) | `sulabhkatiyar/indic-tts-mini-24k` (SYSPIN/LIMMITS) | `21.12 h` | **`CC-BY-4.0`** | Verified non-gated |
| `en_lim_M` | Indian EN (M) | `sulabhkatiyar/indic-tts-mini-24k` (SYSPIN/LIMMITS) | `21.07 h` | **`CC-BY-4.0`** | Verified non-gated |
| `syspin_mai_F` | Maithili (F) | `Firoj112/maithili_syspin_female_tts_22050` | `~30 h` | **`CC-BY-4.0`** | Shard 0 verified (`1,812` rows) |

## Explicitly EXCLUDED (License Hygiene)
- `en_F` / `en_M` (`SPRINGLab/IndicTTS-English`): Custom IITM IndicTTS licence (NOT `CC-BY-4.0`) — **excluded**! Use `en_lim_F` / `en_lim_M` instead.
- `SWivid/F5-TTS`, `facebook/mms-tts-hin`, `bolo-mms-tts-maithili`, `ai4bharat/indic-seamless`: `CC-BY-NC` — **excluded**!
- `espeak-ng`, `phonemizer`: `GPL` — **excluded**!
- `akh99/veena-hinglish`: Private / HTTP 401 — **excluded**!

## Fine-Tuning Queue (Kaggle `GPU T4 ×2`)
1. Collect **`Baatcheet-Brain v5`** (`1,125` rows incl. Maithili `MIT`, currently running V14).
2. Run **`Qwen3-ASR 1.7B` LoRA V4** (`StopIteration` fixed + `-100` label masking).
3. LoRA / SFT fine-tune **`Indic-Parler-TTS`** (`hi_F`, `hi_M`, `en_lim_F`, `en_lim_M` `CC-BY-4.0` subsets) & **`Veena-TTS 3B`** for locked 9-voice lineup (keeping `Ladki #5` excluded).
4. Continue pure native Maithili evaluation (`SYSPIN` male/female) + human-mic `"Hey Mitter"` wake validation on device.
