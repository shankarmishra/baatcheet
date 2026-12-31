# Data Rights Register — Baatcheet ("Hey Mitter")

> Formal rights and permission gate implementing `docs/v2_blueprints/Baatcheet_Audio_Data_Acquisition_and_AI_Agent_Guide.pdf` §3 & §12.  
> **Ownership:** 100% private (`m9_public_release: false`).  
> **Last audited:** `2026-12-31`  
> **Core rule:** Public accessibility is **NOT** permission to download, extract, transcribe, or train ML models. Every source must pass `ALLOW / ALLOW_WITH_CONDITIONS / HOLD / REJECT` before acquisition or supervised training. **ASR-draft ≠ ground truth.**

## 1. Decision Summary Counts

| Scope | `ALLOW` | `ALLOW_WITH_CONDITIONS` | `HOLD` | `REJECT` | Total Entries |
|---|---:|---:|---:|---:|---:|
| **Table A — `data/registry/sources.json`** | **4** | **10** | **1** | **0** | **15** |
| **Table B — Maithili, TTS, Brain & Excluded Corpora** | **1** | **5** | **0** | **10** | **16** |
| **Combined Register Total** | **5** | **15** | **1** | **10** | **31** |

*Note: Table B's `1` grouped `license_policy.py` blocklist entry covers 6 additional hard-banned sources/APIs (`SLR104`, `SLR118`, `HiAcc`, `bodhan-ai/indic-transcribe-core`, `Gemini API output`, `Sarvam API output`). Zero `HOLD` or `REJECT` sources appear in `train.jsonl`, `dev.jsonl`, `benchmark.jsonl`, or `sealed.jsonl`.*

---

## 2. Table A — Registered Sources (`data/registry/sources.json`)

| `source_id` | Repo / Canonical Reference | License | Gated | Languages | Commercial / ML Status | Attribution / Conditions | Active Manifest Presence | Decision |
|---|---|---|---|---|---|---|---|---|
| `fleurs_hi_in` | `google/fleurs` (`train, dev, test`) | `CC-BY-4.0` | No | `hi` | Permitted with attribution | Credit Google FLEURS (`CC-BY-4.0`); preserve human-verified splits | `train`: `1,252`, `dev`: `186`, `bench`: `200`, `sealed`: `200` | **`ALLOW`** |
| `fleurs_en_us` | `google/fleurs` (`dev, test`) | `CC-BY-4.0` | No | `en` | Permitted with attribution | Credit Google FLEURS (`CC-BY-4.0`); preserve human-verified splits | `train`: `33`, `dev`: `3`, `bench`: `4`, `sealed`: `6` | **`ALLOW`** |
| `spoken_digits_en_in` | `gradient-queen/spoken-digits-indian-english` | `CC0-1.0` | No | `en-IN` | Public domain dedication | No attribution required (logged for provenance) | `train`: `7`, `dev`: `2`, `bench`: `2`, `sealed`: `5` | **`ALLOW`** |
| `openslr28_rirs_noises` | `https://www.openslr.org/resources/28/rirs_noises.zip` | `Apache-2.0` | No | `non-speech` | Permitted with notice | Retain Apache-2.0 notice; **strictly SLR28 only** (never SLR104/SLR118) | Augmentation / wake noise (`rejected_manifest`: `4`) | **`ALLOW`** |
| `indicvoices` | `ai4bharat/IndicVoices` | `CC-BY-4.0` | Yes (`Shankar1162`) | `hi`, `hi-en` | Conditional | Accept HF gated card terms; CC-BY-4.0 attribution; verify version before batch download | Not in current active splits | **`ALLOW_WITH_CONDITIONS`** |
| `shrutilipi` | `ai4bharat/Shrutilipi` | `CC-BY-4.0` | Yes (`Shankar1162`) | `hi` | Conditional | Explicit HF card confirmation required; CC-BY-4.0 attribution; check alignment noise | Not in current active splits | **`ALLOW_WITH_CONDITIONS`** |
| `rasa` | `ai4bharat/Rasa` | `CC-BY-4.0` | Yes (`Shankar1162`) | `hi` | Conditional | Accept HF gated card; CC-BY-4.0 attribution; verify speaker/voice-model consent for TTS cloning | Used upstream by `indic_tiny_tts_hindi` | **`ALLOW_WITH_CONDITIONS`** |
| `syspin` | `iisc_syspin_s1_0_corpus` | `CC-BY-4.0` | No | `hi`, `hi-en` | Conditional | Credit IISc SPIRE Lab (`SYSPIN-Dataset-Terms.pdf`); **speaker consent for voice-model release is not documented by source** (verify prior to commercial TTS release) | Not in active STT splits | **`ALLOW_WITH_CONDITIONS`** |
| `user_consented_hinglish` | `user_consented_hinglish` | `OWN-CONSENT-V3` | No | `hi`, `hi-en` | Conditional | Requires valid `consent.json` sidecar (`consent_id`, `commercial_ai_training: true`, `withdrawal_supported: true`, `withdrawn: false`) | None currently ingested | **`ALLOW_WITH_CONDITIONS`** |
| `vaani_iisc` | `ARTPARK-IISc/VAANI` | `CC-BY-4.0` | Yes (`Shankar1162`) | `hi`, `hi-en` | Conditional | Accept HF gated card; CC-BY-4.0 attribution; verify subset-level terms | Not in current active splits | **`ALLOW_WITH_CONDITIONS`** |
| `kathbath` | `ai4bharat/Kathbath` | `CC-BY-4.0` | Yes (`Shankar1162`) | `hi` | Conditional | Accept HF gated card; CC-BY-4.0 attribution | Not in current active splits | **`ALLOW_WITH_CONDITIONS`** |
| `lahaja` | `ai4bharat/Lahaja` | `MIT` | Yes (`Shankar1162`) | `en-IN` | Conditional | Accept HF gated card; retain MIT copyright & license notice | Not in current active splits | **`ALLOW_WITH_CONDITIONS`** |
| `svarah` | `ai4bharat/Svarah` | `CC-BY-4.0` | Yes (`Shankar1162`) | `en-IN` | Conditional | Accept HF gated card; CC-BY-4.0 attribution | Not in current active splits | **`ALLOW_WITH_CONDITIONS`** |
| `dns_noise` | `humanify/DNS-Noise` | `CC-BY-4.0` | No | `non-speech` | Conditional | CC-BY-4.0 attribution; verify upstream DNS Challenge noise lineage before commercial redistribution | Not in active STT splits | **`ALLOW_WITH_CONDITIONS`** |
| **`youtube_cc_by`** | `youtube_cc_by` | `CC-BY-YOUTUBE` | No | `hi`, `hi-en` | **BLOCKED pending rights evidence** | **NO arbitrary YouTube ripping.** YouTube ToS restricts downloading & automated access; requires per-URL written rightsholder permission OR verified official export route, plus human transcript verification | **`130` clips in `pending_hinglish_queue.jsonl` (`129` `draft_indic_awaiting_consensus`, `1` `empty_audio`) — QUARANTINED; `0` in `train/dev/bench/sealed`** | **`HOLD`** |

---

## 3. Table B — Maithili, TTS, Brain & Excluded/Banned Corpora

| `source_id` | Repo / Artifact | License | Languages | Notes / Conditions / Rejection Reason | Decision |
|---|---|---|---|---|---|
| `bansal123_maithili_chat` | `Bansal123/maithili-instruction-tuning` | `MIT` | `mai` | `125` pure chats in `data/manifests/maithili_chat_mit.jsonl`; retain MIT notice. Used in `brain_sft_v5.jsonl` (`22` eval rows). | **`ALLOW`** |
| `firoj112_maithili_syspin_f` | `Firoj112/maithili_syspin_female_tts_22050` | `CC-BY-4.0` | `mai` | `~30 h` studio TTS corpus (shard 0 verified `1,812` rows; `60` clips in `maithili_benchmark.jsonl`). Credit IISc/SYSPIN + CC-BY-4.0; verify speaker consent for voice-model release; add explicit `verification_status` field. | **`ALLOW_WITH_CONDITIONS`** |
| `syspin_maithili_vits_f` | `SYSPIN/tts_vits_coquiai_MaithiliFemale` (`mt_female_vits_30hrs.pt`) | `CC-BY-4.0` | `mai` | Local checkpoint (`317.85 MiB`). No `LICENSE` file currently bundled inside `models/tts/syspin_maithili_female/`; archive license evidence & confirm speaker consent before release. | **`ALLOW_WITH_CONDITIONS`** |
| `syspin_maithili_vits_m` | `SYSPIN/tts_vits_coquiai_MaithiliMale` (`mt_male_vits_30hrs.pt`) | `CC-BY-4.0` | `mai` | Local checkpoint (`317.85 MiB`). No `LICENSE` file currently bundled inside `models/tts/syspin_maithili_male/`; archive license evidence & confirm speaker consent before release. | **`ALLOW_WITH_CONDITIONS`** |
| `indic_tts_mini_24k_ccby` | `sulabhkatiyar/indic-tts-mini-24k` (`hi_F` `19.22h`, `hi_M` `17.75h`, `hi_lim_M` `21.25h`, `en_lim_F` `21.12h`, `en_lim_M` `21.07h`) | `CC-BY-4.0` | `hi`, `en-IN` | Non-gated studio voices (~100.41 h total). Attribution to Rasa / SYSPIN/LIMMITS required; verify speaker consent for LIMMITS voice-model release. **`en_F`/`en_M` are NOT included here (see `REJECT` below).** | **`ALLOW_WITH_CONDITIONS`** |
| `indic_tiny_tts_weights_ccby` | `sulabhkatiyar/indic-tiny-tts-hindi` & `indic-tiny-tts-english` (ONNX weights + Vocos) | `CC-BY-4.0` (weights) / `MIT` (Vocos + code) | `hi`, `en-IN` | Local ONNX runtime models. Credit model, Rasa / LIMMITS 2024, and `charactr/vocos-mel-24khz` (LibriTTS `CC-BY-4.0`). English `LICENSE.md` flags undocumented speaker consent for voice-model release in source. Exclude `textnorm/_data/romanised/`. | **`ALLOW_WITH_CONDITIONS`** |
| `indic_tiny_tts_textnorm_romanised` | `models/tts/indic_tiny_tts_*/indic_tiny_tts/textnorm/_data/romanised/` | **`CC-BY-SA-4.0`** | `hi`, `en-IN` | **Share-alike (`CC-BY-SA-4.0`) is banned** by repo policy (`license_policy.py`). Do NOT bundle, copy, or redistribute this subdirectory. | **`REJECT`** |
| `springlab_indictts_en` | `SPRINGLab/IndicTTS-English` (`en_F` / `en_M`) | Custom IITM IndicTTS | `en-IN` | NOT `CC-BY-4.0`; explicitly excluded in `docs/TTS_CLEAN_CORPUS_PLAN.md`. Use `en_lim_F` / `en_lim_M` instead. | **`REJECT`** |
| `f5_tts` | `SWivid/F5-TTS` | `CC-BY-NC` | multi | Non-commercial restriction banned. | **`REJECT`** |
| `mms_tts_hin` | `facebook/mms-tts-hin` | `CC-BY-NC` | `hi` | Non-commercial restriction banned. | **`REJECT`** |
| `bolo_mms_tts_maithili` | `bolo-mms-tts-maithili` | `CC-BY-NC` | `mai` | Non-commercial restriction banned. | **`REJECT`** |
| `indic_seamless` | `ai4bharat/indic-seamless` | `CC-BY-NC` | multi | Non-commercial restriction banned. | **`REJECT`** |
| `espeak_ng_phonemizer` | `espeak-ng`, `phonemizer` | `GPL` | multi | GPL copyleft banned. | **`REJECT`** |
| `veena_hinglish_private` | `akh99/veena-hinglish` | Private / HTTP 401 | `hi-en` | No authorized access; private repo. | **`REJECT`** |
| `perla_qwen3_tts_v4` | `Perla Qwen3-TTS 0.6B v4` | Proprietary teacher (`hi-IN-SwaraNeural`) | `hi` | README cites proprietary neural teacher + pronunciation defect (`README.md`). | **`REJECT`** |
| `license_policy_blocklist` | `MUCS Hinglish (SLR104)`, `Gram Vaani (SLR118)`, `HiAcc (Zenodo 15551669 / PMC12329218)`, `bodhan-ai/indic-transcribe-core`, `Gemini API output`, `Sarvam API output` | Banned / Competitor / Academic | multi | Hard-blocked in `src/baatcheet_stt/data/license_policy.py` (`BANNED_SOURCE_TOKENS` & `_BANNED_SOURCE_URL_PATTERNS`). | **`REJECT`** |

---

## 4. `youtube_cc_by` Quarantine Verification (`2026-12-31`)

Live audit of `data/manifests/*.jsonl` confirms:
- `train.jsonl` (`1,292` rows): `fleurs_hi_in` (`1,252`), `fleurs_en_us` (`33`), `spoken_digits_en_in` (`7`) → **`0` `youtube_cc_by`**
- `dev.jsonl` (`191` rows): `fleurs_hi_in` (`186`), `fleurs_en_us` (`3`), `spoken_digits_en_in` (`2`) → **`0` `youtube_cc_by`**
- `benchmark.jsonl` (`206` rows): `fleurs_hi_in` (`200`), `fleurs_en_us` (`4`), `spoken_digits_en_in` (`2`) → **`0` `youtube_cc_by`**
- `sealed.jsonl` (`211` rows): `fleurs_hi_in` (`200`), `fleurs_en_us` (`6`), `spoken_digits_en_in` (`5`) → **`0` `youtube_cc_by`**
- `pending_hinglish_queue.jsonl` (`130` rows): `youtube_cc_by` (`130`: `129` `draft_indic_awaiting_consensus`, `1` `empty_audio`) → **QUARANTINED (`HOLD`, ASR-draft only, NOT ground truth)**
- `rejected_manifest.jsonl` (`1,547` rows): `fleurs_hi_in` (`1,145`), `fleurs_en_us` (`394`), `youtube_cc_by` (`4`), `openslr28_rirs_noises` (`4`) → excluded from training/eval.

**Release criteria to lift `HOLD` on any `youtube_cc_by` item:**
1. Creator/rightsholder provides original media file + written permission covering download, audio extraction, transcription, ML training, and commercial use (if applicable), OR platform provides an authorized download/export route with verified terms.
2. Third-party rights (background music, co-speakers) are cleared.
3. Human/native-speaker verifies the verbatim transcript (dual-ASR consensus alone is NOT ground truth).

## 5. Required Code Follow-Up (Gap Identified)
- Update `src/baatcheet_stt/data/license_policy.py` so `CC-BY-YOUTUBE` is no longer unconditionally in `ALLOWED_LICENSES` without a verified `permission_document` sidecar / `HOLD` override.
- Update `data/registry/sources.json` to add `decision` field (`ALLOW` / `ALLOW_WITH_CONDITIONS` / `HOLD` / `REJECT`) and `checked_at` date matching this register.
- Add bundled `LICENSE` / attribution notice files into `models/tts/syspin_maithili_female/` and `models/tts/syspin_maithili_male/`.
- Ensure packaging scripts explicitly exclude `indic_tiny_tts/textnorm/_data/romanised/` (`CC-BY-SA-4.0`).

*Disclaimer: This is a technical governance register, not legal advice. Obtain qualified Indian legal review (Copyright Act, 1957 §§14 & 52) before any commercial distribution or voice-cloning deployment.*
