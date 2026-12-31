# Transcription & Normalization Guidelines — Baatcheet

> Operational labeling policy for Hindi (`hi`), Hinglish (`hi-en`), English (`en` / `en-IN`), and Maithili (`mai`), grounded in `docs/v2_blueprints/Baatcheet_Audio_Data_Acquisition_and_AI_Agent_Guide.pdf` §6, `src/baatcheet_stt/scoring/normalizer.py`, `src/baatcheet_stt/indic_onnx.py`, and `reports/maithili_error_analysis.json`.

---

## 1. Core Principle: Verbatim ≠ Normalized ≠ ASR Draft
1. **ASR output is a draft, never ground truth.** Store model transcripts with model name, version, decoding config, and status (`draft_*`). Only human/native-speaker-verified labels may enter `transcript_status: "human_verified"` or locked test sets.
2. **Never overwrite `transcript_verbatim`.** Store `transcript_normalised` as a separate derived field used for scoring/metrics or TTS text-prep.
3. **Never silently alter what the speaker said.** Do not translate spoken Hindi/Hinglish/Maithili into English, formal Hindi, or "cleaner" grammar.
4. **Never strip negations or repetitions.** Tokens such as `नहीं`, `मत`, `नै`, `नहि`, `not`, `no` must be preserved in both verbatim and normalized forms (`normalizer.py` `NEGATION_TOKENS`).
5. **Dual reporting rule.** Benchmark reports must publish primary raw NFC+nukta metrics **before** any optional diagnostic post-processing/normalization.

---

## 2. Verbatim vs Normalized Policy by Language

| Language | Verbatim Script & Policy | Allowed Normalization (Separate Field Only) | Never Do |
|---|---|---|---|
| **Hindi (`hi`)** | Devanagari (Unicode `NFC`); preserve spoken filler/disfluency/repetition, exact names, numbers, dates, currency, acronyms | `fold_nukta()` (NFC + precomposed/combining `U+093C` nukta folding), digit grouping comma removal (`1,50,000 → 150000`), decimal preservation (`3.14`), hyphen/slash split, punctuation strip | Do not drop `नहीं`/`मत`, do not rewrite colloquial Hindi to Sanskritized Hindi |
| **Hinglish (`hi-en`)** | **Code-mixed script:** Devanagari for Hindi words + Latin script for English words actually spoken (`"मेरा actually कल meeting है"`). Record `language_spans` when available | Same `normalize_text()` pipeline; lowercase ASCII `[A-Z]→[a-z]` only, leaving Devanagari untouched; preserve English words in Latin script | Do not transliterate English insertions into Devanagari or translate Hindi into English in verbatim; do not promote `youtube_cc_by` dual-ASR drafts without human review |
| **English (`en` / `en-IN`)** | Latin script (`NFC`); preserve spoken Indian English phrasing, numbers, proper nouns, acronyms | Lowercase ASCII `[A-Z]→[a-z]`, digit comma removal, decimal preservation, punctuation strip | Do not "correct" Indian English grammar or silently normalize spoken digits differently from reference |
| **Maithili (`mai`)** | Devanagari (`NFC`) preserving authentic Mithila lexical forms (e.g., `नै`/`नहि`, `छैथ`/`छथि`, `कएल`/`कयल`, `होयत`/`होइत`, `अछि`, `सँ`, `मे`, `के`, `सभक`) and exact speaker spacing | Primary: `NFC` + nukta fold. Safe CTC-artifact cleanup (`clean_indic_ctc_text()`): collapse impossible repeated matras. Diagnostic-only: clitic spacing & panchama-varna folding (see §3!) | Do not force Hindi orthography/verbs over Maithili; do not hide raw WER behind diagnostic clitic/panchama folding |

### Special Tags & Uncertainty (Verbatim)
- Mark unintelligible spans with timestamps and `[unintelligible]` rather than guessing.
- Preserve speaker turns and flag overlapping speech (`overlap: true`) separately.
- Special QA pass required for: **proper names, places, phone/ID numbers, dates, currency/amounts, OTPs, acronyms, and technical terms**.
- Sensitive PII (phone numbers, addresses, account/OTP details) must be quarantined or redacted under documented policy before training.

---

## 3. Empirical Maithili Findings (`reports/maithili_error_analysis.json`)

Evaluated on `data/manifests/maithili_benchmark.jsonl` (`60` clips, `784` reference words, `Firoj112/maithili_syspin_female_tts_22050` shard 0, `IndicConformer-Mai 120M int8 ONNX`):

### A. Headline vs Diagnostic Normalization Ladder
| Variant | Macro WER | Macro Word Acc | Macro CER | Macro Char Acc | Micro Edit Detail |
|---|---:|---:|---:|---:|---|
| Pre-NFC raw Unicode | `0.4941` | `50.59%` | `0.1249` | `87.51%` | `390/784` word, `498/4194` char |
| **Primary: NFC + nukta fold** | **`0.4892`** | **`51.08%`** | **`0.1210`** | **`87.90%`** | `386/784` word, `480/4187` char |
| NFC + collapse same matra | `0.4840` | `51.60%` | `0.1186` | `88.14%` | `382/784` word, `469/4187` char |
| NFC + same matra + stacked `ि` | `0.4813` | `51.87%` | `0.1182` | `88.18%` | `380/784` word, `467/4187` char |
| Diagnostic: Maithili clitic-attached (NFC) | `0.4327` | `56.73%` | — | — | `308/715` word (`ref` units merged) |
| Diagnostic: Clitic + same matra | `0.4247` | `57.53%` | — | — | `302/715` word |
| Diagnostic: Panchama-varna→anusvara + dmatra | `0.4712` | `52.88%` | `0.1059` | `89.41%` | `374/784` word, `423/4153` char (`nospace CER 0.1005 / 89.95%`) |
| Diagnostic: Panchama-varna + clitic | `0.4007` | `59.93%` | — | — | `289/715` word |

### B. Three Verified Root Causes Driving Maithili Errors

1. **CTC Doubled Vowel Matras (`18` in hyp, `0` in ref):**
   - Observed impossible sequences in hypothesis: `ाा` (`8×`), `ीी` (`5×`), `िि` (`3×`), `िी` (`2×`).
   - **Rule:** Apply `clean_indic_ctc_text()` (`src/baatcheet_stt/indic_onnx.py`) — safe Unicode `NFC` + collapse impossible repeated matras (`दानाावला → दानावला`, `नहिी → नहि`). Because `0` valid occurrences exist in the `784`-word reference, collapsing these is a safe display/post-processing cleanup. **Always keep raw CTC output logged alongside cleaned text.**

2. **Postposition / Clitic Spacing (`62` `space_del`, `7` `space_ins`, `14.38%` of all `480` char edits):**
   - `IndicConformer-Mai` systematically merges Maithili postpositions/clitics (`सँ`, `मे`, `के`, `सभक`) onto the preceding noun, e.g.:
     - `वस्तु सभक निर्यात सँ देश मे` → `वस्तुसभक निर्यातसँ देशमे`
     - `फसल के` → `फसलके`, `तरकारी मे` → `तरकारीमे`, `गाछ मे` → `गाछमे`, `दार्शनिक सँ` → `दार्शनिकसँ`, `भेड सभक` → `भेडसभक`
   - Exact boundary-only merges/splits account for **`28/386` word edits (`7.25%`, `3.57` micro WER pts)** under NFC (`37/382`, **`9.69%`** after doubled-matra collapse).
   - **Labeling rule (Human Verbatim):** Annotate Maithili postpositions **consistently detached** (`देश मे`, `फसल के`, `निर्यात सँ`, `वस्तु सभक`) unless an established lexicalized compound dictates otherwise (e.g. avoid splitting `बैंकनोट` → `बैंक नोट`, `बच्चाकालक` → `बच्चा कालक`). Record a **diagnostic clitic-attached score** separately so spacing convention noise is never confused with acoustic/lexical accuracy!

3. **Panchama-Varna Conjuncts vs Anusvara (`ं` `U+0902` → `्` `U+094D`, `25×` — #1 non-spacing char error!):**
   - `IndicConformer-Mai` emits classical **panchama-varna** nasal conjuncts (`ङ्`, `ञ्`, `ण्`, `न्`, `म्`) where modern corpora/references emit **anusvara** (`ं`):
     - `संग` (ref) vs `सङ्ग` (hyp) (`2×`)
     - `अंक` (ref) vs `अङक` (hyp) (`2×`)
     - `क्रांतिक` (ref) vs `क्रान्तिके` (hyp) (`2×`)
   - Additional frequent lexical/orthographic pairs in Maithili: `नै` vs `नहि` (`2×`), `तँ` vs `तऽ` (`2×`), `कएल` vs `कयल` (`2×`), `होयत` vs `होइत` (`2×`), `केनाई` vs `केनाइ` (`2×`), plus `ि↔ी` (`16×` combined), `ु↔ू` (`9×` combined), `ं↔न` (`4×`), `ं↔ँ` (`3×`).
   - **Labeling rule:**
     - **Verbatim transcript:** Follow the exact orthographic convention used in the source/standard Maithili corpus (do not mix `ं` and `ङ्/न्` randomly within one dataset version). Record which nasal convention a manifest uses (`anusvara_modern` vs `panchama_varna_traditional`).
     - **Evaluation:** Report raw NFC+nukta WER/CER first, then optional **diagnostic panchama-varna→anusvara equivalence** as a secondary line item (`WER 0.4892 → 0.4712`, `CER 0.1210 → 0.1059`). **Do NOT fold `नै/नहि`, `कएल/कयल`, or vowel lengths (`ि/ी`, `ु/ू`) in primary scoring**, as those represent genuine lexical/phonetic variation (`249/302` NFC word substitutions).

---

## 4. Exact Scoring Pipeline Order (`src/baatcheet_stt/scoring/normalizer.py`)
Every standard STT evaluation in this repo uses:
1. Unicode `NFC` + canonical nukta folding (`fold_nukta()`).
2. Remove digit grouping commas (`1,50,000 → 150000`); preserve decimal points inside digits (`3.14`).
3. Split hyphens/slashes (`-`, `/`, `‐`, `–`, `—`, `\`) into spaces.
4. Keep Unicode Letters (`L*`), Combining Marks (`M*`), Numbers (`N*`), whitespace, and preserved decimal points; drop punctuation (`P*`), symbols (`S*`), and controls (`C*`).
5. Lowercase ASCII `[A-Z] → [a-z]` only.
6. Collapse whitespace. Never remove negations or repeated words.

---

## 5. Minimum Per-Record Labeling Metadata
Every supervised or locked-eval record should carry:
- `sample_id`, `source_id`, `license`, `rights_status` (`ALLOW` / `ALLOW_WITH_CONDITIONS`)
- `language` (`hi`, `hi-en`, `en`, `en-IN`, `mai`) + optional `language_spans`
- `transcript_verbatim`, `transcript_normalised`
- `transcript_status` (`asr_draft` | `human_verified` | `needs_second_review`)
- `orthography_policy` (for `mai`: e.g. `anusvara_modern` + `postposition_detached`)
- `reviewer_id` (anonymized), `reviewed_at` (ISO-8601), `original_checksum` (`sha256:...`)
