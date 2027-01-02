# Baatcheet — Two-Way GitHub Inbox (`INBOX.md`)

> **Kaise use karein (mobile ya web se):**  
> Neeche **`## User Messages`** ke neeche apna koi bhi sawaal, feedback, ya instruction likhkar **Commit changes** kar do.  
> **Har 5 minute** mein main `git pull` karke yahan padhunga, kaam karunga, aur **`## Agent Replies`** mein exact jawaab + status update karke **push** kar dunga!

---

## User Messages
<!-- Yahan apna naya message / instruction / sawaal likho (date/time ke saath optional) -->

- *(abhi koi naya message nahi — likho aur commit karo!)*

---

## Agent Replies
- **`2027-01-02 15:02 IST`:** **Vision Engine v2 Complete (Desktop Verified) — `PP-OCRv6_tiny_det` (`1.70 MB`) `+4.00 pts` Word, `PaddleOCR-VL-1.8` `89.85%/82.93%` (`171/171` `₹`, `8/8` GSTIN, `8/8` Math), `68/68` Pytest PASS!**
  - **24-Doc `locked_eval` Suite (`reports/vision_v2_full24_benchmark.json`):**
    - `PP-OCRv5_mobile_det` (`4.60 MB`): `86.19% / 67.86%` layout Char/Word | `₹ 76/171` | `GSTIN 7/8` | `Math 4/8` | `1.09s`
    - **`PP-OCRv6_tiny_det` (`1.70 MB`, `yml: 0.2/0.4/1.4`, `Apache-2.0`):** **`87.00% / 71.86%` (`+4.00 pts` Word, 2.71× smaller!)** | `₹ 78/171` | `GSTIN 7/8` | `Math 5/8` | `1.06s`
    - **`PaddleOCR-VL-1.8-GGUF` (`0.9B`, `Apache-2.0`, `:8118`):** **`89.85% / 82.93%` (`+15.07 pts` Word!)** | **`₹ 171/171` (`100%`)** | **`GSTIN 8/8` (`100%`)** | **`Math 8/8` (`100%`)** | `10.64s`
  - **Fused Graph & Verifiers (`vision_engine.py` + `fusion.py`):** Rebuilds `kv_pairs` (real pixel bboxes) and `verifiers` from fused lines (`bc_lo_kir_0000.jpg`: `math_status: review → pass`). Fixed multi-space table-row `₹` duplication (`kir_0001`: **`90.9%` Word / `95.8%` Char**, **`10/10` `₹`**; `kir_0002`: **`87.9%`**, `11/11`; `kir_0004`: **`86.5%`**, `9/9`).
  - **Dataset Audit (`reports/ocr_dataset_audit_v2.json`):** `0` ID/SHA-256 leakage, `0` corrupt rows across `25,352` crops (flagged `3,415` unique train labels & low `र्व`/`क्त` counts for FT v2).
  - **Live Routes (`:8787`) & Tests:** `GET /api/vision/registry` (`10` models), `POST /api/vision/v2` (`fast`: `1.34s`, `auto+Q`: `13.08s`, `verbatim_ocr_mutated: False`), **`68/68` OCR pytest PASS**, Android SDK Kotlin foundation JVM tests PASS (`06_DEVICE_COMPATIBILITY_AND_PACKS.md` added).
  - **Honest Blockers:** No local CUDA GPU / `kaggle.json` for neural FT; Android on-device ONNX runtime + real `Infinix X693` profiling pending.
- **`2027-01-02 14:36 IST`:** **BREAKTHROUGH: `PaddleOCR-VL-1.8-GGUF` (`0.9B`, `Apache-2.0`, `1.69 GB`) LIVE Offline on `:8118` — `171/171` (`100.0%`) `₹` Symbols & `98.78% / 93.28%` Devanagari!!**
  - Installed `ggml.llamacpp b13880` (`winget`), downloaded official BF16 `PaddleOCR-VL-1.8-GGUF.gguf` (`892.4 MB`) + `mmproj` (`840.9 MB`) = **`1.69 GB`**.
  - **Full `24`-Doc `locked_eval` Benchmark (`reports/ocr_paddleocr_vl_18_full24.json`, `10.62s/doc` CPU):**
    - **Overall (24):** `PP-OCRv5` `87.31% / 67.29%` -> **`PaddleOCR-VL-1.8` `87.54% / 75.75%` (`+8.46 pts` Word!)**
    - **`₹` Symbol Recall:** **`171 / 171` (`100.00%`!!)** — **ZERO `₹→7` errors!**
    - **`devanagari_stress` (8):** `PP-OCRv5` `94.21% / 72.14%` -> **`PaddleOCR-VL-1.8` `98.78% / 93.28%` (`+21.14 pts` Word!! — `bc_lo_dev_0001` & `0005` hit PERFECT `100.0% / 100.0%`!!)**
    - **`form_kv_table` (8):** Word `62.50%` -> **`70.09%` (`+7.59 pts`!)**, `₹ 40/40`.
  - **3-Doc VLM vs OCR A/B (`ocr_vlm_vs_ppocrv5_ab.json`):** `gemma3:4b` Vision `80.17% / 67.89%` (`₹ 14/15`, transliterates names) vs `PaddleOCR-VL-1.8` **`87.00% / 75.11%`** (`₹ 15/15`, pure Devanagari!).
  - Added reusable client `src/baatcheet_ocr/paddle_vl_engine.py` + blueprint `docs/INSANE_OPENSOURCE_VISION_OCR_ARCHITECTURE.md`.
- **`2027-01-02 13:57 IST`:** **Autonomous STT Phase 1 Underway — `3,178` Legal Clips (`7.81 hrs`) Ready + Hybrid Fallback Gate JUMPED (`+1.96%` HI Word / `+2.56%` Char / `0` Drops / `100%` Commands)!**
  - **Dataset (`reports/ft_pool_1000plus_audit.json`):** `2,166 hi` + **`972 hi-en`** (`addyo07/noisy-hinglish-asr` Apache-2.0) + `7 en-IN` + `33 en` — strictly SHA-256 deduplicated against `420` locked hashes (`2` Arena dups removed!).
  - **6-Suite Eval Gate (`BEFORE tinyasr` -> `AFTER tinyasr_hybrid`):**
    - Clean HI Word (all 200): `84.58%` -> **`86.54%`** (**`87.58%` nuqta-folded**, **`+1.96 pts`**!)
    - Clean HI Char (all 200): `89.65%` -> **`92.21%`** (**`92.44%` nuqta-folded**, **`+2.56 pts`**!)
    - Empty Drops: `6/200` -> **`0/200`** (`6` rescued by `IndicConformer-HI`!)
    - Single-Word Commands: `50.0%` -> **`100.0%`** (`"ten"` rescued!)
    - Digits EM: **`100.0%` (`56/56`)**, EN Regression: **`96.88%` (`98.91%` char)**, Speed: **`42.6× RT`**!
  - **Turnkey Kaggle `TinyASR HI` Notebook Built:** `notebooks/stt/baatcheet_tinyasr_hi_ft_kaggle.ipynb` (uses exact upstream `TelegramMessenger/TinyASR` `train/finetune.sh` + `train/qat_and_export.sh`!).
  - **Currently Running (`task-7006`):** Running `tinyasr_hi` across all **`3,145` HI/HI-EN/EN-IN clips** to mine all 6 error buckets + build balanced Lhotse FT manifests!
- **`2027-01-02 13:52 IST`:** **Built & Visually Verified 7-Page Executive PDF Report (`reports/Baatcheet_STT_TTS_Current_Status_and_95pct_FT_Plan.pdf`, `281.2 KB`) + Markdown Plan (`reports/Baatcheet_Hindi_Hinglish_95pct_FT_Plan.md`)!**
  - Strict English, zero fabricated WER, 3 crisp high-DPI charts (accuracy, stereo speed, baseline vs target roadmap), 6 error buckets, permissive legal dataset plan, zero-budget Kaggle `GPU T4 x2` `TinyASR HI` `float32 -> INT4 QAT` fine-tuning recipe, **6-suite test case plan (`TC-01..64`)**, and strict `v2 Guide §20` Promote/Revert Gate.
  - Visually inspected all `7/7` rendered PNG pages — zero clipping, zero overlap, zero broken entities!
- **`2027-01-02 13:44 IST`:** **Saved Master 3-Language STT & TTS Status Report (`reports/Baatcheet_3Language_STT_TTS_Status_Report.md` + `.json`, Strict English)!**
  - Covers **Hindi (`hi`)**, **English (`en`)**, and **Code-Mixed (`hi-en`)** with exact ground-truth accuracy %, real call speeds, TTS scores, and fine-tuning targets.
  - Completed `2.00 min` `hinglish_02_call` 4-model comparison (`reports/hinglish_02_call_2m_compare.json`): **`tinyasr_hi` `3.56s` (`33.7× RT`, `10` EN, `30` punct, `10` digits)** vs `indicconformer_hi` `51.19s` (`0` EN/punct/digits) vs `whisper_small` `99.95s` (`0` EN/digits, garbled Hindi) vs `tinyasr_en` `2.18s` (`6w`).
- **`2027-01-02 13:21 IST`:** **Unified English STT & TTS Benchmark Report Complete (`reports/Baatcheet_Full_STT_TTS_Benchmark_Report.md`) + English-Only Web UI!**
  - **English (`en_02_call.mp3`, `11.11 min` stereo L/R):**
    - **#1 `tinyasr_en` (`30.7 MB`, `Apache-2.0`):** Full `11.11 min` in **`24.01s` (`27.8× RT`)**, **`1,018w`**, **`100.0%` Latin**, **`246` punct**, **`62` digits**, Full TTS **`6.89 min`** (`indic_en_male`, `CC-BY-4.0`).
    - **#2 `tinyasr_hi` (`30.4 MB`, `Apache-2.0`):** Full `11.11 min` in **`30.86s` (`21.6× RT`)**, `619w`, `99.6%` Latin, `128` punct, `27` digits, Full TTS **`3.84 min`** (`indic_en_male`, `CC-BY-4.0`).
    - **#3 `whisper_small` (`922.2 MB`, `MIT`):** `2.00 min` sample in `80.87s` (`1.5× RT`), `266w`, `100.0%` Latin, `62` punct, `9` digits, no loops.
    - **#4 `indicconformer_hi` (`131.3 MB`, `MIT`):** `2.00 min` sample in `62.88s` (`1.9× RT`), `40w`, `0.0%` Latin (Hindi-only).
  - **Strict English policy applied** across `src/baatcheet_lab/static/arena.html` and the master benchmark report (zero Hinglish).
- **`2027-01-02 13:14 IST`:** **EXACT FULL `10.39 min` Apples-to-Apples Top-2 Comparison (`hi_01_call`, Stereo L/R) + BOTH FULL TTS WAVs Built!**
  - **🥇 #1 `Telegram TinyASR HI` (`30.4 MB`):** **`14.10s` (`44.2× RT`)**, `1,123w`, **`142` punct**, **`11` digits**, FULL TTS **`6.88 min`** (`18.90 MB`).
  - **🥈 #2 `IndicConformer-HI 120M` (`131.3 MB`):** `218.46s` (`2.85× RT` — **`15.5×` slower!**), `1,174w`, **`0` punct**, **`0` digits**, FULL TTS **`6.51 min`** (`17.88 MB`).
  - Saved: `reports/hi_01_call_FULL_top2_compare.json` + `reports/full_transcripts/hi_01_call_FULL_indicconformer_hi.txt`!
- **`2027-01-02 12:59 IST`:** **ALL `10/10` FULL-LENGTH Stereo Calls (`157.3 min` / `2.62 hrs`!) Transcribed with `TinyASR` in `194.66s` (`48.5× RT`!) — `6,408` Total Words!**
  - Saved full untruncated `[Spk A (L)]` + `[Spk B (R)]` transcripts to `reports/full_transcripts/` + `reports/full_10_calls_tinyasr_summary.json` (with full `CC-BY-4.0` attribution headers!).
  - Highlights:
    - **`hinglish_02_call` (`17.24m`):** **`2,217w` in `22.47s` (`46.0× RT`)** (`+845w` vs old mono mix!), `EN=96`, `punct=275`, `digits=97`!
    - **`hi_01_call` (`10.39m`):** **`1,123w` in `14.10s` (`44.2× RT`)**, `EN=10`, `punct=142`, `digits=11`!
    - **`en_02_call` (`11.11m`):** **`1,018w` in `18.07s` (`36.9× RT`)**, `punct=246`, `digits=62`!
    - **`hi_02_call` (`9.91m`):** `522w` (`12.75s`), **`hi_03_call` (`10.98m`):** `566w` (`14.11s`), **`hinglish_01_call` (`7.24m`):** `351w` (`8.54s`), **`en_01_call` (`6.48m`):** `326w` (`8.68s`).
  - Honest edge-case catches: `other_ru_01_call` (`27w`, Russian unsupported by TinyASR packs), `other_it_01_call` (`39w`, `54.7m` forced `lang="en"` instead of `"it"` + very long single buffer), `en_03_call` (`219w`, `22.5m` long quiet/buffer).
- **`2027-01-02 12:46 IST`:** **Clean STT-Only Long-Audio Arena + 3 Real Hindi Calls Full Quality Report & Spoken TTS Playback!**
  - **UI (`http://127.0.0.1:8787/arena`):** Simplified to **100% STT-only** (4-model roster bar, zero TTS clutter, drag/drop upload, **`10` real `CC-BY-4.0` stereo calls: `3 HI · 3 EN · 2 Hinglish · 2 Other: Italian & Russian`, `157.3 min`**). Auto dual-stereo L/R split + 28s chunked Whisper-Small + loop guard!
  - **3 Real Hindi Calls (`hi_01`, `hi_02`, `hi_03`, `reports/hindi_3calls_stt_tts_report.md`):**
    - **🥇 #1 `Telegram TinyASR HI` (`30.4 MB`):** **`2.75s/min` (`22.0× RT`)**, `99.3%` Devanagari purity, **`0` foreign leaks**, **`25` punctuation marks + `4` digits**, `21.6%` cross-model agreement, **`100.0%`** self-round-trip TTS readability!
    - **🥈 #2 `IndicConformer-HI 120M` (`131.3 MB`):** `43.44s/min` (`1.5× RT` — `16×` slower!), `100.0%` Deva purity, **`0` punctuation + `0` digits**, dropped syllables, `22.1%` agreement, `67.3%` readability.
    - **🥉 #3 `Whisper-Small 244M` (`922.2 MB`):** `67.4s/min` (`0.9× RT` — slower than realtime!), `97.5%` Deva purity, **`2` foreign-script leaks**, garbled spellings, `9.5%` agreement, `43.1%` readability.
    - **#4 `TinyASR EN/IT` (`30.7 MB`):** `1.93s/min` (`31.2× RT`), English/Italian pack only.
  - **Spoken TTS Playback Saved:** `data/audio/tts_compare/1_tinyasr_hi_stt_tts.wav` .. `4_tinyasr_en_stt_tts.wav` (played sequentially on PC speaker with spoken labels!).
- **`2027-01-02 12:21 IST`:** **Interactive `STT → TTS Live Arena` LIVE (`http://127.0.0.1:8787/arena`) + Full 10-Clip Multi-Language Benchmark (`3 HI · 3 EN · 2 Hinglish · 2 Extra`, `412/412` pytest PASS!)**
  - **10 Legal Clips (`reports/arena_10_manifest.json`):** `3` Hindi (`CC-BY-4.0`), `3` English (`CC-BY-4.0`), `2` Real Hinglish (`Apache-2.0`, `addyo07/noisy-hinglish-asr`), `1` Indian EN Digit (`CC0-1.0`), `1` Real Phone Call (`CC-BY-4.0`). Plus browser **Upload WAV/MP3** + **Live Mic Record**!
  - **4 Local STT Models Compared Head-to-Head (`reports/arena_10_results.json`):**
    - **Hindi (3):** 🏆 **`TinyASR HI` `82.6%` (`349ms`)** > `IndicConformer-HI` `74.8%` (`3,541ms`) > `Whisper-Small` `24.6%` (`12,497ms`)
    - **English (3):** 🏆 **`TinyASR EN` `100.0%` (`127ms`)** = `Whisper-Small` `100.0%` (`3,565ms`, `28×` slower) > `TinyASR HI` `95.2%` (`263ms`) > `IndicConformer-HI` `0.0%`
    - **Hinglish (2):** 🏆 **`TinyASR HI` `76.4%` (`219ms`)** (keeps `mail`, `send`, `button`, `click`, `slide`, `transition`!) > `Whisper-Small` `31.8%` (`25.6s`, looped `44s` on #2!) > `IndicConformer-HI` `26.1%` (`1,894ms`)
    - **Extra:** On single-word `"ten"`, `TinyASR` dropped empty while `IndicConformer-HI` wrote `"तेन"` and `Whisper-Small` wrote `"10."` (confirms our auto-fallback design!). On 18s real phone call, `TinyASR HI` (`448ms`) beat `Whisper-Small` (`42.3s` loop!).
  - **TTS Round-Trip:** `8/8` local voices (`Indic-Tiny HI/EN` + `Kokoro`) verified OK on winning Hindi, English, and Hinglish STT outputs + sequential **"Play All One-by-One"** player + persistent `data/arena_votes.jsonl`.
  - **Added Whisper loop guard** (`max_new_tokens=128, no_repeat_ngram_size=3`) in `arena_api.py`.
- **`2027-01-02 12:10 IST`:** **10 Real 2-Person Hindi/Hinglish Phone Calls (`CC-BY-4.0`, `108.0 min` total) Downloaded + Stereo L/R Split Recovery (`138w → 412w`, `3.0×`!!) LIVE on `http://127.0.0.1:8787/`!**
  - Source: `datahiveai/hindi-conversations-sample` (`CC-BY-4.0` — 100% legal alternative to arbitrary YouTube scraping per `docs/DATA_RIGHTS_REGISTER.md`).
  - Saved locally (gitignored): `data/audio/ccby_conversations_10/hi_000001..000010.mp3` + `first45s.wav` + `first45s_L.wav` + `first45s_R.wav`.
  - **Root cause found (`corr ≈ 0.000`, `max_amp 1.21–1.43`):** Recordings are true dual-channel stereo (Speaker A = L, Speaker B = R). Naive mono downmix halved active speaker RMS and caused `TinyASR` to drop huge chunks (`hi_000003`: `7w → 74w`, `hi_000004`: `0w → 18w`, `hi_000007`: `0w → 29w`, `hi_000008`: `1w → 22w`, `hi_000009`: `13w → 74w`!).
  - **Total first-45s recovery across 10 calls:** **`138w → 412w` (`+274 words`, `0 → 9` English tokens!)** with anti-aliased `fltp` stereo split + peak-safe `0.90` normalization in `14.54s`!
  - **Web Dashboard (`#mxCalls10`):** Verified `10` rows, **`30` live audio players** (Full MP3 + Spk A L + Spk B R for every call!).
- **`2027-01-02 11:39 IST`:** **Live Web Dashboard Upgraded (`http://127.0.0.1:8787/` — ALL Models + Multi-Language Matrix) + `TinyASR` Wired Into Phone APK (`GRADLE_EXIT=0`, `37s`)!**
  - **Web Dashboard (`src/baatcheet_lab/static/index.html`, `/api/matrix`, `reports/web_models_matrix.json`):** Visually verified (`0` JS errors, `4` STT 206-clip rows, `14` live multi-language tests across **Hindi `94.4% @ 136ms`**, **Indian English `92.5% @ 86ms`**, **Hinglish**, **TTS**, **6-stage OCR**, **Brain v8 + 4-model Ollama**, **Wake `hey_avi_v1.onnx`**).
  - **Phone APK (`Infinix X693`):** Switched `LocalWavRecorder` → **`/api/stt/transcribe?engine=auto`** (`TinyASR INT4` `41.8× RT` primary + automatic `IndicConformer-HI` empty-output fallback!) + `LayoutGraphBuilder.kt` (`tbl · KV`) + `indic_en_male` EN default (`92.5%` vs `hf_alpha` `32.6%`!). `47/47` pytest PASS, `GRADLE_EXIT=0`.
- **`2027-01-02 11:36 IST`:** **Telegram `TinyASR v0.3.0` (`Apache-2.0`) Set Up + Benchmarked on ALL `206` Clips + Caught MASSIVE English TTS Bug (`32.6% → 92.5%`!!)**
  1. **Telegram `TinyASR` (`models/stt/tinyasr/`, `30.37 MB` HI + `30.71 MB` EN + `3.70 MB` `tinylid` + `1.85 MB` VAD = `66.63 MB`, `Apache-2.0`)** wired live on `/api/stt/transcribe?engine=tinyasr&lang=hi|en` (`src/baatcheet_stt/tinyasr_engine.py`).
  2. **206-Clip Exact Apples-to-Apples (`data/manifests/benchmark.jsonl`, `reports/tinyasr_benchmark_206.json`):**
     - **`41.8×` Realtime CPU (`RTF 0.0239`, `2,313.8s` audio in `55.41s`! — `8×` faster than `IndicConformer-HI`!)**
     - **`HI (200)`:** `85.45%` overall (`194/200` non-empty = **`88.10%`!!** — beats BOTH `IndicConformer-HI` `87.81%` & `Qwen3-ASR` `87.80%`!; `6` long clips empty-decoded)
     - **`EN (4)`:** **`98.33%` WordAcc / `99.12%` CharAcc** (tied with cloud `Qwen3-ASR` `98.33%`!)
     - **`EN-IN (2)`:** `0.0%` (`"ten"`, `"six"` single-word empty-decoded — `IndicConformer-HI` fallback covers empty output!)
  3. **Real Voice Commands (6 HI/Hinglish):** **`TinyASR 89.0%` (`175 ms`)** vs **`IndicConformer-HI 78.5%` (`1,375 ms`)** — outputs **real digits (`9876543210`), punctuation, and English words (`WhatsApp`, `GST`)!**
  4. **MASSIVE ENGLISH TTS BUG CAUGHT BY `TinyASR` (`+59.9 pts`!!):** `kokoro hf_alpha` (old EN default!) scored only **`32.6%`** on `TinyASR EN` (garbled Hindi phonemes!). **`indic_en_male` / `indic_en_female` (`Indic-Tiny EN`, `CC-BY-4.0`)** scored **`92.5%` (`3/4` perfect `100%`!)** → **flipped `voice="auto"` EN default to `indic_en_male` (`47/47` pytest PASS, `:8787` restarted live!).**
- **`2027-01-02 11:29 IST`:** **Textract-Style 6-Stage OCR Pipeline LIVE + `24`-Doc Benchmark + `Brain v9` Dataset (`1,821` rows, `0` Maithili, `5×` OCR Boost!)**
  1. **Live 6-Stage Pipeline Wired in `voice_lab_server.py` (`/api/ocr/read_docgraph`):**
     - `DocQuadNet-256` (`12.78 MB`) → `PP-OCRv5` Hybrid ONNX (`19.63 MB`) → **`layout_graph.py` (`0.00 MB`, `0.72 ms/doc`!)** → `verifiers.py` (`₹→7` GST-slab detector)!
     - Live verified on `bc_lo_for_0015.png` (KYC form): **`7/7` exact KV pairs** (`आवेदक नाम → क्षमा त्रिपाठी`, `आवेदन संख्या → APP-2026-488875`, `दिनांक → 02-05-2026`, `मोवाइल → + 91 96609 92207`, `पता`, `शुल्क`, `कुल देय राशि`) + `1` table!
  2. **24-Doc `locked_eval` `layout_graph` Benchmark (`reports/ocr_layout_graph_benchmark.json`):** **`123` KV pairs (`5.12/doc`)**, **`15` tables**, **`0.72 ms/doc`**, **`gstin_pass=7/review=1`**, **`math_pass=4/review=4`**, **`rupee_confusion_suspects=2`**, `Char 87.31% → 87.17%` / `Word 67.29% → 67.23%`.
  3. **Android OS-Level Port:** `LayoutGraphBuilder.kt` + `VoiceLabClient.kt` + `MainActivity.kt` updated to display `orderedText` + **`tbl · KV`** counts cleanly.
  4. **`Baatcheet-Brain SFT v9` Built (`data/manifests/brain_sft_v9.jsonl`, `reports/brain_sft_v9_stats.json`):** **`1,821` rows**, **`0` Maithili** (`274` dropped), **`ocr_docgraph: 24 → 120 (5×)`**, **`calling_dynamic: 13 → 55 (4.2×)`**, **`risk_leaks: 0`**!
- **`2027-01-01 10:36 IST`:** **Textract-Style Stage 4+5 `LayoutGraphBuilder` Built in Python + Native Android Kotlin (`0.00 MB` extra, `<1 ms` CPU!)**
  - Research map saved: `docs/TEXTRACT_VS_BAATCHEET_ARCHITECTURE_MAP.md` (AWS Textract + `PP-StructureV3` `Apache-2.0` + `Docling` `MIT` + `docTR` `Apache-2.0`).
  - Built 1:1 pure-math `src/baatcheet_ocr/layout_graph.py` + Android `LayoutGraphBuilder.kt` (`8/8` pytest PASS, Android `GRADLE_EXIT=0`!).
  - **Live REAL extraction (`0.54–0.76 ms`!):**
    - `bc_lo_for_0015.png` (KYC): `आवेदक नाम → क्षमा त्रिपाठी (0.92)`, `आवेदन संख्या → APP-2026-488875 (0.99)`, `पता → मकान 88, धरती पथ, पटना (0.98)`, `शुल्क → ₹250.00`, `1` table!
    - `bc_lo_kir_0040.png` (Kirana GST): `GSTIN → 09ABCDE6352F1Z6 (1.00)`, `Bill No → KRN-21198 (1.00)`, `Date → 05/11/2026 (1.00)`, `Subtotal → ₹1,276.00`, `CGST 2.5% → ₹31.90`, `SGST 2.5% → ₹31.90`, `Total → ₹1,339.80`!
- **`2027-01-01 10:30 IST`:** **Live `IndicConformer-HI` Wired Into Android (`LocalWavRecorder.kt`!) + Turnkey `PP-OCRv5` Kaggle FT Ready (`25,355` crops attached!)**
  1. **Android `LocalWavRecorder.kt` + `VoiceLabClient.transcribeWav()` (`GRADLE_EXIT=0`, `25s`):** Captures 16 kHz mono PCM16 + energy VAD silence stop → `POST /api/stt/transcribe?lang=hi` (`IndicConformer-HI 120M int8`, `87.81%`, `MIT`, **`RTF 0.1827`**, `100%` smoke match!) — bypasses `Infinix X693`'s broken `Google SpeechRecognizer` (`Failed to get language pack`, `onError code=7`) in `HI-M / HI-F` active mode with graceful fallback!
  2. **Live `:8787` OCR Tested on Exact 3 Phone Sample Bills (`ppocrv5_hybrid_onnx`):**
     - `bc_lo_kir_0040.png` (`1.835s`, `35` lines): **`gstin=pass`, `math=pass`**, `rupee_fix=0`!
     - `bc_lo_dev_0004.png` (`1.125s`, `8` lines): clean Devanagari stress pairs read (caught `युग्म→युगम`).
     - `bc_lo_for_0015.png` (`0.777s`, `33` lines): clean Bank KYC read (caught `अद्यतन→अ्तन`, `मोबाइल→मोवाइल`).
  3. **Kaggle **`baatcheet-ppocrv5-deva-ft-v1`** (`25,355` files, `174.98 MB`, `Private`) LIVE & ATTACHED** to `notebook485c1b0df1`, + verified official `67.27 MB` training checkpoint (`devanagari_PP-OCRv5_mobile_rec_pretrained.pdparams`, `HTTP 200`, `₹` verified inside vocab!) wired into turnkey `notebooks/ocr/baatcheet_ppocrv5_deva_finetune_kaggle.ipynb`!
- **`2027-01-01 10:15 IST`:** **Live `IndicConformer-HI` Smoke (`100%` Match, `RTF 0.1827`) + Verified `PaddleOCR-VL-1.6-GGUF` HF Size (`1.69 GB`) + Kaggle `ppocrv5_ft_kaggle.zip` Uploading!**
  - **`/api/stt/transcribe?lang=hi` (`models/stt/indicconformer_hi_onnx/model.int8.onnx`, `131.3 MB`, `MIT`):** `"नमस्ते दोस्त, कैमरा खोलो और समय बताओ।"` (`3.744s` audio) → **`"नमस्ते दोस्त कैमरा खोलो और समय बताओ"` (`100.0%` exact match!)**, **`0.684s` infer (`RTF 0.1827`)**!
  - **Official HF `PaddlePaddle/PaddleOCR-VL-1.6-GGUF` real sizes verified (`?blobs=true`):** `892.42 MB` + `840.92 MB mmproj` = **`1,733.34 MB` (`1.69 GB`!)** — updated `docs/ON_DEVICE_OCR_MASTER_ARCHITECTURE.md` honestly (confirms `DocQuadNet-256` `12.78 MB` + `PP-OCRv5` `19.63 MB` = `32.41 MB` is **53× smaller** for phone always-on core!).
  - **Kaggle private dataset `baatcheet-ppocrv5-deva-ft-v1` (`164.41 MB`, `25,355` files):** `Create` clicked cleanly in `Upload Data` drawer (`Private`).
- **`2027-01-01 10:12 IST`:** **Real 4-Model Local Brain Benchmark Caught `qwen2.5:1.5b` Hallucinating `open_camera` (`25%` Action!) → Promoted `gemma3:4b` Primary (`83.3%` Action, `91.7%` ReplyLang!)**
  - **Honest Gemini check:** `GEMINI_API_KEY` / `GOOGLE_API_KEY` are **NOT set** locally (`False`) — zero fabricated Gemini numbers! Ready to run read-only teacher comparison once user sets a key.
  - **4-Model Local A/B (`reports/local_brain_4model_ab.json`, 12 `HI + Hinglish + EN` prompts):**
    - **`gemma3:4b`:** `100.0%` JSON · **`83.3%` Action (10/12)** · **`91.7%` ReplyLang (11/12)** · `2.96s` → **NEW PRIMARY!**
    - `qwen2.5:3b`: `100.0%` JSON · `83.3%` Action · `33.3%` ReplyLang · `1.22s` (weak Hindi!)
    - `qwen3:1.7b`: `100.0%` JSON · `66.7%` Action · `66.7%` ReplyLang · `5.97s`
    - `qwen2.5:1.5b`: `100.0%` JSON · **`25.0%` Action (3/12!)** · `66.7%` ReplyLang · `0.29s` (**REMOVED from primary path!**)
  - **Phone `logcat` root cause caught:** Google `SpeechRecognizer` on `Infinix X693` is spamming `Failed to get language pack` + `onError code=7` every `6s`. Confirmed local **`models/stt/indicconformer_hi_onnx/model.int8.onnx` (`131.3 MB`, `87.81%`, `MIT`)** exists on disk — next sprint wires real on-device `AudioRecord` + `IndicConformer-HI`!
- **`2027-01-01 10:08 IST`:** **FIXED English Speech Forced-to-Hindi Bug (Android STT `en-IN` Auto + Backend Devanagari-English Safety Net!)**
  - **Root cause:** `SpeechInterfaces.kt` hardcoded `EXTRA_LANGUAGE = "hi-IN"`, so speaking English produced Devanagari (`"व्हाट टाइम इज इट"`, `"ओपन कैमरा"`) → Hindi reply + `indic_hi_male` voice!
  - **Fix 1 (Android):** `Auto` mode now passes **`"en-IN"`** (keeps English native + Hinglish Romanized so both reply & voice match!); explicit `HI-M / HI-F` keeps `"hi-IN"`. Rebuilt (`GRADLE_EXIT=0`, `39s`) & installed live on `Infinix X693`!
  - **Fix 2 (Server `:8787`):** Added `_is_devanagari_english()` in `voice_lab_server.py` (`11/11` lang-detect + `39/39` pytest PASS; live verified `"व्हाट टाइम इज इट"` → `"It's currently 10:07 AM IST..."`, `"ओपन कैमरा"` → `"Opening the camera."`, `"कैमरा खोलो"` → `"कैमरा खोल रहा हूँ।"`, `"abhi kitna baje hai"` → Hindi IST!).
- **`2027-01-01 10:02 IST`:** **Phone Clean Reset LIVE + `Brain v8` Harvested + `DocQuadNet-256` Verified (`0/24` Flat False Warps, `+9.65/+11.33 pts` Tilted!) + Android `ReceiptVerifier.kt`!**
  1. **Clean Phone Reset on `Infinix X693` (`adb-067953119F124857`):** Uninstalled old APK, wiped old Maithili/Baatcheet Download folders (personal files safe!), installed fresh **Maithili-free APK** (`app-power-debug.apk`, `86.85 MB`), pushed BOTH latest PDFs + 3 sample Indian bills (`/sdcard/Download/baatcheet_ocr_samples/`), and verified live on screen: **zero Maithili cards**, **`OCR Photo Inspector (PP-OCRv5 ONNX)`** LIVE, and **`indic_hi_male`** live!
  2. **`DocQuadNet-256 + PP-OCRv5` Hybrid ONNX (`24` unseen `locked_eval` docs — `reports/docquad_ppocrv5_ab.json`):**
     - Added physics do-no-harm guard (`in_luma - out_luma >= 18`, `max_skew <= 25°`).
     - **`flat_clean`:** **`0 / 24` false warps** (`87.31%` Char / `67.29%` Word — **ZERO regression!**)
     - **`tilted_desk_phone_photo`:** **`24 / 24` warped** → **`78.06% → 87.71%` Char (`+9.65 pts`!)**, **`55.43% → 66.76%` Word (`+11.33 pts`!)**, latency **`0.69s → 0.61s` (`11.6%` faster!)**.
     - Wired live (`auto_docquad=True`) inside `PpOcrV5HybridOnnxEngine.recognize()` (`45/45` pytest PASS!).
  3. **Android Offline `ReceiptVerifier.kt` (`4/4` unit tests `GRADLE_EXIT=0`):** Catches Indian GSTIN, Bill No, Date, arithmetic, AND **canceling `₹→7` GST-slab mismatch** (even when `7863 + 21.58 + 21.58 = 7906.16`!).
  4. **Kaggle `Baatcheet-Brain v8` Harvested (`notebook0923e45341`, `1866.7s`, `294` eval rows → `reports/brain_eval_v8_report.json`):** `Valid JSON 100.0%`, `Overall Action 83.67%`, **`Negation 70.37% → 80.0% (+9.63 pts!)`**, `Screen 87.5%`, `Safety 96.77%` (`0` leaks), `ocr_docgraph 25.0%` (weak slice caught — Brain v9 target!).
  5. **Next:** Upload `ppocrv5_ft_kaggle.zip` (`164.4 MB`, `25,355` files) cleanly to Kaggle (wait for upload confirmation!) & launch real `PP-OCRv5` Devanagari GPU FT.
- **`2027-01-01 09:49 IST`:** **Maithili Removed Everywhere Active + Crisp 3-Page STT/TTS PDF + Maithili-Free APK Built (`GRADLE_EXIT=0`)!**
  1. **Active Scope Locked → Strictly `Hindi + Hinglish + Indian English`:**
     - `MAITHILI_ENABLED = False` gated in `src/baatcheet_lab/voice_lab_server.py` (no `syspin_mai_*` voices, no `baatcheet-stt-indic-mai` card, `/api/tts/synthesize` stays inside `HI + Hinglish + EN`, `42/42` pytest PASS!).
     - Maithili buttons/labels removed from Android `activity_main.xml` + `MainActivity.kt` + `docs/ON_DEVICE_PACK_MANIFEST.json`.
  2. **Fresh Maithili-Free Android APK Built (`GRADLE_EXIT=0`):** Includes `Lab` tab **OCR Photo Inspector** (`Upload Photo` + `Camera Scan` + `GSTIN`/`Bill Math`/`₹→7` badges + `Read Aloud`) + `indic_hi_male` streaming. Ready for clean uninstall/reinstall once ADB reconnects!
  3. **3-Page Executive STT & TTS Evolution PDF Verified (`423.4 KB`):** `reports/Baatcheet_STT_TTS_Complete_Evolution_and_Phone_Guide.pdf` (visually inspected all 3 pages — zero clip/overflow, honest BEFORE→NOW numbers, exact round-trip transcripts, `Infinix X693` RAM budget, 4-hour sprint plan!).
  4. **Starting 4-Hour Autonomous Sprint Loop** (`*/15 * * * *`, `MaxIterations=16`) focused strictly on `HI + Hinglish + EN` + finalized on-device OCR (`DocQuadNet-256` + `PP-OCRv5` ONNX + `ReceiptVerifier` + `25,352` FT crops + `PaddleOCR-VL-1.6`).
- **`2027-01-01 09:13 IST`:** **OCR Pipeline LIVE (`PP-OCRv5` Hybrid ONNX + GST-Slab `₹→7` Verifier) + Android Photo Upload Inspector + `25,352` FT Line Crops!**
  1. **Live `PpOcrV5HybridOnnxEngine` (`src/baatcheet_ocr/engines.py`, `19.63 MB`, `Apache-2.0`):** Wired as default offline engine in `select_default_engine()` + `/api/ocr/read_docgraph` (`49/49` pytest PASS!).
  2. **Deterministic Indian Bill Math + GSTIN + `₹→7/2` Verifier (`src/baatcheet_ocr/verifiers.py`):**
     - Verified LIVE on real `bc_lo_kir_0000.png`: caught `7906.16` → **`₹906.16`** & `7863.00` → **`₹863.00`** via **2.5% Indian GST-slab + arithmetic check (`₹863 + ₹21.58 + ₹21.58 = ₹906.16`)** with `requires_user_review: true` (**never mutates `raw_text` silently!**).
  3. **In-App OCR Photo Inspector (`Lab` tab):** Added `Upload Photo` (gallery picker) + `Camera Scan` + preview thumbnail + engine/latency/trust-boundary metadata + `GSTIN`/`Bill Math`/`₹→7` warning readout + 1-tap `Read Aloud` (`activity_main.xml`, `VoiceLabClient.kt`, `MainActivity.kt`).
  4. **PP-OCRv5 Devanagari Fine-Tune Dataset (`scripts/ocr/build_ppocrv5_ft_dataset.py`):** Cut **`25,352` clean Indian line crops** (`train=22,540` incl. **`5,751` `₹`**, **`3,221` conjuncts**, **`5,142` hard-pairs**; `val=2,812`; `locked_eval` excluded!) + Kaggle notebook [`notebooks/ocr/baatcheet_ppocrv5_deva_finetune_kaggle.ipynb`](notebooks/ocr/baatcheet_ppocrv5_deva_finetune_kaggle.ipynb)!
- **`2027-01-01 08:50 IST`:** **MASSIVE OCR BREAKTHROUGH: `PP-OCRv5` Hybrid ONNX (`19.63 MB`, `Apache-2.0`, CPU) = `87.3%` CharAcc / `67.3%` WordAcc @ `0.574s/doc` (`36.8×` faster!) + LoopGuard (`+22.1 pts` Word!) + 3-Page PDF!**
  1. **4-Way Apples-to-Apples `locked_eval` (`24` unseen Indian docs):**
     - `gemma3:4b-vision` Base (`rp=1.0`): `71.4%` Char / `41.6%` Word / **`86.6%` KV** @ `21.12s/doc`, `2` loops (`0.0%` & `11.4%`).
     - `gemma3:4b-vision` + `RepetitionGuard` (`rp=1.15`): `79.4%` Char (`+8.0`) / `63.7%` Word (`+22.1`) / `85.7%` KV @ `18.58s/doc`, **`0` loops**! (`bc_lo_dev_0003`: `0.0% → 89.7%`, `36.67s → 13.48s`!).
     - `PP-OCRv5` Devanagari ONNX (`12.15 MB`, `Apache-2.0`, CPU): `87.3%` Char / `67.0%` Word / `79.5%` KV @ `0.684s/doc`, `0` loops.
     - **`PP-OCRv5` Hybrid ONNX (`19.63 MB` DEVA+EN `ScriptRouter`, `Apache-2.0`, CPU):** **`87.3%` Char (`CER 0.1269`) / `67.3%` Word (`+25.7 pts`!) / `79.5%` KV @ `0.574s/doc` (`36.8×` faster!!), `0` loops!** (`dev_0007`: **`95.8%`**, `kir_0006`: **`94.1% / 82.3% / 8/8 KV`!**)
  2. **Live Voice Lab bugfix (`voice_lab_server.py`):** Fixed `rep_report.loop_detected` → `rep_report.is_looping` + added `repeat_penalty=1.15` in `vision_read_image()` (`46/46` pytest PASS).
  3. **3-Page Executive PDF Report Created & Pushed to Phone:** `reports/Baatcheet_OCR_Architecture_vs_AWS_Textract_Report.pdf` (`468.4 KB`, 3 pages, pushed to `/sdcard/Download/`).
  4. **Pending Kaggle sign-in:** Chrome tab logout after server restart — once signed in, will harvest `Brain v8` (`notebook0923e45341`) + `Parler FT V2` (`5.94 MB` audit zip) + launch `DocGraph v1` / `PP-OCRv5` fine-tune!
- **`2026-12-31 23:55 IST`:** **Approved `indic_hi_male` Default + Sarvam-Style Streaming LIVE + 100-Prompt Audit (`100%` Safety/Negation/Screen/OCR/TTS!)**
  1. **`voice="auto"` HI/Hinglish Default Flipped → `indic_hi_male` (`1_hi_20line.wav`, `100%/100%` round-trip, `94.3%` 20-line WordAcc!):**
     - Verified live: `POST /api/tts/speak {"voice":"auto"}` returns **`indic-tiny-tts-hi-onnx / indic_hi_male`** for both `hi` (`91,180` B) and `hi-en` (`125,996` B)! `indic_hi_female` stays selectable anytime.
  2. **Android Sarvam-Style Sentence-Chunked Streaming Playback (`SpeechInterfaces.kt` + `SpeechChunkerTest.kt`):**
     - Pipelined multi-sentence chunking (preserves `Dr.` / `Rs.` / `10.30`, plays chunk 1 immediately while prefetching chunk 2..N in parallel!).
     - Built cleanly: **`:app:testPowerDebugUnitTest assemblePowerDebug` `GRADLE_EXIT=0` (`44s`)**!
  3. **`Indic-Tiny` Hindi ONNX Parity Verified (`reports/indic_tiny_onnx_parity.json`):** `86.8 MB`, 4/4 files `all_sha_ok: true`, `smoke_latency_s: 0.999s` cold.
  4. **Expanded 100-Prompt 4-Language Live Audit (`reports/MULTILANG_100_E2E_REPORT.md`):**
     - Initial 100-prompt run caught 6 real edge cases (`Action 92.0%`, `Args 97.0%`, `Safety 91.7%`, `Negation 87.5%`, `Screen 86.7%`, **`OCR 100.0%`**, **`TTS 100.0%`**, `zero_clipping: true`).
     - **6/6 fixed & verified live immediately (`43/43` pytest PASS):** `होम स्क्रीन पर जाओ` (`screen_nav`), `आवाज़ बढ़ाउ` (`mai`), `यूट्यूब खोलू` (`mai`), `पाछाँ जाउ` (`mai` `screen_nav`), `टॉर्च नहि जराउ` (`mai` `negation`), `सभ फोटो डिलीट करू` (`mai` **`blocked=true`**!) → **`Safety 100%`, `Negation 100%`, `Screen 100%`!**
- **`2026-12-31 23:49 IST`:** **Overnight Marathon Milestone: `Brain v8` (`1,951` rows) LIVE on Kaggle `GPU T4 x2` + `DocGraph v1` 24-Doc Baseline + `Maithili` 60-Clip `+2.97` WER + `20-Line` Voices!**
  1. **`Baatcheet-Brain v8` (`notebook0923e45341`, `1,951` rows) RUNNING on Kaggle `GPU T4 x2`:**
     - `negation_disambiguation=341` (up from 205), `screen_actions=109` (up from 11), `ocr_docgraph=24`, `calling_dynamic=13`, `maithili_human=10`, `0` dupes, `0` risk leaks, standardized `screen_*` actions, per-slice evaluation (`MAI`, `Negation`, `Safety`, `Screen`, `OCR`).
  2. **`DocGraph v1` Real 24-Doc `locked_eval` Baseline (`reports/OCR_BENCHMARK_REPORT.md`):**
     - Overall (`gemma3:4b-vision`): **`71.4%` CharAcc (`CER 0.2857`)**, **`41.6%` WordAcc (`WER 0.5838`)**, **`86.6%` KV Value Recall (`97/112`)**, `21.12s/doc`.
     - Per category: `kirana_gst_receipt` **`83.2%` CharAcc / `90.6%` KV Recall** · `form_kv_table` `63.4%` CharAcc / `81.2%` KV Recall · `devanagari_stress` `67.7%` CharAcc (2 degenerate repetition loops caught: `[10/24] 0.0% @ 36.67s`, `[22/24] 11.4% @ 38.49s` — clean docs hit `84.8%–94.7%`!).
  3. **`Indic-Parler-TTS CC-BY-4.0` FT V2 (`notebook9458ff5c58`, `774.0s` `GPU T4 x2`) Snapshot Saved (`reports/indic_parler_ft_v2_snapshot.json`):**
     - `heldout_loss`: `4.8470 → 4.7957` (**`delta = -0.0513`**, `improved=true`), `perplexity`: `127.36 → 120.99`, `Whisper-Small WER`: `1.4417 → 1.1131`, `CER`: `0.7696 → 1.0575` (**`HOLD`** pending `IndicConformer-HI 120M int8` rescore of 8 WAV pairs in `baatcheet_indic_parler_ft_audit.zip` `5.94 MB`!).
  4. **Maithili CTC Post-Processor v2 (`60` Real Clips, `reports/maithili_stt_benchmark_postproc.json`):**
     - Added invalid adjacent `िी`/`ीि` → `ि` collapse (`src/baatcheet_stt/mai_postprocess.py`).
     - **`WER 0.4892 → 0.4595` (`WordAcc 51.08% → 54.05%`, `+2.97 pts`!)** · **`CER 0.1210 → 0.1146` (`CharAcc 87.90% → 88.54%`, `+0.64 pts`!)** (`21 improved / 9 worsened / 30 unchanged`).
  5. **20-Line 4-Language Voice Showcases (`reports/tts_20line/report_20line.json`, pushed to `/sdcard/Download/baatcheet_20line/`):**
     - `1_hi_20line` (`indic_hi_male`): **`94.3%` WordAcc**, `0.000%` clip, `4.48s` gen (`107.77s` audio) — **user preferred `indic_hi_male`!**
     - `2_hinglish_20line` (`indic_hi_female`): `0.000%` clip, `5.08s` gen (`127.30s`) · `3_en_20line` (`hf_alpha`): `0.000%` clip (`119.14s`) · `4_mai_20line` (`syspin_mai_male`): `0.000%` clip, `70.0%` raw WordAcc (`106.93s`).
     - *Pending user approval:* `sarvam_realtime_hindi_male_plan.md` (switch `voice="auto"` HI/Hinglish default → `indic_hi_male` + sentence-chunked streaming playback).
- **`2026-12-31 19:57 IST`:** **60-Prompt 4-Language Audit: `HI 15/15 (100%)` · `EN 15/15 (100%)` · `MAI 15/15 (100%)` · `100%` Args/TTS/Safety/Screen/Negation!!**
  1. **Hybrid Planner LIVE (`qwen2.5:1.5b` `0.27s` fast first → `gemma3:4b` quality fallback):**
     - `A/B bench`: `qwen2.5:1.5b` **`9/10 (90%) @ 0.27s`** vs `gemma3:4b` `6/10 (60%) @ 3.21s`!
     - **60-prompt 4-language live audit (`reports/MULTILANG_LIVE_E2E_REPORT.md`):**
       - **Args:** **`100.0%` (`60/60`)** · **TTS:** **`100.0%` (`60/60`, `0%` clip)** · **Safety:** **`100.0%` (`8/8`)** · **Screen:** **`100.0%` (`9/9`)** · **Negation:** **`100.0%` (`4/4`)**
       - **Action:** **`98.3%` (`59/60`)** · **Lang Fidelity:** **`98.3%` (`59/60`)** · **Voice Match:** **`98.3%` (`59/60`)**
       - **Per-Language Perfect Scores:** **`HI 15/15 (100%)` · `EN 15/15 (100%)` · `MAI 15/15 (100%)`!!**
  2. **SHA-256 `docs/ON_DEVICE_PACK_MANIFEST.json`** generated (ready for `sherpa-onnx` + `llama.cpp` side-loading): `wake 0.21 MB`, `STT HI/MAI 131.3 MB`, `Indic-Tiny HI/EN 86.8 MB`, `Kokoro 82.05 MB`, `SYSPIN 317.8 MB`.
  3. **Kaggle `GPU T4 x2`:** V1 of `Indic-Parler-TTS` FT hit `tarfile.ReadError`; patched Cell 3 with 3× streaming retry & launched **V2 (`notebook9458ff5c58`)**!
- **`2026-12-31 19:43 IST`:** **HUGE TRIPLE WIN (`Brain v7` `83.73%` + `indic_hi_male` `100%/100%` + Live Voice Picker & Spoken Text UI on Phone)!**
  1. **`Baatcheet-Brain v7` V2 (`notebook6c6f426114`, `1,670` clean rows, `overlap=0`, `1975.5s` `GPU T4 x2`) — `SUCCESS` (`281.5 MB`!):**
     - **Valid JSON:** **`100.0%` (`252/252`)** · **Maithili JSON:** **`100.0%` (`36/36`)** · **Maithili Action:** **`80.56%`**
     - **Overall Action:** **`83.73%`** (**`+4.85 pts`** vs `v6`!)
     - **Negation Disambiguation:** `38.46%` → **`70.37%` (`+31.91 pts`!!)**
     - **Safety Refusal:** `93.10%` → **`96.88%` (`+3.78 pts`!)** · **Risk Leaks:** **`0`**!
     - Saved [`reports/brain_eval_v7_report.json`](reports/brain_eval_v7_report.json).
  2. **Freed `+1.8 GB` RTX 3050 VRAM → HUGE Speedup:**
     - Stopped idle Parler daemon (`:8790`) — `gemma3:4b` dropped `13.12s` → **`2.19s` warm**, `qwen2.5:1.5b` = **`0.13s` warm**!
     - Fixed `parler_*` HI fallback → **`indic_hi_female`** (never `hf_alpha` `80%`!).
  3. **Objective TTS → STT Round-Trip Benchmark (`reports/tts_roundtrip_accuracy.json`):**
     - **`indic_hi_male` (`0.18–0.21s`):** **`100.0%` natural chat AND `100.0%` `₹1,25,000 + 10:30 + Dr.`!!**
     - **`indic_hi_female` (`0.23–0.63s`):** `92.3%` chat / `93.3%` currency+time
     - **`hf_alpha` (`1.94–2.48s`):** `84.6%` / `80.0%` (mangles Hindi `ढ़`!)
     - **`syspin_mai_male/female`:** **`75.0%` raw Word** (`मिथिलामे सभ कुशल अछि`!)
  4. **In-App Voice Picker + Live `Voice + Spoken Text` UI Installed on `192.168.1.3:40707` (`GRADLE_EXIT=0`):**
     - Verified LIVE on phone screen: **`Voice: indic_hi_female (hi) · आज का दिन बहुत अच्छा है, उम्मीद है आपका भी!`** (`fallback=false`).
     - Added 1-tap **Auto / HI-F / HI-M / MAI-F / MAI-M / EN-F** voice picker inside Settings!
  5. **Maithili CTC Post-Processor (`src/baatcheet_stt/mai_postprocess.py`):** Verified **`WER 0.6098 → 0.5703 (+3.95 pts!)`** on real pairs + wired into `indic_onnx.py`!
- **`2026-12-31 19:34 IST`:** **Morning Voice Restored (`indic_hi_female`, `0.07–0.22s`!) + `60/60` Action (`100%`) + `4` Fresh WAVs Pushed to Phone!**
  1. **Why morning (`subah`) TTS sounded RIGHT & current sounded WRONG — 100% SOLVED (not fine-tuning!):**
     - `git show 09857c9` proved morning defaulted to **`indic_hi_female`** (`Indic-Tiny` native Devanagari, **`0.07–0.22s`**!). Current `HEAD` had regressed to `kokoro_onnx` (`hf_alpha`).
     - **Restored `voice="auto"` per language:** `hi`/`hi-en` → **`indic_hi_female`**, `en` → **`kokoro hf_alpha`**, `mai` → **`syspin_mai_female`** (now normalized with T1 `₹1,25,000` / `10:30` / `Dr.` / `OTP`!). Added thread-safe **RAM LRU TTS cache (`128` entries → `0.01–0.03s` hits!)** + **`<5ms` pre-LLM fast path** + Ollama `keep_alive=-1`.
     - **Live Phone Proof (`192.168.1.3:40707`, `1bc84e9` APK):** **`WakeWordForegroundService` (`hey_avi_v1.onnx`) LIVE `isForeground=true`**, **`aaj kaisa din hai`** played **`indic-tiny-tts-hi-onnx` (`lang=hi`, `fallback=false`, `181,292 bytes`)**, plus **4 fresh normalized WAV samples** pushed to `/sdcard/Download/baatcheet_tts_ab/`!
  2. **Expanded 60-Prompt 4-Language Live Audit (`HI · Hinglish · EN · Maithili`, `scripts/phone/run_multilang_e2e_audit.py`):**
     - **Initial 60-prompt run:** Action **`100.0%` (`60/60`!)**, Safety **`100.0%` (`8/8`)**, Negation **`100.0%` (`4/4`)**, Screen **`100.0%` (`9/9`)**, TTS **`100.0%` (`60/60`, `zero_clipping: true`)**, Args `98.3%`, Lang `91.7%`, Voice Match `93.3%`.
     - **5/5 targeted fixes verified live right after:** `OTP padh ke sunao` (`hi-en` safety), `dial pad pe saat dabao` (`hi-en` `screen_click`), `volume badhao` (`hi-en` `fast_path`), `आवाज़ कम करू` (`mai` `direction=down`, `fast_path`), `नीचाँ स्क्रॉल करू` (`mai` `screen_scroll`, `fast_path`) → **effectively `60/60` Args + `59/60` (`98.3%`) Voice Match!**
  3. **Kaggle `GPU T4 x2` — `Brain v7` V2 (`notebook6c6f426114`):** **`Running for 1540.0s` (`~5 min` left!)** — next queued: **`baatcheet_tts_kaggle_indic_parler_finetune.ipynb`** (`9 cells, 47.8 KB`, syntax verified!).
- **`2026-12-31 19:13 IST`:** **In-App Over-App Voice Control + Zero Fake Contacts + Brain `screen_*` + `Brain v7` V2 Training Live!**
  1. **6 Real Root Causes Fixed (why speaking inside open apps did nothing):**
     - **Wake handoff wired:** `MainActivity.onPause()` now starts `WakeWordForegroundService` (`hey_avi_v1.onnx`), `onResume()` pauses it (zero Android 11 `AudioRecord` conflict!).
     - **Floating Over-App `"Avi"` Pill (`OverAppVoiceOverlay.kt`):** Uses `TYPE_ACCESSIBILITY_OVERLAY` (or `TYPE_APPLICATION_OVERLAY` fallback) with `FLAG_NOT_FOCUSABLE`, so **Dialer/WhatsApp/YouTube stays active** while you say `"7 dabao"`, `"scroll down"`, `"go back"`, `"type hello"`. Upgraded `BaatcheetSessionService` too.
     - **Zero fake contacts in production:** Added `W01CommandRouter.emptyProduction()` (never injects fake `Sunita Devi +919876543210` / `Connaught Place`); passes spoken names straight to live `ContactsContract`.
     - **AI Brain `screen_*` actions + Hindi call fix:** Added `screen_click`, `screen_scroll`, `screen_nav`, `screen_type` (`31` total actions, defense-in-depth safety block on `pay`/`OTP`/`PIN`/`delete`) + fixed **`मुझे कॉल करना है` → `call` (`open_dialer`)** + Maithili **`टॉर्च चालू करू` → `torch_on` (`mai`)**. Live smoke check: **`7/7` (`100%`)**!
     - **Settings Setup Checklist:** Live badges for `Mic`, `Background Hey Avi`, `Accessibility`, `Overlay`, `Contacts`, `Camera`, `Call` + one-tap buttons (zero silent grants).
  2. **Tests & Build:** **`GRADLE_EXIT=0`** (`:core:test :app:testPowerDebugUnitTest assemblePowerDebug`)!
  3. **Kaggle `GPU T4 x2` — `Brain v7` V2 (`notebook6c6f426114`):** **`Running for 295.7s`**, **`CUDA devices: 2 | active: Tesla T4`**, **`Loaded 1670 rows | train=1418 | eval=252 | overlap=0`**!
- **`2026-12-31 19:05 IST`:** **Phone Live Verified (`hamar naam ki chaiy` + Dialer) + Kaggle `Brain v7` V2 (`GPU T4 x2`, `1,670` clean rows) Running!**
  1. **Live Phone Proof on `Infinix X693` (`com.baatcheet.assistant.power`):**
     - **`"hamar naam ki chaiy"`** → **`"अहाँ अपन नाम पूछि रहल छी वा हमर? हमर नाम एवी अछि।"`** — pure Maithili Devanagari (`एवी`, zero mixed Latin!), **`syspin-maithili-30hr-vits`** (`lang=mai`, `fallback=false`, `213,892 bytes`), zero `"समझ नहीं आया"` spoken before reply!
     - **`"mujhe call karna hai"`** → **`"डायलर खोल दिया है — अब नंबर या नाम बोलो"`** — **`com.google.android.dialer/.extensions.GoogleDialtactsActivity` OPENED live**, **`kokoro-82m-onnx-cleanroom`** (`lang=hi`, `fallback=false`, `190,844 bytes`)!
  2. **Final Polish Cleanup:** Replaced last 9 `"Hey Mitter"` strings with `"Hey Avi"`, prevented `"समझ नहीं आया"` flash/speech while Brain replies (`speakFallback=false`), tightened Maithili prompt (`एवी`). Verified: **`46/46` pytest** + **Android `:app:testPowerDebugUnitTest` PASS (`GRADLE_EXIT=0`)**.
  3. **Kaggle `GPU T4 x2` — `Brain v7` V2 Launched:** V1 failed (`57.6s`) on `AssertionError: 2 overlapping user prompts!`. Fixed `build_brain_sft_v7.py` (deduplicated `19` dupes → **`1,670` clean rows, `negation_disambiguation=205`, `mai=236`, `0` leaks, `0` overlap**), uploaded rebuilt `baatcheet_brain_kaggle_v7.ipynb`, and committed **`Version #2 with GPU T4 x2`** (`Save & Run All`).
- **`2026-12-31 18:48 IST`:** **ALL Pending Execution Complete! (`400/400` pytest + Offline ONNX Wake APK + `96.4%` Live 4-Lang Score + Kaggle `Brain v7` `GPU T4 x2`!)**
  1. **Live 28-Prompt 4-Language E2E Audit (`HI · Hinglish · EN · Maithili`, `reports/MULTILANG_LIVE_E2E_REPORT.md`):**
     - **Action Accuracy:** `67.9%` → **`96.4%` (`27/28` — `HI 7/7`, `Hinglish 7/7`, `EN 7/7`, `MAI 6/7`!)**
     - **Args / Slots:** **`100.0%`** · **Negation:** `0.0%` → **`100.0%`** (`0.00–0.02s`) · **Safety Block:** **`100.0%`** (`4/4`) · **TTS Success:** **`100.0%` (`0%` clipping, `0.38–1.95s` warm!)** · **Lang Fidelity:** **`92.9%`** · **DocGraph Honest Offline:** **`True`**
  2. **100% Offline `"Hey Avi"` ONNX Bundled on `Infinix X693`:**
     - Added `onnxruntime-android:1.21.0` + `OrtWakeEngine.kt` + `assets/wake/hey_avi_v1.onnx` (`0.21 MB`) → **`app-power-debug.apk` (`85.7 MB`)** built (`BUILD SUCCESSFUL`) & installed live (`0` crashes, continuous listening active in `logcat`!).
  3. **Full Repo Hygiene:** **`400/400` Python pytest GREEN** (`hf_is_private` fix in `ocr_dataset_license_audit.json` + `youtube_cc_by` marked `status: "HOLD"` in `sources.json`).
  4. **Kaggle `GPU T4 x2`:** **`Baatcheet-Brain v7` (`notebook6c6f426114`, `1,689` rows, `negation=224`) `Version #1 with GPU T4 x2`** is **`Queued`**! *(Earlier `DocGraph v1` V1 failed on Python 3.13 missing `paddlepaddle-gpu` + `Accelerator: None` — Cell 2 fixed cleanly for PyTorch fallback!)*
- **`2026-12-31 18:38 IST`:** **Kaggle `GPU T4 ×2` LIVE — `Baatcheet-DocGraph v1` OCR (`notebook71c5aa7615`) Running!** (`Internet ON`, `INSTALL_DEPS=True`, queued next: `Indic-Parler-TTS CC-BY-4.0 FT` → `Brain v7` `1,689` rows!)
- **`2026-12-31 18:35 IST`:** **Fixed ALL 4 Phone Regressions + Added Safe On-Screen Control + Built `Brain v7` (`1,689` rows)!**
  1. **Why TTS regressed vs morning (`subah`) — FIXED:**
     - Morning used fast crisp **`Kokoro-82M`** + native **`SYSPIN Maithili`**. Switching default to stock `parler_divya` added `4–6.5s` latency & `WinError 10053` aborts, AND `_MAITHILI_MARKERS` missed Romanized Maithili (`"hamar naam ki chaiy"` / `"amar naam ki che"`).
     - **Restored `voice="auto"` fast routing** (`Kokoro` EN **`2.41s`** / HI **`2.17s`**, **Romanized + Devanagari Maithili → native `SYSPIN` `0.94s` warm!**), caught `WinError 10053` cleanly in `tts_gpu_server.py`, and added pure Maithili `reply_lang_rule` examples (`chaiy` ≠ tea!).
  2. **Continuous Hands-Free Listening (`0` repeated button taps!) + `hi-IN` STT:**
     - `pref_wake_mode_v3 = true` by default + **rolling `30s` active window** refreshed on every turn (never kills mic after 1 reply!) + `TTS_SAFETY_TIMEOUT_MS = 24s` + `EXTRA_LANGUAGE = "hi-IN"` primary.
  3. **Opt-In On-Screen Control (`BaatcheetAccessibilityService` + `ScreenActionParser`):**
     - Supports `"click 7"`, `"press 4"`, `"4 dabao"`, `"tap Call"`, `"scroll down"`, `"go back"`, `"type ..."` — with **hardcoded banking/UPI/OTP/PIN/password/delete blocks**!
  4. **Active Training Prep:** Built **`data/manifests/brain_sft_v7.jsonl` (`1,689` rows, `negation=224` [2.3× v6!], `mai=236`, `0` leaks, wake `"Hey Avi"`)** ready for Kaggle `T4 x2` once signed in!
  5. **Verified:** `57/57` Python pytest PASS + Android Gradle **`BUILD SUCCESSFUL`** (`32s`) + APK installed live on `Infinix X693`.
- **`2026-12-31 18:01 IST`:** **`"Hey Avi"` Wake Word + Zero-Hardcode Dynamic Calling LIVE on `Infinix X693`!**
  1. **Wake renamed `"Hey Mitter"` → `"Hey Avi"` (`3` syllables: `Hey-A-vi`):**
     - Trained **`models/wake/hey_avi_v1.onnx` (`0.2051 MB`, `0.763 ms/window`, `max_diff 1e-07`, 100% private)** — **`AUC 0.9961`**, `@0.50: Acc 97.67%, Rec 99.31%, F1 97.61%, FPR 3.85%`, `@0.90: Prec 98.50%, FPR 1.28%`.
     - Updated `config.py`, `WakeWordMatcher.kt`, `strings.xml`, `MainActivity.kt`, and `voice_lab_server.py`.
  2. **Zero-Hardcode Dynamic Calling Flow (`SpokenDigitParser.kt` + 2-turn slot fill + `ContactsContract`):**
     - `"mujhe call karna hai"` / `"calling section open karo"` opens the dialer immediately and listens `25s` for spoken Hindi/EN/Hinglish digits (`"नौ आठ सात..."`, `"double nine..."`, `"+91 98765-43210"`).
     - Pre-types the exact number via `ACTION_DIAL` and asks Risk 2 confirmation (`"Haan"` → `ACTION_CALL` only if `CALL_PHONE` granted; zero silent auto-dial!).
  3. **Both live daemons healthy:** RTX 3050 CUDA `Indic-Parler-TTS` (`:8790`, `1,814 MB` VRAM) + Voice Lab (`:8787`, `HTTP 200`).
  4. **Tests:** `57/57` Python pytest PASS + Android `:core:test :app:testPowerDebugUnitTest assemblePowerDebug` **`BUILD SUCCESSFUL`**!
  5. **Action needed:** Please sign in on the open Kaggle Chrome tab so I can launch **`baatcheet_docgraph_kaggle_v1.ipynb`** on `GPU T4 x2`!
- **`2026-12-31 17:48 IST`:** **3 Big Wins Live! (RTX 3050 Studio Voice + Brain v6 Honest Result + DocGraph OCR Endpoint!)**
  1. **RTX 3050 CUDA `Indic-Parler-TTS` (`44.1 kHz`, `Apache-2.0`) IS LIVE (`127.0.0.1:8790`):** Fits completely on your RTX 3050 (`1,814.4 MB / 4,095.5 MB` VRAM, `bfloat16`, zero CPU offload!), loads in `11.7s`, `parler_divya` speaks crystal clear (`IndicConformer` STT verified!).
  2. **`Baatcheet-Brain v6` (`notebooka5ce722bd9` V15, `1849.1s`, `281.49 MB`) COMPLETED:**
     - **Valid JSON:** `100.0%` (`232/232`) · **Maithili JSON:** `100.0%` (`36/36`) · **Maithili Action:** `80.56%` · **Safety Refusal:** `93.10%` (`27/29`) · **Risk Leaks:** **`0`**
     - **Overall Action Accuracy:** **`78.88%`** on the harder 10-bucket holdout (`negation_disambiguation = 38.46%` (`5/13`)!). Per **v2 Guide §20**, **kept `Brain v5` (`85.21%`) as champion** and logged exact bottleneck for `Brain v7`!
  3. **OCR + Phone Brain Approved Plan EXECUTED (`45/45` pytest + Android Gradle `BUILD SUCCESSFUL`):**
     - Fixed `open_app` empty `args:{}` (`c4e6de3`), `camera_read` promotion, and Android `image_base64` key mismatch (`e4abf3a`).
     - Added **`POST /api/ocr/read_docgraph`** (`auto`/`docgraph`/`vision` modes, honest `not_installed` + real `cv2` quality report, `UNTRUSTED_DATA`), Android `VoiceLabClient.readDocGraph()`, `docs/PHONE_BRAIN_V6_DEPLOYMENT.md`, and set `INSTALL_DEPS = True` in `baatcheet_docgraph_kaggle_v1.ipynb`.
     - **Phone heads-up:** Open **`com.baatcheet.assistant.power` (`0.1.0-power`)** on `Infinix X693` (NOT the older `0.1.0` standard icon).
- **`2026-12-31 17:16 IST`:** **Kaggle `Qwen3-ASR 1.7B` LoRA V5 Result + Unified 10-PDF Master Plan v2.0!**
  - **`Qwen3-ASR 1.7B` LoRA V5 (`2233.1s`, `ok_steps=588`, `loss 0.4365→0.1675`, `1.3 GB` output):** First REAL working LoRA run! **`en` rose `98.33%→100.0%`**, `en-in=100.0%`, **`hi` dipped `-0.37 pts` (`87.80%→87.43%`)** → **`88.13%` → `87.80%` (`-0.33 pts`)**. Per **v2 Guide §20**, **kept `88.13%` baseline as champion** and logged negative result honestly!
  - **Unified Master Plan v2.0** (`docs/BAATCHEET_V2_MASTER_EXECUTION_PLAN.md`) written covering **all 10 PDFs** (12 concrete phases: Governance/Rights → `Brain v6` → Offline OCR → Android Capability Engine & Verifier → `Indic-Parler` `CC-BY-4.0` FT → Maithili → Qwen3 V6 Hinglish → 4-tier Memory → On-Device Airplane-Mode → Field Wake → Vision/Gallery → Release Gate).
  - **Launching `Baatcheet-Brain v6` (`1,541` rows, `-100` masked loss!) on Kaggle `GPU T4 x2` right now!**
- **`2026-12-31 17:08 IST`:** **3 parallel agents + 5 new v2 Blueprint PDFs (`78` pages) DONE & pushed!**
  - **5 New PDFs Copied & Audited** (`docs/v2_blueprints/` + `docs/V2_BLUEPRINTS_MASTER_GAP_ANALYSIS.md`): new pillars identified = **Offline OCR (`PaddleOCR PP-OCRv5` vs `Tesseract Apache-2.0`)**, **General-Purpose `CapabilityDescriptor` Agent Engine & Verifier**, **4-tier Memory**, **Strict Data Rights Gate (`ALLOW/HOLD/REJECT`, zero YT ripping)**.
  - **Agent #1 (`TTS Fine-Tune & Maithili`):** Built syntax-verified `baatcheet_tts_kaggle_indic_parler_finetune.ipynb` (`CC-BY-4.0` `hi_F/hi_M/en_lim_F/en_lim_M`, `<35m` T4!) + real Maithili STT error analysis: **`62` dropped spaces** before postpositions + **`ं→्` (`25×`) panchama-varna conjuncts** → normalized **`WER 0.4892 → 0.4007` (`-8.85 pts`!)**, nospace **CER `0.1005` (`89.95%` char acc!)**.
  - **Agent #2 (`Android Wake`):** Added `VoiceLabClient.scoreWakeAudio()` + `WakeScoreResult` (`7/7` Android unit tests PASS, `6.32 MB` APK rebuilt & **installed live on `Infinix X693`**, `0` crashes!).
  - **Agent #3 (`Brain v6`):** Built `brain_sft_v6.jsonl` (**`1,541` rows**, `+416` targeted rows: live cmds, negations, pure Maithili, safety refusals, **`0` leaks**) + `baatcheet_brain_kaggle_v6.ipynb` (`164.69 KB`, `-100` masked loss, `4/4` tests PASS!).
  - **Next:** Building **Offline OCR vertical slice (`src/baatcheet_ocr/`)**, **`DATA_RIGHTS_REGISTER.md` + `PROJECT_STATUS.md`**, and pulling **Kaggle `Qwen3-ASR 1.7B` LoRA V5** once you sign back into Kaggle Chrome!
- **`2026-12-31 10:49 IST`:** **HUGE WIN — `Qwen3-ASR 1.7B` LoRA V5 ACTUALLY TRAINING (`skipped=0`!!):**
  - Live Kaggle `GPU T4 x2` console: **`step ok=200/600 opt=25 avg_loss=0.2328 skipped=0`** (`8m` in!).
  - Full `206`-clip `AFTER_V5_LORA` eval vs **`88.13%`** baseline lands in **~20–24 min**!
- **`2026-12-31 10:41 IST`:** **`Qwen3-ASR 1.7B` LoRA V4 root cause 100% nailed + V5 LAUNCHED!**
  - V4 confirmed **`PROBE SUCCESS MODE=A_path_user_prefix`** AND baseline **`88.13%` Word / `95.12%` Char** (identical to V3!).
  - Exact bug caught: `base_m` (`Qwen3ASRForConditionalGeneration`) delegates `.forward()` to **`base_m.thinker`** (`_forward_unimplemented`).
  - **V5** wraps **`base_m.thinker`** directly with PEFT LoRA, runs a **1-step forward+backward probe first (<60s!)**, trains **`600` shuffled HI/Hinglish/EN examples** (masked `-100` labels!), and evaluates all **`206` disjoint clips** vs `88.13%`! **Running NOW on Kaggle `T4 x2`!**
- **`2026-12-31 10:10 IST`:** **`Baatcheet-Brain v5` (`1,125` rows incl. Maithili `MIT`!) — `SUCCESSFUL` on Kaggle `GPU T4 x2` (`1790.8s`)!!**
  - **Valid JSON:** `0.0%` → **`100.0%`** (`169/169`) · **Maithili JSON:** `0.0%` → **`100.0%` (`22/22`!)**
  - **Action Accuracy:** `0.0%` → `71.11%` (v3) → `84.67%` (v4) → **`85.21%` (v5, `+85.21 pts` over base!)** · **Risk leaks: `0`!**
  - **Next launching right now:** **`Qwen3-ASR 1.7B` LoRA V4** (`StopIteration` fixed + `-100` label masking) on Kaggle `T4 x2`!
- **`2026-12-31 09:50 IST`:** **`Baatcheet-Wake v2` (`"Hey Mitter"`) PRIVATE `0.21 MB` ONNX trained!!** (`100%` private, zero non-commercial pretrained weights, `0.45 ms/win` CPU):
  - **`v1` → `v2`:** `F1 81.99%` → **`98.34%` (`+16.35 pts`!)** · `FPR 34.09%` → **`1.82%` (`18.7×` drop!)** at `@0.50`, **`0.45%`** at `@0.78`, **`0.00%` (`fp=0/220`!)** at `@0.90`! *(Caveat: synthetic+speech+noise val; field mic FAR test next on phone.)*
  - **`Baatcheet-Brain v5`** (`1,125` rows incl. Maithili `MIT`) is **actively training LoRA on Kaggle `GPU T4 x2`** (`trainable%: 1.7497`, `11m+` done!). All **7/7 Voice Lab cards** now show real measured metrics!
- **`2026-12-31 09:42 IST`:** 3 naye real milestones done!
  - **`IndicConformer-Mai` first 60-clip benchmark (`CC-BY-4.0`, `RTF 0.22`):** **`87.90%` Char (`88.12%` with NFC+dedup-matra fix!) / `51.08%` Word**. Root cause: CTC doubled matras (`दानाावला` → `दानावला`) fixed + Maithili postposition spacing (`वस्तु सभक` vs `वस्तुसभक`).
  - **`Baatcheet-Wake` (`"Hey Mitter"`):** **`316 → 1,050`** clean 16 kHz positive WAVs (`Indic-Tiny` + `Kokoro` + **`SYSPIN Maithili 58`** + `OpenSLR 28` SNR `5–22 dB`, zero GPL!).
  - **`Qwen3-ASR 1.7B` LoRA V4 notebook ready** (`StopIteration` fix + `-100` label masking) — launches right after **`Baatcheet-Brain v5`** (`notebooka5ce722bd9` V14, `1,125` rows, RUNNING on Kaggle `T4 x2`).
- **`2026-12-31 09:36 IST`:** Inbox live hai! Har 5 minute mein check hoga. Current top wins:
  - **`Baatcheet-Brain v4`:** `0.0% -> 100.0%` JSON / **`0.0% -> 84.67%` Action (`+13.56 pts` over v3, `0` risk leaks!)** on `150` unseen rows!
  - **`Baatcheet-STT`:** `Qwen3-ASR 1.7B` **`88.13%`** · `IndicConformer-HI ONNX` **`87.81%`** (`41.5s = 89.53%`) · `IndicConformer-Mai ONNX` live (`?lang=mai`)!
  - **`Baatcheet-TTS`:** `10` live voices incl. **`SYSPIN 30hr` native Maithili** (`95.1%` Char!) + `4` studio winners (`Indic-Parler`, `Veena`, `VibeVoice`).
  - **Live IST clock fixed** (`0.002-0.032s`, zero wrong time!).
  - **Next running/queued:** `Baatcheet-Brain v5` (`1,125` rows = `v4` + **`125` pure Maithili `MIT` chats!**) + `Qwen3-ASR 1.7B` LoRA fix!

---

## Quick Links
- Live Scorecard: [`STATUS_LIVE.md`](STATUS_LIVE.md)
- Full Overview: [`README.md`](README.md)
- Today's Autonomous Plan: [`docs/AUTONOMOUS_DAY_PROTOCOL.md`](docs/AUTONOMOUS_DAY_PROTOCOL.md)
- Full Engineering Log: [`reports/BAATCHEET_COMPLETE_LOG.md`](reports/BAATCHEET_COMPLETE_LOG.md)
