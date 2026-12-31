# On-Device Offline Speech & Brain Pack Plan (`Infinix X693`, Android 11, `arm64-v8a`)

> **Target:** Zero-cloud, airplane-mode-ready Baatcheet commercial pack using ONLY verified SHA-256 artifacts in [`ON_DEVICE_PACK_MANIFEST.json`](ON_DEVICE_PACK_MANIFEST.json) and permissive licenses (`Apache-2.0` / `MIT` / `CC-BY-4.0` / 100% Private).
> **Device Envelope:** `Infinix X693` — Android `11` (API `30`), `arm64-v8a`, **`5,767 MB` RAM**.

---

## 1. Exact Disk & RAM Budget (Zero Cloud Fallback)

| Layer | Artifact | License | Disk Size | Delivery | Loaded RAM (est.) |
|---|---|---|---:|---|---:|
| **Wake Word** | `models/wake/hey_avi_v1.onnx` | 100% Private | **0.21 MB** | **Bundled in APK (`LIVE`)** | ~8 MB |
| **STT (HI/Hinglish)** | `indicconformer_hi_onnx/model.int8.onnx` | `MIT` | **131.30 MB** | Side-load pack | ~240 MB |
| **STT (Maithili)** | `indicconformer_mai_onnx/model.int8.onnx` | `MIT` | **131.30 MB** | Side-load pack | ~240 MB (lazy swap) |
| **TTS (HI + Hinglish)** | `indic_tiny_tts_hindi/onnx/` (4 ONNX files) | `CC-BY-4.0` | **86.80 MB** | Side-load pack | ~160 MB |
| **TTS (EN optional)** | `indic_tiny_tts_english/onnx/` (4 ONNX files) | `CC-BY-4.0` | **86.80 MB** | Side-load pack | ~160 MB (lazy swap) |
| **TTS (EN crisp)** | `kokoro_onnx/onnx/model_q8f16.onnx` | `Apache-2.0` | **82.05 MB** | Side-load pack | ~180 MB (lazy swap) |
| **TTS (Maithili)** | `syspin_maithili_{male,female}/*.pt` -> ONNX export pending | `CC-BY-4.0` | **317.83 MB** (PT) | Export int8/fp16 ONNX (~85 MB) | ~180 MB (lazy swap) |
| **AI Brain (`v7`/`v8`)** | `Qwen2.5-0.5B-Instruct` LoRA merged -> `Q4_K_M` GGUF | `Apache-2.0` | **~350 MB** | Side-load pack (`llama.cpp`) | ~520 MB |
| **OCR (`DocGraph v1`)** | `Baatcheet-DocGraph v1` (after Kaggle T4x2 train) | Private | TBD | Side-load pack | ~300 MB (on demand) |

**Active Steady-State RAM (HI/Hinglish mode):** `Wake (8) + STT-HI (240) + TTS-HI (160) + Brain (520)` ≈ **`~930 MB`** — comfortably fits inside `Infinix X693` (`5,767 MB` RAM, leaving `>2.5 GB` OS headroom!).

---

## 2. Exact `Indic-Tiny` HI/EN ONNX Runtime Pipeline (`86.80 MB` each)

Each `indic_tiny_tts_{hindi,english}/onnx/` pack contains 4 verified files:
1. `onnx_manifest.json` — phoneme/symbol table, sample rate (`24,000 Hz`), default speaker IDs (`indic_hi_male` / `indic_hi_female`).
2. `text_encoder.onnx` (`16.88 MB`) — text IDs + speaker embedding -> acoustic latent sequence + duration predictor.
3. `flow_decoder.onnx` (`18.28 MB`) — latent sequence -> mel spectrogram.
4. `vocoder.onnx` (`51.64 MB`) — mel spectrogram -> `24 kHz` PCM float waveform.

**Why `Indic-Tiny` is our #1 on-device HI/Hinglish TTS:**
- **`indic_hi_male` (`0.18–0.21s` CPU):** **`100.0%`** natural chat round-trip, **`100.0%`** currency/time/Dr. round-trip, **`94.3%`** WordAcc across 20 lines (`0.000%` clipping!).
- **`indic_hi_female` (`0.23–0.63s` CPU):** `92.3%` chat / `93.3%` currency+time.
- Pure ONNX -> runs directly via existing **`onnxruntime-android:1.21.0`** dependency (zero new heavy C++ engines needed!).

---

## 3. Sentence-Chunked Streaming Playback (Sub-0.5s Time-to-First-Audio)

1. Split LLM reply text on sentence boundaries (`।`, `.`, `?`, `!`, `\n`).
2. Normalize each chunk with T1 text normalizer (`₹1,25,000`, `10:30`, `Dr.`, `OTP`, digits).
3. Run `text_encoder -> flow_decoder -> vocoder` on **chunk 1** immediately and stream PCM straight into Android `AudioTrack` (`MODE_STREAM`, `24 kHz`, `ENCODING_PCM_16BIT`).
4. Synthesize **chunk 2..N** on a background coroutine while chunk 1 plays -> perceived latency feels real-time like Sarvam/ElevenLabs, with **0 bytes leaving the phone**.

---

## 4. Packaging & Verification Gates

1. **Integrity check:** Every side-loaded file MUST pass exact `sha256` verification against `docs/ON_DEVICE_PACK_MANIFEST.json` before `OrtSession` load.
2. **Storage path:** `context.getExternalFilesDir("packs")/<pack_id>/` (survives app updates, zero root required, zero Play Store asset bloat).
3. **Airplane-Mode Smoke Gate:** Disable Wi-Fi + mobile data on `Infinix X693`, say `"Hey Avi"` -> run HI/Hinglish/EN/MAI command -> verify STT + Brain + TTS (`0` network calls, `0` crashes, `<2.5s` TTFA).
4. **Pending Dependencies (explicitly honest):**
   - `SYSPIN Maithili` VITS `.pt` -> ONNX export script + `mai_postprocess` parity test.
   - `Brain v7` (`83.73%`) / `Brain v8` (running on Kaggle `GPU T4 x2`) LoRA merge -> `Q4_K_M` GGUF + `llama.cpp` JNI wrapper.
