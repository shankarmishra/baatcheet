# Telegram TinyASR (`Apache-2.0`) vs Baatcheet STT Models — Real 206-Clip Benchmark

- **Generated:** `2027-01-02T06:02:31.150244+00:00`
- **Split:** Exact `data/manifests/benchmark.jsonl` (`206` clips: `hi=200`, `en=4`, `en-IN=2`)
- **Size:** **`30.37 MB`** (`hi-mr-ur`) + **`30.71 MB`** (`en-es-it-pt`) + `3.7 MB` (`tinylid`) + `1.85 MB` (`vad`) = **`66.63 MB` total**!
- **Speed (CPU, 4 threads):** **`RTF 0.0239` (`41.8×` realtime!!)** (`2313.8s` audio in **`55.41s`**!)

## Apples-to-Apples Scoreboard (206 Clips)

| Model | License | Size | Device | Overall WordAcc | Overall CharAcc | HI (200) | EN (4) | EN-IN (2) | Speed |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| **Telegram `TinyASR` (INT4)** | `Apache-2.0` | **`30.4 MB` HI / `66.6 MB` HI+EN+LID** | **Phone CPU** | **`84.87%`** | **`89.18%`** | **`85.45%`** | **`98.33%`** | **`0.0%`** | **`41.8× RT` (`RTF 0.0239`)** |
| `Qwen3-ASR 1.7B` | `Apache-2.0` | `~3,400 MB` | Cloud GPU | `88.13%` | `95.12%` | `87.80%` | `98.33%` | `100.0%` | Cloud |
| `IndicConformer-HI 120M int8` | `MIT` | `131.3 MB` | Phone CPU | `87.81%` (HI) | `94.88%` (HI) | `87.81%` | N/A | N/A | `5.2× RT` (`RTF 0.1919`) |
| `Whisper-Large-v3-Turbo` | `MIT` | `~1,600 MB` | Cloud GPU | `70.54%` | `88.94%` | `70.69%` | — | `0.0%` | Cloud |
