# Baatcheet — 3 Hindi Real Calls STT Accuracy & TTS Playback Report

- **Generated:** `2027-01-02T07:15:42.726955+00:00`
- **Calls Aggregated (1 min stereo L/R each):** hi_01_call, hi_02_call, hi_03_call
- **Honesty Note:** Real unscripted `CC-BY-4.0` phone calls have NO ground-truth transcript — so we report **Cross-Model Agreement % (no ref)**, **Script Purity %**, **Foreign-Script Garbage Leaks**, **Punctuation/Digits**, **Speed (`s/min`, `× RT`)**, and **TTS Round-Trip Readability %** (never fabricated WER!).

## 1. Aggregate Quality Across 3 Real Hindi Calls

| Model | Avg `s/min` | Speed (`× RT`) | Avg Words | Agreement % (no ref) | Devanagari Purity % | Foreign Leaks | Punctuation | Digits |
|---|---|---|---|---|---|---|---|---|
| **AI4Bharat IndicConformer-HI (120M int8)** | `43.44s` | `1.5×` | `87.3` | `22.1%` | `100.0%` | `0` | `0` | `0` |
| **Telegram TinyASR INT4 (HI/Hinglish)** | `2.75s` | `22.0×` | `77.3` | `21.6%` | `99.3%` | `0` | `25` | `4` |
| **OpenAI Whisper-Small (244M, chunked)** | `67.4s` | `0.9×` | `103.3` | `9.5%` | `97.5%` | `2` | `17` | `0` |
| **Telegram TinyASR INT4 (EN/ES/IT/PT)** | `1.93s` | `31.2×` | `4.3` | `3.5%` | `0.0%` | `0` | `3` | `0` |

## 2. TTS Spoken Back (`hi_01_call`, `2.0 min`)

### 1. Telegram TinyASR HI (`indic_hi_male`, round-trip readability **`100.0%`**)
- **Audio:** `data/audio/tts_compare/1_tinyasr_hi_stt_tts.wav`
- **Exact STT Text Spoken:** बस गुज़र ही रही है, अहमद कहाँ गया? क्योंकि वहाँ पर नज़र तो नहीं आया बाहर जाते हुए, हो सकता है कुछ लेने गया हो और आप सुनाओ. और क्या हो रहा है. काम करने में बहुत खुश रहती है. हाँ डॉक्टर साहब चलेगी. फ्री का डॉक्टर

### 2. AI4Bharat IndicConformer HI (`indic_hi_male`, round-trip readability **`67.3%`**)
- **Audio:** `data/audio/tts_compare/2_indicconformer_hi_stt_tts.wav`
- **Exact STT Text Spoken:** बस गुजरी र है अहमद कहा क्या ्योंकि व नजर तो नहीं आया बाहर जाते भी हो सकते कुछ लेने गयाओ औरनाओ बता ही निक गया हा वो काम करना काम करने में बहुत खुश रह चलेगी अच्छा अच्छाका बोल ड्रकट चले जाए उधर जाके चेक चु कर आके

### 3. OpenAI Whisper Small (`indic_hi_male`, round-trip readability **`43.1%`**)
- **Audio:** `data/audio/tts_compare/3_whisper_small_stt_tts.wav`
- **Exact STT Text Spoken:** अच्वामने कुन या नपी को बगत गुदरी रही लिए आमद कां गया वो तुम्तिम वु अंपा लग नादद तो नहीं आप बार जाते भी वासाविदे क अग, बगर बता है, अनी कर निया हा अर्ग या वराए अंग़ अ अ, आप अ अव उग़ाम करने बोग पुईष्रेत गे अ उ उन

### 4. Telegram TinyASR EN (`indic_en_male`, round-trip readability **`40.0%`**)
- **Audio:** `data/audio/tts_compare/4_tinyasr_en_stt_tts.wav`
- **Exact STT Text Spoken:** Was Bozari Reggya and Montgangia.
