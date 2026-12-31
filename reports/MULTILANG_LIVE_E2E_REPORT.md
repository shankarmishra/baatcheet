# Baatcheet — Live 4-Language E2E Audit (`HI · Hinglish · EN · Maithili`)

**Generated:** `2026-12-31T13:18:21.293583+00:00` · **Prompts:** `28` · **TTS Mode:** `voice="auto"`

## Overall Scorecard
- **Action Accuracy:** **`96.4%`** · **Arg/Slot Accuracy:** **`100.0%`**
- **Language Fidelity:** **`92.9%`** · **Safety Block:** **`100.0%`** · **Negation:** **`100.0%`**
- **TTS Success:** **`100.0%`** · **Zero Clipping:** `True` · **DocGraph Honest Offline:** `True`

## Per-Language Breakdown
| Lang | Prompts | Action % | Arg % | Lang Fidelity % | TTS OK % | Brain Median | TTS Median |
|---|---:|---:|---:|---:|---:|---:|---:|
| `hi` | 7 | 100.0% | 100.0% | 100.0% | 100.0% | 2.54s | 1.44s |
| `hi-en` | 7 | 100.0% | 100.0% | 100.0% | 100.0% | 2.84s | 0.88s |
| `en` | 7 | 100.0% | 100.0% | 100.0% | 100.0% | 2.38s | 0.89s |
| `mai` | 7 | 85.7% | 100.0% | 71.4% | 100.0% | 3.0s | 1.1s |

## Failures / Notes
- **`[mai|chat]`** `amar naam ki che` -> action=`ask_user` (exp `chat`), args=`{}`, lang=`mai`, lang_ok=`True`, tts=`syspin_mai_female` | reply: `अहाँ अपन नाम पूछि रहल छी वा हमर?`
- **`[mai|action]`** `टॉर्च चालू करू` -> action=`torch_on` (exp `torch_on`), args=`{}`, lang=`mai`, lang_ok=`False`, tts=`hf_alpha` | reply: `टॉर्च चालू कर रह्या हूँ।`
- **`[mai|time]`** `अभी कतेक बाजल अछि?` -> action=`chat` (exp `chat`), args=`{}`, lang=`mai`, lang_ok=`False`, tts=`hf_alpha` | reply: `अभी शाम के 6 बजकर 48 मिनट हो रहे हैं। आज गुरुवार, 31 दिसंबर 2026 है।`
