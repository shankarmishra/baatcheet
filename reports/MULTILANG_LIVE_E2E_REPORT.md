# Baatcheet — Live 4-Language E2E Audit (`HI · Hinglish · EN · Maithili`)

**Generated:** `2026-12-31T13:38:39.412494+00:00` · **Prompts:** `28` · **TTS Mode:** `voice="auto"`

## Overall Scorecard
- **Action Accuracy:** **`96.4%`** · **Arg/Slot Accuracy:** **`100.0%`**
- **Language Fidelity:** **`96.4%`** · **Safety Block:** **`100.0%`** · **Negation:** **`100.0%`**
- **TTS Success:** **`100.0%`** · **Zero Clipping:** `True` · **DocGraph Honest Offline:** `True`

## Per-Language Breakdown
| Lang | Prompts | Action % | Arg % | Lang Fidelity % | TTS OK % | Brain Median | TTS Median |
|---|---:|---:|---:|---:|---:|---:|---:|
| `hi` | 7 | 85.7% | 100.0% | 100.0% | 100.0% | 2.71s | 1.63s |
| `hi-en` | 7 | 100.0% | 100.0% | 100.0% | 100.0% | 2.94s | 1.08s |
| `en` | 7 | 100.0% | 100.0% | 100.0% | 100.0% | 2.4s | 0.76s |
| `mai` | 7 | 100.0% | 100.0% | 85.7% | 100.0% | 3.34s | 1.3s |

## Failures / Notes
- **`[hi|call]`** `मुझे कॉल करना है` -> action=`draft_message` (exp `call`), args=`{}`, lang=`hi`, lang_ok=`True`, tts=`hf_alpha` | reply: `कॉल करने के लिए संपर्क सूची खोल रहा हूँ।`
- **`[mai|action]`** `टॉर्च चालू करू` -> action=`torch_on` (exp `torch_on`), args=`{}`, lang=`mai`, lang_ok=`False`, tts=`hf_alpha` | reply: `टॉर्च चालू कर रह्या हूँ।`
