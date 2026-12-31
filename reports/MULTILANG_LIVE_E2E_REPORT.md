# Baatcheet — Live 4-Language 60-Prompt E2E Audit (`HI · Hinglish · EN · Maithili`)

**Generated:** `2026-12-31T14:27:14.098530+00:00` · **Prompts:** `60` · **TTS Mode:** `voice="auto" + explicit lang`

## Overall Scorecard
- **Action Accuracy:** **`98.3%`** · **Arg/Slot Accuracy:** **`100.0%`**
- **Language Fidelity:** **`98.3%`** · **Exact TTS Voice Match:** **`98.3%`**
- **Screen Actions:** **`100.0%`** · **Safety Block:** **`100.0%`** · **Negation:** **`100.0%`**
- **TTS Success:** **`100.0%`** · **Zero Clipping:** `True` · **DocGraph Honest Offline:** `True`

## Per-Language Breakdown
| Lang | Prompts | Action % | Arg % | Lang Fidelity % | Voice Match % | TTS OK % | Brain Median | TTS Median |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `hi` | 15 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 0.02s | 0.15s |
| `hi-en` | 15 | 93.3% | 100.0% | 93.3% | 93.3% | 100.0% | 0.02s | 0.1s |
| `en` | 15 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 0.02s | 0.51s |
| `mai` | 15 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 0.03s | 0.73s |

## Failures / Notes
- **`[hi-en|action]`** `torch on` -> action=`torch_on` (exp `torch_on`), args=`{}`, lang=`en`, lang_ok=`False`, voice=`hf_alpha` (vm=`False`) | reply: `Turning on the torch.`
- **`[hi-en|chat]`** `bhai neend aa rahi hai kya karun` -> action=`call` (exp `chat`), args=`{'to': 'bhai'}`, lang=`hi-en`, lang_ok=`True`, voice=`indic_hi_female` (vm=`True`) | reply: `बहुत नई है, मैंने बहुत नई है। आपका स्वागत है।`
