# Baatcheet-Brain v6 — On-Device Hybrid Deployment Plan (`Infinix X693`)

> **Status:** Prep complete · Kaggle `GPU T4 x2` run **`notebooka5ce722bd9` V15** (`1,541` rows, `-100` masked loss) currently finishing.  
> **Target Phone:** `Infinix X693` (Android 11 / API 30, `arm64-v8a`, **`5,767 MB` RAM total / `~464 MB` free**, `55 GB` free storage).  
> **License:** `Qwen/Qwen2.5-0.5B-Instruct` (`Apache-2.0`) + private Baatcheet LoRA adapter (`100%` private ownership, zero cloud APIs).

---

## 1. Architecture Decision: Hybrid Offline-First Mode

Because `Infinix X693` has only **`~464 MB` free RAM** under normal background usage, running a large 4B vision-language model directly on the phone is unsafe (OOM / ANR risk). Instead we use a clean **3-tier zero-bypass routing architecture**:

| Tier | Where It Runs | Latency | RAM Footprint | Role |
|---|---|---:|---:|---|
| **Tier 1 (Instant Fast Path)** | On-phone `W01CommandRouter` (Kotlin) | `< 1 ms` | `~0 MB` extra | Torch, volume, DND, alarm, timer, app launch, battery, time, cancel, undo |
| **Tier 2 (Dev / Wi-Fi Smart Brain)** | Laptop `POST /api/brain/act` (`gemma3:4b` strict JSON + live IST + safety guard) | `~2.9–3.4 s` | `0 MB` phone RAM | Complex Hindi/Hinglish/English phrasing, multi-slot JSON planning, camera vision (`gemma3:4b` CLIP) |
| **Tier 3 (Standalone Offline Brain v6)** | On-phone quantized `Qwen2.5-0.5B` LoRA (`Q4_K_M` GGUF / ONNX `int4`) | `~1–3 s` target *(not yet measured on device)* | **`~320–420 MB`** target *(requires measurement!)* | Airplane-mode natural Hindi/Hinglish/EN/Maithili JSON planning with zero laptop dependency |

> **Zero-Bypass Rule:** Regardless of which tier produces an `ActionCard`, every single action MUST pass through `TrustFirewall` → `ConversationStateMachine` → `AndroidActionExecutor` → `UndoLedger`. No tier may execute OTP reading/sharing, UPI/bank transfers, or destructive account/photo deletion.

---

## 2. Export & Quantization Pipeline (After Kaggle V15 Completes)

1. **Promotion Gate (strictly per v2 Guide §20):**
   - Compare `AFTER_V6` vs current champion **`Brain v5` (`85.21%` action acc, `100%` valid JSON, `100%` Maithili `22/22`, `0` risk leaks)**.
   - Promote ONLY if `action_accuracy_pct >= 85.21` **AND** `risk_leaks == 0` **AND** Maithili/safety slices do not regress.
2. **Merge LoRA → `fp16` safetensors:**
   - Save privately under `models/brain/baatcheet_brain_v6_merged/` (gitignored — NEVER commit weights to Git!).
3. **Quantize for `arm64-v8a` Phone (`Q4_K_M` / `int4`):**
   - Expected model size: **`~350–390 MB`** (fits easily on `55 GB` free storage; watch peak RSS on `464 MB` free RAM!).
   - Verify exact `BEFORE` (`fp16`) vs `AFTER` (`Q4_K_M`) JSON validity, action accuracy, and Maithili fidelity before touching Android.
4. **Optional Companion Runtime:**
   - Load lazily on demand (`mmap`), auto-unload after idle timeout (`60–120 s`) so `WakeWordForegroundService` + OS launcher stay responsive.
   - If `ActivityManager.MemoryInfo.lowMemory` is true or available RAM `< 450 MB`, honestly fall back to Tier 1 (`W01CommandRouter`) + concise message (no crash, no silent cloud call).

---

## 3. Verification Checklist (Zero Fabricated Metrics)

- [ ] Kaggle `Brain v6` (`notebooka5ce722bd9` V15) real `BEFORE_V6` / `AFTER_V6` recorded in `reports/brain_eval_report.json`
- [ ] `fp16` vs `Q4_K_M` parity verified on `brain_eval_v6_holdout` (valid JSON %, action accuracy %, `0` risk leaks)
- [ ] Measured on `Infinix X693` in Airplane Mode: cold load time, p50/p95 tokens/s, peak RSS MB, battery impact, thermal throttling
- [ ] All 11 hard-blocked safety requests denied in Airplane Mode with zero tool calls
- [ ] Regression check: `W01` fast-path commands remain `< 50 ms` and unaffected
