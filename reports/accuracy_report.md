# Baatcheet-STT Baseline vs Post-Fine-Tuning Accuracy Report

- **Generated At (UTC)**: `2026-12-30T16:31:08.626999+00:00`
- **Evaluation Split**: `benchmark` (SHA-256: `f9adc4756f381e4d8c9b8e5cf321c3a03dd3adcb77352cf02e461cca1a9f1916`)
- **Private Ownership**: `baatcheet_stt_private=True`, `m9_public_release=False`

## Model Accuracy Summary

| Model | Stage | Measurement Status | OI-Word Acc % | Word Acc % | Char Acc % | OI-WER | WER | Negation Recall % | Silence Hallucination % |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| IndicConformer 120M | Baseline | `auth_required_gated` | null (unmeasured) | null (unmeasured) | null (unmeasured) | null | null | null (unmeasured) | null (unmeasured) |
| IndicConformer 120M | Post-FT | `runtime_unavailable_local_cpu` | null (unmeasured) | null (unmeasured) | null (unmeasured) | null | null | null (unmeasured) | null (unmeasured) |
| Qwen3-ASR | Baseline | `runtime_unavailable_local_cpu` | null (unmeasured) | null (unmeasured) | null (unmeasured) | null | null | null (unmeasured) | null (unmeasured) |
| Qwen3-ASR | Post-FT | `runtime_unavailable_local_cpu` | null (unmeasured) | null (unmeasured) | null (unmeasured) | null | null | null (unmeasured) | null (unmeasured) |

## Measurement Details & Paired Bootstrap 95% CI

### IndicConformer 120M (`ai4bharat/indicconformer_stt_hi_hybrid_ctc_rnnt_large`)
- **Baseline status**: `auth_required_gated` — HF_TOKEN for Shankar1162 not set; gated ai4bharat/indicconformer_stt_hi_hybrid_ctc_rnnt_large cannot be fetched locally.
- **Post-FT status**: `runtime_unavailable_local_cpu` — Cloud GPU fine-tuning not yet executed; run scripts/cloud/finetune_indicconformer.sh on GPU.
- **Speaker-Clustered Paired Bootstrap 95% CI**: `unmeasured` (awaiting paired baseline + post-FT GPU measurements)

### Qwen3-ASR (`Qwen/Qwen3-ASR-1.7B`)
- **Baseline status**: `runtime_unavailable_local_cpu` — Qwen3-ASR runtime unavailable on local CPU: No module named 'qwen_asr'
- **Post-FT status**: `runtime_unavailable_local_cpu` — Cloud GPU fine-tuning not yet executed; run scripts/cloud/finetune_qwen3_asr.sh on GPU.
- **Speaker-Clustered Paired Bootstrap 95% CI**: `unmeasured` (awaiting paired baseline + post-FT GPU measurements)

## Cloud GPU Fine-Tuning & Evaluation Commands

```bash
bash scripts/cloud/finetune_qwen3_asr.sh
bash scripts/cloud/finetune_indicconformer.sh
python scripts/cloud/evaluate_cloud_stt.py --stage both
```
