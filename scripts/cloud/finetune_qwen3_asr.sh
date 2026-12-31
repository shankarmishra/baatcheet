#!/usr/bin/env bash
set -euo pipefail

# Private Baatcheet-STT Cloud GPU Fine-Tuning for Qwen3-ASR (1.7B / 0.6B)
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"

CONFIG_FILE="${CONFIG_FILE:-scripts/cloud/qwen3_asr_config.json}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen3-ASR-1.7B}"
TRAIN_FILE="${TRAIN_FILE:-data/manifests/exports/qwen3_asr_train.jsonl}"
DEV_FILE="${DEV_FILE:-data/manifests/exports/qwen3_asr_dev.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-checkpoints/baatcheet_qwen3_asr_private}"

LR="${LR:-2e-5}"
BATCH_SIZE="${BATCH_SIZE:-32}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
EPOCHS="${EPOCHS:-1}"
WARMUP_RATIO="${WARMUP_RATIO:-0.02}"
SAVE_STEPS="${SAVE_STEPS:-200}"
GRAD_CLIP="${GRAD_CLIP:-1.0}"
PRECISION="${PRECISION:-}"
BF16="${BF16:-}"
FP16="${FP16:-}"
GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-}"

if [[ -z "$PRECISION" ]]; then
  if [[ "${BF16,,}" == "true" || "$BF16" == "1" ]]; then
    PRECISION="bf16"
  elif [[ "${FP16,,}" == "true" || "$FP16" == "1" ]]; then
    PRECISION="fp16"
  else
    PRECISION="$(python -c "
try:
    import torch
    if torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability(0)
        bf16_ok = major >= 8 and getattr(torch.cuda, 'is_bf16_supported', lambda: False)()
        print('bf16' if bf16_ok else 'fp16')
    else:
        print('fp32')
except Exception:
    print('bf16')
" 2>/dev/null || echo "bf16")"
  fi
fi

PRECISION_ARGS=()
case "${PRECISION,,}" in
  bf16)
    PRECISION_ARGS=(--bf16 true --fp16 false)
    ;;
  fp16)
    PRECISION_ARGS=(--bf16 false --fp16 true)
    ;;
  fp32|32)
    PRECISION_ARGS=(--bf16 false --fp16 false)
    ;;
  *)
    echo "ERROR: Unsupported PRECISION='$PRECISION' (expected bf16, fp16, or fp32)" >&2
    exit 1
    ;;
esac

EXTRA_ARGS=()
if [[ "${GRADIENT_CHECKPOINTING,,}" == "true" || "$GRADIENT_CHECKPOINTING" == "1" ]]; then
  EXTRA_ARGS+=(--gradient_checkpointing true)
fi

if [[ ! -f "$CONFIG_FILE" ]]; then
  echo "ERROR: Missing config file: $CONFIG_FILE" >&2
  exit 1
fi

if [[ ! -f "$TRAIN_FILE" || ! -f "$DEV_FILE" ]]; then
  echo "ERROR: Missing Qwen3-ASR export manifests ($TRAIN_FILE / $DEV_FILE)" >&2
  exit 1
fi

mkdir -p "$OUTPUT_DIR"

echo "[Baatcheet-STT] Starting private Qwen3-ASR fine-tuning (model=$MODEL_ID, precision=$PRECISION) -> $OUTPUT_DIR"
python -m qwen_asr.finetuning.sft \
  --model_name_or_path "$MODEL_ID" \
  --train_file "$TRAIN_FILE" \
  --validation_file "$DEV_FILE" \
  --output_dir "$OUTPUT_DIR" \
  --learning_rate "$LR" \
  --per_device_train_batch_size "$BATCH_SIZE" \
  --gradient_accumulation_steps "$GRAD_ACCUM" \
  --num_train_epochs "$EPOCHS" \
  --warmup_ratio "$WARMUP_RATIO" \
  --save_steps "$SAVE_STEPS" \
  --max_grad_norm "$GRAD_CLIP" \
  "${PRECISION_ARGS[@]}" \
  "${EXTRA_ARGS[@]}" \
  --seed 7

echo "[Baatcheet-STT] Evaluating fine-tuned private Qwen3-ASR checkpoint..."
python scripts/cloud/evaluate_cloud_stt.py \
  --stage post_finetune \
  --qwen3-model "$OUTPUT_DIR" \
  --manifest data/manifests/benchmark.jsonl \
  --split-name benchmark \
  --report-dir reports
