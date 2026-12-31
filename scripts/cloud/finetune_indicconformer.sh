#!/usr/bin/env bash
set -euo pipefail

# Private Baatcheet-STT Cloud GPU Fine-Tuning for IndicConformer 120M (AI4Bharat NeMo nemo-v2)
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"

CONFIG_FILE="${CONFIG_FILE:-scripts/cloud/indicconformer_finetune.yaml}"
NEMO_REPO_DIR="${NEMO_REPO_DIR:-external/AI4Bharat-NeMo}"
BASE_MODEL_ID="${BASE_MODEL_ID:-ai4bharat/indicconformer_stt_hi_hybrid_ctc_rnnt_large}"
BASE_NEMO_FILE="${BASE_NEMO_FILE:-checkpoints/base/indicconformer_hi.nemo}"
TRAIN_MANIFEST="${TRAIN_MANIFEST:-data/manifests/exports/indicconformer_train.json}"
DEV_MANIFEST="${DEV_MANIFEST:-data/manifests/exports/indicconformer_dev.json}"
OUTPUT_NEMO="${OUTPUT_NEMO:-checkpoints/baatcheet_indicconformer_private.nemo}"

LR="${LR:-5e-5}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-3}"
GRAD_CLIP="${GRAD_CLIP:-1.0}"
MAX_EPOCHS="${MAX_EPOCHS:-20}"
FREEZE_LOWER_BLOCKS="${FREEZE_LOWER_BLOCKS:-0}"
BATCH_DURATION="${BATCH_DURATION:-360.0}"
ACCUMULATE_GRAD_BATCHES="${ACCUMULATE_GRAD_BATCHES:-1}"
PRECISION="${PRECISION:-}"

if [[ -z "$PRECISION" ]]; then
  PRECISION="$(python -c "
try:
    import torch
    if torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability(0)
        bf16_ok = major >= 8 and getattr(torch.cuda, 'is_bf16_supported', lambda: False)()
        print('bf16-mixed' if bf16_ok else '16-mixed')
    else:
        print('32-true')
except Exception:
    print('bf16-mixed')
" 2>/dev/null || echo "bf16-mixed")"
fi

# Preflight HF_TOKEN check for HF account Shankar1162 on gated IndicConformer repo
TOKEN_VALUE="${HF_TOKEN:-${HUGGING_FACE_HUB_TOKEN:-}}"
if [[ -z "$TOKEN_VALUE" ]]; then
  echo "ERROR: HF_TOKEN (or HUGGING_FACE_HUB_TOKEN) for Shankar1162 is required before accessing gated $BASE_MODEL_ID" >&2
  exit 2
fi

if [[ ! -f "$CONFIG_FILE" ]]; then
  echo "ERROR: Missing config file: $CONFIG_FILE" >&2
  exit 1
fi

if [[ ! -f "$TRAIN_MANIFEST" || ! -f "$DEV_MANIFEST" ]]; then
  echo "ERROR: Missing IndicConformer NeMo manifests ($TRAIN_MANIFEST / $DEV_MANIFEST)" >&2
  exit 1
fi

mkdir -p "$(dirname "$BASE_NEMO_FILE")" "$(dirname "$OUTPUT_NEMO")"

if [[ ! -f "$BASE_NEMO_FILE" ]]; then
  echo "[Baatcheet-STT] Fetching gated base checkpoint $BASE_MODEL_ID via HF account Shankar1162..."
  BASE_MODEL_ID="$BASE_MODEL_ID" BASE_NEMO_FILE="$BASE_NEMO_FILE" python -c "
import os
import shutil
from huggingface_hub import HfApi, hf_hub_download

repo_id = os.environ['BASE_MODEL_ID']
target_path = os.path.abspath(os.environ['BASE_NEMO_FILE'])
local_dir = os.path.dirname(target_path)
token = os.environ.get('HF_TOKEN') or os.environ.get('HUGGING_FACE_HUB_TOKEN')

candidates = [
    'indicconformer_stt_hi_hybrid_ctc_rnnt_large.nemo',
    'indicconformer_stt_hi_hybrid_rnnt_large.nemo',
]
downloaded = None
last_err = None
for fname in candidates:
    try:
        downloaded = hf_hub_download(repo_id=repo_id, filename=fname, token=token, local_dir=local_dir)
        break
    except Exception as exc:
        last_err = exc

if downloaded is None:
    repo_files = HfApi(token=token).list_repo_files(repo_id=repo_id, repo_type='model')
    nemo_files = [f for f in repo_files if f.endswith('.nemo')]
    if not nemo_files:
        raise RuntimeError(f'No .nemo checkpoint found in {repo_id}: {last_err}')
    downloaded = hf_hub_download(repo_id=repo_id, filename=nemo_files[0], token=token, local_dir=local_dir)

if os.path.abspath(downloaded) != target_path:
    shutil.copyfile(downloaded, target_path)
print('Downloaded:', downloaded, '->', target_path)
"
fi

echo "[Baatcheet-STT] Running AI4Bharat NeMo (nemo-v2) CTC fine-tuning (precision=$PRECISION) -> $OUTPUT_NEMO"
python "$NEMO_REPO_DIR/examples/asr/speech_to_text_finetune.py" \
  --config-path="$(pwd)/scripts/cloud" \
  --config-name="indicconformer_finetune" \
  init_from_nemo_model="$BASE_NEMO_FILE" \
  model.decoder_type=ctc \
  model.train_ds.manifest_filepath="$TRAIN_MANIFEST" \
  model.train_ds.batch_duration="$BATCH_DURATION" \
  model.validation_ds.manifest_filepath="$DEV_MANIFEST" \
  model.validation_ds.batch_duration="$BATCH_DURATION" \
  model.optim.lr="$LR" \
  model.optim.weight_decay="$WEIGHT_DECAY" \
  model.optim.sched.name=CosineAnnealing \
  trainer.gradient_clip_val="$GRAD_CLIP" \
  trainer.max_epochs="$MAX_EPOCHS" \
  trainer.accumulate_grad_batches="$ACCUMULATE_GRAD_BATCHES" \
  trainer.precision="$PRECISION" \
  +freeze_lower_blocks="$FREEZE_LOWER_BLOCKS" \
  exp_manager.explicit_log_dir="checkpoints/baatcheet_indicconformer_runs" \
  +save_nemo_to="$OUTPUT_NEMO"

echo "[Baatcheet-STT] Evaluating fine-tuned private IndicConformer checkpoint..."
python scripts/cloud/evaluate_cloud_stt.py \
  --stage post_finetune \
  --indicconformer-model "$OUTPUT_NEMO" \
  --manifest data/manifests/benchmark.jsonl \
  --split-name benchmark \
  --report-dir reports
