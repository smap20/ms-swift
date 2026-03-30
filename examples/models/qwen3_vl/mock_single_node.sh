#!/usr/bin/env bash
set -euo pipefail

THIS_SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
THIS_REPO_ROOT=$(cd -- "${THIS_SCRIPT_DIR}/../../.." && pwd)

if [ -f "${THIS_REPO_ROOT}/scripts/activate_shared_env.sh" ]; then
  # shellcheck disable=SC1091
  source "${THIS_REPO_ROOT}/scripts/activate_shared_env.sh"
fi

MODEL_PATH="${MODEL_PATH:-/mnt/starvla_workspace/checkpoints/Qwen3-VL-4B-Instruct}"
DEFAULT_QWEN3_VL_DATASET_PATH="${THIS_SCRIPT_DIR}/mock_train.jsonl"
QWEN3_VL_DATASET_PATH="${QWEN3_VL_DATASET_PATH:-${DEFAULT_QWEN3_VL_DATASET_PATH}}"
QWEN3_VL_OUTPUT_DIR="${QWEN3_VL_OUTPUT_DIR:-${THIS_REPO_ROOT}/output/qwen3_vl_mock_single_node}"
TORCH_DTYPE="${TORCH_DTYPE:-float16}"

if [ ! -d "${MODEL_PATH}" ]; then
  echo "Model path not found: ${MODEL_PATH}" >&2
  exit 1
fi

if [ ! -f "${QWEN3_VL_DATASET_PATH}" ] && [ -f "${DEFAULT_QWEN3_VL_DATASET_PATH}" ]; then
  echo "Dataset file not found at ${QWEN3_VL_DATASET_PATH}, fallback to ${DEFAULT_QWEN3_VL_DATASET_PATH}" >&2
  QWEN3_VL_DATASET_PATH="${DEFAULT_QWEN3_VL_DATASET_PATH}"
fi

if [ ! -f "${QWEN3_VL_DATASET_PATH}" ]; then
  echo "Dataset file not found: ${QWEN3_VL_DATASET_PATH}" >&2
  exit 1
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export IMAGE_MAX_TOKEN_NUM="${IMAGE_MAX_TOKEN_NUM:-256}"
export TOKENIZERS_PARALLELISM=false

swift sft \
  --model "${MODEL_PATH}" \
  --dataset "${QWEN3_VL_DATASET_PATH}" \
  --split_dataset_ratio 0 \
  --tuner_type lora \
  --torch_dtype "${TORCH_DTYPE}" \
  --num_train_epochs "${NUM_TRAIN_EPOCHS:-1}" \
  --per_device_train_batch_size "${PER_DEVICE_TRAIN_BATCH_SIZE:-1}" \
  --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS:-1}" \
  --learning_rate "${LEARNING_RATE:-1e-4}" \
  --lora_rank "${LORA_RANK:-8}" \
  --lora_alpha "${LORA_ALPHA:-16}" \
  --target_modules all-linear \
  --freeze_vit true \
  --freeze_aligner true \
  --gradient_checkpointing true \
  --save_strategy epoch \
  --save_total_limit 1 \
  --save_only_model true \
  --logging_steps 1 \
  --max_length "${MAX_LENGTH:-1024}" \
  --output_dir "${QWEN3_VL_OUTPUT_DIR}" \
  --warmup_ratio 0 \
  --dataset_num_proc 1 \
  --dataloader_num_workers 0
