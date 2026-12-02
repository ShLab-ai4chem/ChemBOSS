#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="$(dirname "$SCRIPT_DIR")"

# Base model: https://huggingface.co/AI4Chem/ChemBOMAS-basemodel
# Transformers downloads the model through the Hugging Face Hub. Set HF_HOME
# when a persistent model cache is needed, or override BASE_MODEL_PATH with a
# local snapshot directory.
source "${SCRIPT_DIR}/config/env_volcengine.sh"

PROJECT_NAME="${PROJECT_NAME:-example_proj}"
ROUND_NAME="${ROUND_NAME:-round_n}"
BASE_MODEL_PATH="${BASE_MODEL_PATH:-AI4Chem/ChemBOMAS-basemodel}"

PROJECT_DIR="${BASE_DIR}/Data/02-regression/${PROJECT_NAME}"
SAVE_RESULTS_DIR="${PROJECT_DIR}/${ROUND_NAME}"
EVAL_DIR="${SAVE_RESULTS_DIR}/saved_eval"
LORA_DIR="${SAVE_RESULTS_DIR}/saved_lora"
CONFIG_DIR="${SCRIPT_DIR}/config"

required_paths=(
    "${PROJECT_DIR}/${ROUND_NAME}"
    "${CONFIG_DIR}/yield_ft_ds_config.json"
    "${CONFIG_DIR}/method_notes.txt"
)

for path in "${required_paths[@]}"; do
    if [[ ! -e "$path" ]]; then
        echo "Required path does not exist: $path" >&2
        exit 1
    fi
done

mkdir -p "${EVAL_DIR}" "${LORA_DIR}"
latest=$(<"${CONFIG_DIR}/method_notes.txt")

echo "Base model: ${BASE_MODEL_PATH}"
echo "Model card: https://huggingface.co/AI4Chem/ChemBOMAS-basemodel"
echo "Project: ${PROJECT_NAME}/${ROUND_NAME}"

export TOKENIZERS_PARALLELISM=false

deepspeed --num_nodes="${NNODES}" \
    --num_gpus="${GPUS}" \
    --master_addr="${MASTER_ADDR}" \
    --master_port="${MASTER_PORT}" \
    --node_rank="${RANK}" \
    "${SCRIPT_DIR}/sft_train.py" \
    --pretrained_model_path "${BASE_MODEL_PATH}" \
    --lora_adapter_path "None" \
    --yield_predictor_path "None" \
    --num_epoch 100 \
    --lr 1e-4 \
    --data_path "${PROJECT_DIR}" \
    --data_name "${ROUND_NAME}" \
    --per_device_train_batch_size 24 \
    --save_root "${EVAL_DIR}" \
    --gradient_accumulation_steps 1 \
    --use_lora 1 \
    --log_file "${SAVE_RESULTS_DIR}/LLM_SFT.log" \
    --deepspeed_config "${CONFIG_DIR}/yield_ft_ds_config.json" \
    --mlp_lr_multiplier 1 \
    --save_interval 30 \
    --save_lora_adapter 1 \
    --save_predictor 1 \
    --lora_adapter_save_path "${LORA_DIR}" \
    --run_test 1 \
    --eval_save_ckpt 0 \
    --pooling_method "last_token" \
    --wandb_disable 0 \
    --wandb_offline 1 \
    --load_by_torch 0 \
    --latest_method_notes "${latest}" \
    --use_cluster 0 \
    --num_targets 1 \
    --output_target_names "Yield" \
    --loss_scale 1.0
