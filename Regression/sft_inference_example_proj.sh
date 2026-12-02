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
LORA_DIR="${SAVE_RESULTS_DIR}/saved_lora"
INFR_DIR="${SAVE_RESULTS_DIR}/saved_inference"
SEARCHSPACE_PATH="${PROJECT_DIR}/inference_space.csv"

if [[ ! -f "${SEARCHSPACE_PATH}" ]]; then
    echo "Inference space does not exist: ${SEARCHSPACE_PATH}" >&2
    exit 1
fi

if [[ ! -d "${LORA_DIR}" ]]; then
    echo "Trained LoRA checkpoint does not exist: ${LORA_DIR}" >&2
    echo "Run sft_train_example_proj.sh first." >&2
    exit 1
fi

mkdir -p "${INFR_DIR}"

echo "Base model: ${BASE_MODEL_PATH}"
echo "Model card: https://huggingface.co/AI4Chem/ChemBOMAS-basemodel"
echo "Project: ${PROJECT_NAME}/${ROUND_NAME}"

export TOKENIZERS_PARALLELISM=false

deepspeed --num_nodes="${NNODES}" \
    --num_gpus="${GPUS}" \
    --master_addr="${MASTER_ADDR}" \
    --master_port="${MASTER_PORT}" \
    --node_rank="${RANK}" \
    "${SCRIPT_DIR}/sft_inference.py" \
    --pretrained_model_path "${BASE_MODEL_PATH}" \
    --searchspace_path "${SEARCHSPACE_PATH}" \
    --lora 1 \
    --batch_size 48 \
    --checkpoint_dir "${LORA_DIR}" \
    --load_by_torch 0 \
    --save_path "${INFR_DIR}" \
    --log_file "${SAVE_RESULTS_DIR}/LLM_inference.log" \
    --num_targets 1 \
    --output_target_names "Yield"

cp "${INFR_DIR}/pretrain_yields.pt" "${SAVE_RESULTS_DIR}/LLM_predict.pt"
cp "${INFR_DIR}/pretrain_predictions.csv" "${SAVE_RESULTS_DIR}/LLM_predict.csv"
