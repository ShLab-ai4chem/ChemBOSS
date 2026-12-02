#!/bin/bash

# --- 设置变量 ---
llm_n_runs=15

DATE="20260526"
DATASET="buchwald_CCc1ccc(Nc2ccc(C)cc2)cc1"
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
EXP_TAG="consensus_llm_fixed_run${llm_n_runs}_gpt-5.4_repeat8"  # 这里可以灵活命名，比如 repeat10 或 LLM_run10
INPUT_PATH="${REPO_ROOT}/Data/00-basic/${DATASET}/categorical_variables_with_IUPAC.json"
REACTION_CONTEXT_PATH="${REPO_ROOT}/Data/00-basic/${DATASET}/reaction_category_with_IUPAC.json"
BASE_DIR="${REPO_ROOT}/Data/01-cluster/${DATASET}"

# 拼接成最终的任务文件夹名称
JOB_NAME="${DATE}_openai_api_reaction_category_cluster_${EXP_TAG}"
TASK_DIR="${BASE_DIR}/${JOB_NAME}"

# --- 执行命令 ---

# 1. 创建目录
mkdir -p "$TASK_DIR"

# 2. 后台运行 Python 脚本
# 使用 -u 参数确保日志实时写入
nohup python -u variable_category_cluster_via_llm_api.py \
    --input-json "$INPUT_PATH" \
    --reaction-context-json "$REACTION_CONTEXT_PATH" \
    --output-dir "$TASK_DIR" \
    --model "gpt-5.4" \
    --n-runs ${llm_n_runs} \
    --temperature-list 0.0 \
    --prompt-variant-mode "fixed" \
    --candidate-order-mode "fixed" \
    
    
    > "${TASK_DIR}/run.log" 2>&1 &

# 提示信息（可选）
echo "任务已提交，正在后台运行..."
echo "日志文件路径: ${TASK_DIR}/run.log"
