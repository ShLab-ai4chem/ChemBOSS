#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
RUNNER="${SCRIPT_DIR}/run_dryexp.py"
DATA_ROOT="${1:-${REPO_ROOT}/Data/03-bo}"

SEEDS="${2:-${SEEDS:-100}}"
ITERATION="${ITERATION:-40}"
read -r -a SEED_LIST <<< "$SEEDS"
[[ ${#SEED_LIST[@]} -gt 0 ]] || {
    printf 'At least one seed is required.\n' >&2
    exit 1
}

run_case() {
    local module="$1"
    local partition="$2"
    local kappa="$3"
    local pseudo="$4"
    local output_dir="$5"

    printf '\n[ChemBOSS] module=%s partition=%s kappa=%s pseudo=%s seeds=%s\n' \
        "$module" "$partition" "$kappa" "$pseudo" "${SEED_LIST[*]}"

    python "$RUNNER" \
        --dataset_name Suzuki \
        --activated_module "$module" \
        --partition_method "$partition" \
        --pseudo_method "$pseudo" \
        --kappa "$kappa" \
        --iteration "$ITERATION" \
        --seeds "${SEED_LIST[@]}" \
        --output_dir "$output_dir"
}

for module in full wo_both wo_data wo_knowledge; do
    run_case \
        "$module" \
        expert \
        0.01 \
        SFT_1.0 \
        "${DATA_ROOT}/ablation_experiment/Suzuki/${module}/0.01/expert/SFT_1.0"
done

for partition in \
    expert \
    llm_consensus_1 \
    llm_consensus_2 \
    llm_consensus_4 \
    llm_consensus_5 \
    random_auto_clusters_1 \
    random_auto_clusters_2 \
    random_auto_clusters_3 \
    random_auto_clusters_4 \
    random_auto_clusters_5 \
    rdkit_auto_clusters \
    single_fixed_llm_1 \
    single_fixed_llm_2 \
    single_fixed_llm_3 \
    single_fixed_llm_4 \
    single_fixed_llm_5
do
    run_case \
        wo_data \
        "$partition" \
        0.01 \
        SFT_0.5 \
        "${DATA_ROOT}/partition_method/Suzuki/wo_data/0.01/${partition}/SFT_0.5"
done

run_case \
    wo_data \
    llm_consensus_3 \
    0.1 \
    SFT_0.5 \
    "${DATA_ROOT}/partition_method/Suzuki/wo_data/0.1/llm_consensus_3/SFT_0.5"

printf '\n[ChemBOSS] Completed 21 Suzuki formal BO configurations with seeds=%s.\n' "${SEED_LIST[*]}"
