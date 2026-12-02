#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

# The defaults reproduce one complete dry-experiment run: 40 BO rounds for
# each of the 20 seeds defined in run_dryexp.py. Override any value through
# the environment, or append normal run_dryexp.py arguments.
DATASET_NAME="${DATASET_NAME:-Suzuki}"
PSEUDO_METHOD="${PSEUDO_METHOD:-SFT_1.0}"
PARTITION_METHOD="${PARTITION_METHOD:-expert}"
ACTIVATED_MODULE="${ACTIVATED_MODULE:-full}"
KAPPA="${KAPPA:-0.01}"
ITERATION="${ITERATION:-40}"
JOB_NAME="${JOB_NAME:-dryexp_reproduction}"

python "${SCRIPT_DIR}/run_dryexp.py" \
    --dataset_name "${DATASET_NAME}" \
    --pseudo_method "${PSEUDO_METHOD}" \
    --partition_method "${PARTITION_METHOD}" \
    --activated_module "${ACTIVATED_MODULE}" \
    --kappa "${KAPPA}" \
    --iteration "${ITERATION}" \
    --job_name "${JOB_NAME}" \
    "$@"
