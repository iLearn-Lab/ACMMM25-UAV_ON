#!/usr/bin/env bash
# Run the training-free BEEA-inspired UAV-ON v1 evaluator.
#
# This wrapper follows the same launch pattern as the existing baseline scripts:
# first start the AirSim simulator server, then run this script with a dataset path.
# The BEEA v1 wrapper defaults to `simple` visual features, so no training or model
# download is required for the first structural smoke test.

set -euo pipefail

# Resolve the repository root and load the uv-created Python interpreter path.
cd "$(dirname "$0")/.."
source scripts/uavon_env.sh
root_dir=.

# Allow cluster/job scripts to override common runtime settings through env vars.
# UAVON_DATASET_PATH must be set to a real UAV-ON dataset JSON before evaluation.
echo "$PWD"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "$UAVON_PYTHON" -u "$root_dir/src/eval_beea.py" \
    --maxActions "${UAVON_MAX_ACTIONS:-150}" \
    --eval_save_path "$root_dir/beea_uavon_logs/scene" \
    --dataset_path "${UAVON_DATASET_PATH:-your/dataset/path}" \
    --is_fixed "${UAVON_IS_FIXED:-true}" \
    --gpu_id "${UAVON_GPU_ID:-0}" \
    --batchSize "${UAVON_BATCH_SIZE:-1}" \
    --simulator_tool_port "${UAVON_SERVER_PORT_START:-30000}" \
    --beea_feature_mode "${UAVON_BEEA_FEATURE_MODE:-simple}" \
    --beea_debug "${UAVON_BEEA_DEBUG:-true}"
