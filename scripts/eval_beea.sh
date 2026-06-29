#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
source scripts/uavon_env.sh
root_dir=.

echo "$PWD"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "$UAVON_PYTHON" -u "$root_dir/src/eval_beea_uavon.py" \
    --maxActions "${UAVON_MAX_ACTIONS:-150}" \
    --eval_save_path "$root_dir/beea_uavon_logs/scene" \
    --dataset_path "${UAVON_DATASET_PATH:-your/dataset/path}" \
    --is_fixed true \
    --gpu_id 0 \
    --batchSize "${UAVON_BATCH_SIZE:-1}" \
    --simulator_tool_port "${UAVON_SERVER_PORT_START:-30000}" \
    --beea_feature_mode simple \
    --beea_debug true
