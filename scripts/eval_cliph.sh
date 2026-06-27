#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
source scripts/uavon_env.sh
root_dir=.
echo "$PWD"

CUDA_VISIBLE_DEVICES=0 "$UAVON_PYTHON" -u "$root_dir/src/eval_cliph.py" \
    --maxActions 150 \
    --eval_save_path "$root_dir/CLIP_logs/scene" \
    --dataset_path your/dataset/path \
    --is_fixed true \
    --gpu_id 0 \
    --batchSize 1 \
    --simulator_tool_port 30000
