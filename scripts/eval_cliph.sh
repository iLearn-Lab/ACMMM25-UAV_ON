cd "$(dirname "$0")/.."
root_dir=.
workspace_dir=..
echo $PWD

CUDA_VISIBLE_DEVICES=0 python -u $root_dir/src/eval_cliph.py \
    --maxActions 150 \
    --eval_save_path $workspace_dir/CLIP_logs/DownTown \
    --dataset_path $workspace_dir/DATASET/UAV-ON-data/valset/DownTown.json  \
    --is_fixed  true\
    --gpu_id 0 \
    --batchSize 1 \
    --simulator_tool_port 30000


