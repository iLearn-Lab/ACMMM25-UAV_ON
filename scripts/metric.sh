cd "$(dirname "$0")/.."
root_dir=.
workspace_dir=..
echo $PWD

python -u $root_dir/utils/classify_metric.py \
    --base_root $workspace_dir/CLIP_logs
