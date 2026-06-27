#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
root_dir=.
base_root=${1:-$root_dir/logs}
python_bin=${PYTHON:-python3}

echo "$PWD"
"$python_bin" -u "$root_dir/utils/classify_metric.py" --base_root "$base_root"
