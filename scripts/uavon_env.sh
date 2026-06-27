#!/usr/bin/env bash
# Source this file before launching UAV-ON experiments, or pass it to
# scripts/run_all_baselines.py with --env_file.
#
# Keep real secrets out of git. You can either edit this local working copy,
# or copy it to an ignored file such as .env.uavon.local and pass that path.
#
# Usage:
#   source scripts/uavon_env.sh
#   python scripts/run_all_baselines.py --env_file scripts/uavon_env.sh ...

# Python environment used for the current cluster setup.
# Run `uv sync` from the repository root before sourcing this file.
if [ -z "${UAVON_REPO_ROOT:-}" ]; then
  UAVON_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi
export UAVON_REPO_ROOT
export UAVON_PYTHON="${UAVON_PYTHON:-$UAVON_REPO_ROOT/.venv/bin/python}"

# Dataset and environment roots discovered on this cluster.
export UAVON_DATASET_PATH="${UAVON_DATASET_PATH:-/villa/li-hc23-srt/code/UAV/DATASET/SeenThings_test.json}"
export UAVON_ROOT_PATH="${UAVON_ROOT_PATH:-/villa/li-hc23-srt/code/UAV}"

# Baseline launch defaults.
export UAVON_SERVER_PORT_START="${UAVON_SERVER_PORT_START:-42000}"
export UAVON_MAX_ACTIONS="${UAVON_MAX_ACTIONS:-150}"
export UAVON_BATCH_SIZE="${UAVON_BATCH_SIZE:-1}"

# Unreal's -GraphicsAdapter numbering can differ from CUDA/gpustat GPU IDs.
# If they differ, either set a global offset or explicit map entries.
# Example for observed cluster44 behavior: CUDA/gpustat GPU 5 may need Unreal adapter 6.
export UAVON_GRAPHICS_ADAPTER_OFFSET="${UAVON_GRAPHICS_ADAPTER_OFFSET:-0}"
# Format: "CUDA_GPU:UNREAL_ADAPTER CUDA_GPU:UNREAL_ADAPTER", e.g. "5:6 2:3".
export UAVON_GRAPHICS_ADAPTER_MAP="${UAVON_GRAPHICS_ADAPTER_MAP:-}"

# OpenAI-compatible action model settings for AOA-F/AOA-V.
# Required for src/model_wrapper/ON_Air_2.py.
export OPENAI_API_KEY="${OPENAI_API_KEY:-}"
# Optional, only needed when using an OpenAI-compatible proxy.
export OPENAI_BASE_URL="${OPENAI_BASE_URL:-}"

# DashScope/Qwen caption model settings for AOA-F/AOA-V.
# Required for src/model_wrapper/Qwen_api_captions.py.
export DASHSCOPE_API_KEY="${DASHSCOPE_API_KEY:-}"
# Optional model override. Native DashScope and OpenAI-compatible mode both use this.
export DASHSCOPE_MODEL="${DASHSCOPE_MODEL:-qwen-vl-max}"
# Optional native/original DashScope HTTP endpoint. Do NOT put an OpenAI-compatible
# /compatible-mode/v1 URL here.
export DASHSCOPE_BASE_URL="${DASHSCOPE_BASE_URL:-}"
# Optional DashScope OpenAI-compatible endpoint, e.g.
# https://token-plan.cn-beijing.maas.aliyuncs.com/compatible-mode/v1
# If this is set, the caption code uses OpenAI-compatible chat completions.
export DASHSCOPE_COMPATIBLE_BASE_URL="${DASHSCOPE_COMPATIBLE_BASE_URL:-}"
# Some setups use DASH_SCOPE_* names; keep them synchronized if only one spelling is set.
if [ -z "${DASH_SCOPE_API_KEY:-}" ] && [ -n "${DASHSCOPE_API_KEY:-}" ]; then
  export DASH_SCOPE_API_KEY="$DASHSCOPE_API_KEY"
else
  export DASH_SCOPE_API_KEY="${DASH_SCOPE_API_KEY:-}"
fi
if [ -z "${DASH_SCOPE_BASE_URL:-}" ] && [ -n "${DASHSCOPE_BASE_URL:-}" ]; then
  export DASH_SCOPE_BASE_URL="$DASHSCOPE_BASE_URL"
else
  export DASH_SCOPE_BASE_URL="${DASH_SCOPE_BASE_URL:-}"
fi
if [ -z "${DASH_SCOPE_COMPATIBLE_BASE_URL:-}" ] && [ -n "${DASHSCOPE_COMPATIBLE_BASE_URL:-}" ]; then
  export DASH_SCOPE_COMPATIBLE_BASE_URL="$DASHSCOPE_COMPATIBLE_BASE_URL"
else
  export DASH_SCOPE_COMPATIBLE_BASE_URL="${DASH_SCOPE_COMPATIBLE_BASE_URL:-}"
fi
# Keep false for valid evaluations. If true, caption API failures are replaced
# with fallback text instead of halting, which invalidates strict AOA results.
export UAVON_ALLOW_CAPTION_FALLBACK="${UAVON_ALLOW_CAPTION_FALLBACK:-false}"

# CLIP-H does not need OpenAI/DashScope credentials, but it uses Hugging Face.
# Set these only if your cluster needs custom cache/proxy settings.
export HF_HOME="${HF_HOME:-}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-}"

# Convenience aliases for manual runs.
export UAVON_CLIPH_CMD="$UAVON_PYTHON /villa/sbx24-srt/UAV_ON/scripts/run_all_baselines.py --env_file /villa/sbx24-srt/UAV_ON/scripts/uavon_env.sh --baselines clip_h"
export UAVON_AOA_CMD="$UAVON_PYTHON /villa/sbx24-srt/UAV_ON/scripts/run_all_baselines.py --env_file /villa/sbx24-srt/UAV_ON/scripts/uavon_env.sh --baselines aoa_fixed aoa_variable"
