#!/usr/bin/env bash
set -euo pipefail

if [ $# -lt 3 ]; then
  echo "Usage: bash scripts/run_test_visualization.sh <config.yaml> <checkpoint.pt> <video_path> [output_dir] [target_class] [modality]"
  echo "Example: bash scripts/run_test_visualization.sh configs/hmdb51/hmdb_CLIP_fix_B16_0_11_fusion.yaml checkpoints/model_best.pt /path/to/video.mp4 outputs/gradcam all"
  exit 1
fi

config=$1
checkpoint=$2
video_path=$3
output_dir=${4:-outputs/gradcam}
target_class=${5:-}
modality=${6:-all}

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
mkdir -p "${output_dir}"

args=(
  grad_cam.py
  --config "${config}"
  --checkpoint "${checkpoint}"
  --video_path "${video_path}"
  --output_dir "${output_dir}"
  --modality "${modality}"
)

if [ -n "${target_class}" ]; then
  args+=(--target_class "${target_class}")
fi

python "${args[@]}"
