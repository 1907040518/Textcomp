#!/usr/bin/env bash
set -euo pipefail

if [ $# -lt 2 ]; then
  echo "Usage: bash scripts/run_test.sh <config.yaml> <checkpoint.pt> [test_list] [prediction_output]"
  echo "Example: bash scripts/run_test.sh configs/sthv2/sthv2_pre_fix_B16.yaml checkpoints/model_best.pt lists/sthv2/val_rgb.txt outputs/predictions.txt"
  exit 1
fi

config=$1
weights=$2
test_list=${3:-}
prediction_output=${4:-outputs/predictions.txt}

nproc=${NPROC_PER_NODE:-2}
master_port=${MASTER_PORT:-12023}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}

args=(
  test_comp_CoAPT.py
  --config "${config}"
  --weights "${weights}"
  --save_predictions "${prediction_output}"
)

if [ -n "${test_list}" ]; then
  args+=(--test-list "${test_list}")
fi

mkdir -p "$(dirname "${prediction_output}")"
torchrun --nproc_per_node="${nproc}" --master_port="${master_port}" "${args[@]}"
