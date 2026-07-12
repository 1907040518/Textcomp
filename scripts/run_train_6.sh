#!/usr/bin/env bash
set -euo pipefail

if [ $# -lt 1 ]; then
  echo "Usage: bash scripts/run_train_6.sh <config.yaml> [resume_checkpoint.pt]"
  exit 1
fi

config=$1
resume=${2:-}
now=$(date +"%Y%m%d_%H%M%S")

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
nproc=${NPROC_PER_NODE:-7}
master_port=${MASTER_PORT:-12345}

cmd=(torchrun --nproc_per_node="${nproc}" --master_port="${master_port}" train_comp_CoAPT.py --config "${config}" --log_time "${now}")

if [ -n "${resume}" ]; then
  cmd+=(--resume "${resume}")
fi

"${cmd[@]}"
