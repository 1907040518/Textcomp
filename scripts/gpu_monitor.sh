#!/usr/bin/env bash
set -euo pipefail

# Optional helper: wait until enough GPUs are idle, then start a training command.
# This script writes logs to outputs/gpu_monitor.log by default; outputs/ is ignored by Git.
# Example:
#   COMMAND="bash scripts/run_train_23.sh configs/sthv2/sthv2_pre_fix_B16.yaml" bash scripts/gpu_monitor.sh

required_gpus=${REQUIRED_GPUS:-1}
mem_threshold_mb=${MEM_THRESHOLD_MB:-1000}
sleep_seconds=${SLEEP_SECONDS:-300}
log_file=${LOG_FILE:-outputs/gpu_monitor.log}
command_to_run=${COMMAND:-}

if [ -z "${command_to_run}" ]; then
  echo "Please set COMMAND, e.g.: COMMAND='bash scripts/run_train_23.sh configs/sthv2/sthv2_pre_fix_B16.yaml' bash scripts/gpu_monitor.sh"
  exit 1
fi

mkdir -p "$(dirname "${log_file}")"

while true; do
  mapfile -t used_mem < <(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  available=()

  for idx in "${!used_mem[@]}"; do
    mem=${used_mem[$idx]// /}
    echo "GPU ${idx} memory used: ${mem} MB"
    if [ "${mem}" -lt "${mem_threshold_mb}" ]; then
      available+=("${idx}")
    fi
  done

  echo "Available GPUs: ${#available[@]} (${available[*]:-none})"

  if [ "${#available[@]}" -ge "${required_gpus}" ]; then
    echo "Starting command: ${command_to_run}"
    nohup bash -lc "${command_to_run}" >> "${log_file}" 2>&1 &
    echo "Started. Log: ${log_file}"
    exit 0
  fi

  sleep "${sleep_seconds}"
done
