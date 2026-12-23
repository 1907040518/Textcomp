#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${RUN:?set RUN}"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-6,7}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
exec 8>"$RUN/post.lock"
flock -n 8 || exit 2
exec 9>"$RUN/queue.lock"
flock 9
for d in hmdb51 ucf101; do
    test -s "$RUN/$d/E5.csv"
    while nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>1000 {busy=1} END {exit !busy}'; do
        sleep 60
    done
    torchrun --standalone --nproc_per_node=2 -m e345.benchmark "$RUN/$d"
done
echo "Benchmarks complete"
