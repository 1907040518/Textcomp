#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${RUN:?existing split 1 run}"
: "${CUDA_VISIBLE_DEVICES:?six available GPU IDs}"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
exec 9>"$RUN/queue.lock"
flock -w 120 9
d=ucf101
test -s "$RUN/$d/last.pt"
test ! -e "$RUN/$d/trained"
while nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>1000 {busy=1} END {exit !busy}'; do
    echo "Waiting for GPUs $CUDA_VISIBLE_DEVICES"; sleep 15
done
torchrun --standalone --nproc_per_node=6 -m e345.train "$d" 2>&1 | tee -a "$RUN/$d/train.log"
touch "$RUN/$d/trained"
python -m e345.analysis "$RUN/$d"
echo "Queue complete"
exec 9>&-
export CUDA_VISIBLE_DEVICES=6,7
bash e345/post.sh > "$RUN/post6.log" 2>&1
