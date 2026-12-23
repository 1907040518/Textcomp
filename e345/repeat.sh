#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${RUN:?set RUN}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
export TIMING_REPEATS=3 OMP_NUM_THREADS=1
exec 8>"$RUN/repeat.lock"
flock -n 8 || exit 2
run_pair(){
    export CUDA_VISIBLE_DEVICES="$1" SUITE="$2"
    local dir="$RUN/$3"
    if [[ $2 == E5 ]]; then export TIMING_CORES=66,67; else export TIMING_CORES=64,65; fi
    while true; do
        mem=$(nvidia-smi -i "$1" --query-gpu=memory.used --format=csv,noheader,nounits)
        if echo "$mem" | awk '$1>1000 {busy=1} END {exit (busy || NR!=2)}'; then break; fi
        sleep 30
    done
    echo "Starting $2 $3 GPUs $1"
    torchrun --standalone --nproc_per_node=2 -m e345.benchmark "$dir"
    echo "Completed $2 $3"
}
for d in hmdb51 ucf101; do
    until grep -q "$d benchmarks complete" "$RUN/parallel.log" && { [[ "$d" == hmdb51 ]] || grep -q 'Queue complete' "$RUN/queue2.log"; }; do
        sleep 30
    done
    run_pair 1,2 E34 "$d" > "$RUN/$d/repeat34.log" 2>&1 &
    p=$!
    run_pair 4,5 E5 "$d" > "$RUN/$d/repeat5.log" 2>&1 &
    q=$!
    wait "$p"
    wait "$q"
    echo "$d benchmarks complete"
done
echo "Benchmarks complete"
