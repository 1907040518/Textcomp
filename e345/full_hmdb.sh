#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${RUN:?use a distinct full-training directory}"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1,2}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
mkdir -p "$RUN/hmdb51"
exec 9>"$RUN/full.lock"
flock -n 9 || exit 2
d="$RUN/hmdb51"
test ! -e "$d/dev.txt" && test ! -e "$d/cal.txt" || exit 3
mem=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.used --format=csv,noheader,nounits)
echo "$mem" | awk '$1>1000 {busy=1} END {exit (busy || NR!=2)}'
git rev-parse HEAD > "$RUN/revision.txt"
git diff HEAD -- datasets/video3.py e345 > "$RUN/code.diff"
python -m pip freeze > "$RUN/env.txt"
python -c 'import torch,coviar;print(torch.__version__,torch.version.cuda,coviar.__file__)' >> "$RUN/env.txt"
nvidia-smi > "$RUN/gpu.txt"
sha256sum lists/hmdb51/*split_1.txt attributes/hmdb51_attributes.json "$(python -c 'import json,os;print(os.path.expanduser(json.load(open("e345/config.json"))["clip"]))')" > "$RUN/inputs.sha256"
if [[ ! -e "$d/trained" ]]; then
    torchrun --standalone --nproc_per_node=2 -m e345.train hmdb51 --full-train 2>&1 | tee -a "$d/train.log"
    touch "$d/trained"
fi
python -m e345.analysis "$d"
export SUITE=E5 TIMING_REPEATS=3 TIMING_CORES=64,65
torchrun --standalone --nproc_per_node=2 -m e345.benchmark "$d"
echo "Full HMDB51 complete"
