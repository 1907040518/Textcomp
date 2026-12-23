#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${RUN:?set RUN to a dedicated experiment directory}"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-6,7}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
mkdir -p "$RUN"
exec 9>"$RUN/queue.lock"
flock -n 9 || exit 2
git rev-parse HEAD > "$RUN/revision.txt"
git diff HEAD -- datasets/video3.py e345 > "$RUN/code.diff"
python -m pip freeze > "$RUN/env.txt"
python -c 'import torch,coviar;print(torch.__version__,torch.version.cuda,coviar.__file__)' >> "$RUN/env.txt"
nvidia-smi > "$RUN/gpu.txt"
sha256sum lists/{hmdb51,ucf101}/*split_1.txt attributes/{hmdb51,ucf101}_attributes.json "$(python -c 'import json,os;print(os.path.expanduser(json.load(open("e345/config.json"))["clip"]))')" > "$RUN/inputs.sha256"
for d in hmdb51 ucf101; do
    mkdir -p "$RUN/$d"
    if [[ ! -e "$RUN/$d/trained" ]]; then
        while nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>1000 {busy=1} END {exit !busy}'; do
            echo "Waiting for GPUs $CUDA_VISIBLE_DEVICES"; sleep 60
        done
        date
        echo "Training $d"
        torchrun --standalone --nproc_per_node=2 -m e345.train "$d" 2>&1 | tee -a "$RUN/$d/train.log"
        touch "$RUN/$d/trained"
    fi
    python -m e345.analysis "$RUN/$d"
done
date
echo "Queue complete"
