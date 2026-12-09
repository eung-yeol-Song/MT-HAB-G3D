#!/usr/bin/env bash
# =====================================================================================
#  MT-HAB-G3D  -  single-task controls (classification only, regression only)
#
#     bash run_single_task.sh          # 10 seeds each, CPU, 3 threads per run
#
#  Same network, nine-node bundle and training options as the proposed model; only one
#  head is trained (--task cls | reg).  Run after run_experiment.sh, which builds
#  outputs/bundle_ab_k2_s0_l1_T10.npz.   JOBS sets the number of parallel runs (default 20).
#  Output: outputs/single_task/runs/{cls_only,reg_only}_s0..9
# =====================================================================================
set -euo pipefail
cd "$(dirname "$0")"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
B=outputs/bundle_ab_k2_s0_l1_T10.npz; O=outputs/single_task/runs; L=outputs/single_task/logs
[ -f "$B" ] || { echo "ERROR: $B not found (run run_experiment.sh first)"; exit 1; }
mkdir -p "$O" "$L"
job() {  # tag task seed
  [ -f "$O/$1/metrics.json" ] && return 0
  python -m src.train --bundle $B --outdir $O --tag "$1" --model mthab --reg_loss mse --cls_loss bce \
    --channels 32,64,128 --epochs 60 --patience 15 --batch_size 256 --select_metric auprc \
    --seed "$3" --station_emb 8 --device cpu --threads 3 --task "$2" > "$L/$1.log" 2>&1
}
export -f job; export B O L
for s in 0 1 2 3 4 5 6 7 8 9; do echo "cls_only_s$s cls $s"; echo "reg_only_s$s reg $s"; done \
  | xargs -P "${JOBS:-20}" -L 1 bash -c 'job $0 $1 $2'
echo "done $(ls $O | wc -l) runs"
