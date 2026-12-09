#!/usr/bin/env bash
# =====================================================================================
#  MT-HAB-G3D  -  input-clipping comparison (Supplementary Table S4)
#
#     bash run_clip_check.sh           # 10 seeds per setting, CPU, 3 threads per run
#
#  The proposed model is trained on the nine-node bundle with and without the clipping
#  of standardized inputs at +-6 station s.d.; every other option is the same.
#     w6    outputs/bundle_ab_k2_s0_l1_T10.npz          clipped (built by run_experiment.sh)
#     none  outputs/bundle_ab_k2_s0_l1_T10_noclip.npz   not clipped (built here)
#  Run after run_experiment.sh.   JOBS sets the number of parallel runs (default 20).
#  Output: outputs/clip_check/runs/{w6,none}_s0..9
# =====================================================================================
set -euo pipefail
cd "$(dirname "$0")"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
B=outputs/bundle_ab_k2_s0_l1_T10.npz; BN=outputs/bundle_ab_k2_s0_l1_T10_noclip.npz
O=outputs/clip_check/runs; L=outputs/clip_check/logs
[ -f "$B" ] || { echo "ERROR: $B not found (run run_experiment.sh first)"; exit 1; }
mkdir -p "$O" "$L"
if [ ! -f "$BN" ]; then   # same settings as $B except the clipping bound
  python - <<'PY'
from src.data.dataset import DataConfig, build
build(DataConfig(daily_path="outputs/daily_station_day.csv", impute="ffill", max_ffill=3, add_mask_channel=True,
                 corr_threshold=0.3, knn_k=2, station_knn=0, log_target=True, T=10,
                 winsor_sigma=1e9)).save("outputs/bundle_ab_k2_s0_l1_T10_noclip.npz")
PY
fi
job() {  # arm seed
  [ "$1" = w6 ] && b=$B || b=$BN
  [ -f "$O/$1_s$2/metrics.json" ] && return 0
  python -m src.train --bundle $b --outdir $O --tag "$1_s$2" --model mthab --reg_loss mse --cls_loss bce \
    --channels 32,64,128 --epochs 60 --patience 15 --batch_size 256 --select_metric auprc \
    --seed "$2" --station_emb 8 --device cpu --threads 3 --task both > "$L/$1_s$2.log" 2>&1
}
export -f job; export B BN O L
for s in 0 1 2 3 4 5 6 7 8 9; do echo "w6 $s"; echo "none $s"; done \
  | xargs -P "${JOBS:-20}" -L 1 bash -c 'job $0 $1'
echo "done $(ls $O | wc -l) runs"
