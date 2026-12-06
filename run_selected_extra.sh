#!/usr/bin/env bash
# =====================================================================================
#  Additional experiments at the validation-selected configurations:
#  the augmented-input comparison matrices (run_stage2.sh) and the refit experiment
#  (run_refit.sh), with every trained row at the configuration of its model in
#  outputs/hpsearch/selection.json (src.run_parallel --selection).  Nothing is selected
#  here.  Run after run_selected.sh (needs outputs/tuned and the stage-1 bundles).
#
#     outputs/tuned/stage2_<feats>/   full matrix on each augmented input
#     outputs/tuned/refit/{fixed,refit}   fixed-budget control and train+validation refit
#
#     bash run_selected_extra.sh              # FEATS="doy" restricts the augmented inputs
# =====================================================================================
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
SEEDS=${SEEDS:-10}; GPU_WORKERS=${GPU_WORKERS:-12}
SEL="outputs/hpsearch/selection.json"; T="outputs/tuned"
COMMON=(--seeds $SEEDS --epochs 60 --patience 15 --station_emb 8 --cpu_workers 0 --selection "$SEL")

matrix () {   # outdir-tree, then extra arguments; gradient-boosted trees first (CPU-bound)
  local D="$1"; shift
  python -m src.run_parallel "${COMMON[@]}" --gpu_workers 4 --only histgb \
         --outdir "$D/run_standard/runs" --results "$D/run_standard/results_histgb.csv" \
         --results_ext "$D/run_standard/results_ext_histgb.csv" "$@"
  python -m src.run_parallel "${COMMON[@]}" --gpu_workers "$GPU_WORKERS" \
         --outdir "$D/run_standard/runs" --results "$D/run_standard/results.csv" \
         --results_ext "$D/run_standard/results_ext.csv" "$@"
}

posthoc () {  # tree, bundle, analysis scripts
  local D="$1" B="$2"; shift 2
  export MTHAB_OUT="$D" MTHAB_FINAL_DIR="$D/run_standard/runs" MTHAB_FINAL_FMT='A_mthab_mse_s{}' \
         MTHAB_BUNDLE="$B" MTHAB_ANALYSIS_OUT="$D/analysis"
  for s in "$@"; do
    echo "--- $s" | tee -a "$D/analysis/log.txt"
    python "analysis/$s" 2>&1 | tee -a "$D/analysis/log.txt" || echo "!! $s failed" | tee -a "$D/analysis/log.txt"
  done
}

# ---- augmented-input comparison matrices -------------------------------------------
for f in ${FEATS:-doy rthist doy-rthist}; do
  B="outputs/bundle_ab_k2_s0_l1_T10_qc_f${f}.npz"; D="$T/stage2_${f}"
  [ -f "$B" ] || { echo "missing bundle $B"; exit 1; }
  mkdir -p "$D/run_standard" "$D/analysis"
  [ -e "$D/daily_station_day.csv" ] || ln -s ../daily_station_day.csv "$D/daily_station_day.csv"
  [ -e "$D/ablation" ] || ln -s ../ablation "$D/ablation"
  echo "== [selected:$f] full matrix on $B   ($(date '+%F %T'))"
  matrix "$D" --bundle "$B"
  echo "== [selected:$f] post-hoc analysis   ($(date '+%F %T'))"
  posthoc "$D" "$B" 01_reanchor_eventadj.py 02_persistence_fullyear_events.py \
          03_onset_station_dataflow.py 04_figures_table6.py 05_threshold_rules.py \
          06_interpretation.py 07_multitask_vs_single.py 09_significance.py
  python -m src.robust_summary --results "$D/run_standard/results.csv" --out "$D/run_standard/robust" || true
  echo "== [selected:$f] done   ($(date '+%F %T'))"
done

# ---- refit experiment --------------------------------------------------------------
REF="$T/run_standard/runs"; B="outputs/bundle_main.npz"; R="$T/refit"
for V in fixed refit; do
  D="$R/$V"
  mkdir -p "$D/run_standard" "$D/analysis"
  [ -e "$D/daily_station_day.csv" ] || ln -s ../../daily_station_day.csv "$D/daily_station_day.csv"
  [ -e "$D/ablation" ] || ln -s ../../ablation "$D/ablation"
  EXTRA=(--single_bundle --epochs_from "$REF")
  [ "$V" = refit ] && EXTRA+=(--refit --thr_from "$R/fixed/run_standard/runs")
  echo "== [selected:refit:$V] matrix   ($(date '+%F %T'))"
  matrix "$D" "${EXTRA[@]}"
done
for V in fixed refit; do
  echo "== [selected:refit:$V] post-hoc analysis   ($(date '+%F %T'))"
  posthoc "$R/$V" "$B" 01_reanchor_eventadj.py 02_persistence_fullyear_events.py \
          03_onset_station_dataflow.py 07_multitask_vs_single.py 09_significance.py
done
export MTHAB_OUT="$T" MTHAB_FINAL_DIR="$T/run_standard/runs" MTHAB_BUNDLE="$B" MTHAB_ANALYSIS_OUT="$T/analysis"
MTHAB_REFIT_ROOT="$R" MTHAB_REFIT_REF="$T" python analysis/14_refit_compare.py 2>&1 | tee "$R/refit_compare.txt" \
  || echo "!! 14_refit_compare failed"
echo "== [selected] all done   ($(date '+%F %T'))"
