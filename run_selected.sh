#!/usr/bin/env bash
# =====================================================================================
#  Results at the validation-selected configurations (main tables and figures).
#
#  Every model receives the same search budget (an 18-point grid, search seeds 0-2).
#  The configuration of each model is selected on the 2019 validation year only
#  (analysis/20_hpsearch_select.py never opens a test file); the selected configuration
#  is then trained with seeds 0-9 and scored on the 2020 test year.
#
#  Run after  STAGE1=1 bash run_revision.sh , which builds the bundles, the
#  persistence / climatology rows and the matrix under the unified configuration.
#
#     outputs/hpsearch/runs/              search and final runs  <model>__<config>__s<seed>
#     outputs/hpsearch/selection.json     selected configuration of every model
#     outputs/hpsearch/final_mthab/       proposed model at its selected configuration,
#                                         with saved state and permutation importance
#     outputs/hpsearch/ablation_tuned/    component analysis at the selected configuration
#     outputs/tuned/                      the selected matrix under the run names of the
#                                         reference matrix (links) and its analysis
#
#     bash run_selected.sh                # resumable: a run with a metrics.json is skipped
#     EXTRA=1 bash run_selected.sh        # also run_selected_extra.sh (augmented inputs, refit)
# =====================================================================================
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
WORKERS=${WORKERS:-6}; SEL="outputs/hpsearch/selection.json"; T="outputs/tuned"

echo "== 1 search: 12 models x 18 configurations x seeds 0-2   ($(date '+%F %T'))"
python -m src.run_hpsearch --phase search --workers "$WORKERS"

echo "== 2 selection on the 2019 validation year"
python analysis/20_hpsearch_select.py

echo "== 3 selected configurations, seeds 0-9   ($(date '+%F %T'))"
python -m src.run_hpsearch --phase final --workers "$WORKERS"

echo "== 4 proposed model at its selected configuration (state + permutation importance)"
read -r CID FLAGS < <(python - "$SEL" <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))["mthab"]
print(s["config_id"], " ".join(f"--{k} {v:g}" for k, v in s["config"].items()))
PY
)
F="outputs/hpsearch/final_mthab/runs"; mkdir -p "$F"
for s in $(seq 0 9); do
  [ -f "$F/mthab__${CID}__s$s/metrics.json" ] && continue
  python -m src.train --bundle outputs/bundle_main.npz --outdir "$F" --tag "mthab__${CID}__s$s" \
         --seed "$s" --device cuda:0 --epochs 60 --patience 15 --batch_size 256 \
         --channels 32,64,128 --select_metric auprc --station_emb 8 --save_val_preds \
         --model mthab --reg_loss mse --cls_loss bce --save_state $FLAGS --perm_importance 5 \
         > "outputs/hpsearch/final_mthab/log_s$s.txt" 2>&1
done

echo "== 5 component analysis and single-task controls at the selected configuration"
python -m src.run_ablation_tuned --workers "${ABL_WORKERS:-12}"

echo "== 6 selected matrix under the run names of the reference matrix"
python -m src.link_selected

echo "== 7 post-hoc analysis   ($(date '+%F %T'))"
export MTHAB_OUT="$T" MTHAB_FINAL_DIR="$T/run_standard/runs" MTHAB_FINAL_FMT='A_mthab_mse_s{}' \
       MTHAB_BUNDLE=outputs/bundle_main.npz MTHAB_ANALYSIS_OUT="$T/analysis"
mkdir -p "$T/analysis" "$T/figs"
for s in 01_reanchor_eventadj.py 02_persistence_fullyear_events.py 03_onset_station_dataflow.py \
         04_figures_table6.py 05_threshold_rules.py 06_interpretation.py 07_multitask_vs_single.py \
         08_validation_selection.py 09_significance.py 10_manuscript_tables.py \
         15_lead_time_comparison.py; do
  echo "--- $s" | tee -a "$T/analysis/log.txt"
  python "analysis/$s" 2>&1 | tee -a "$T/analysis/log.txt" || echo "!! $s failed" | tee -a "$T/analysis/log.txt"
done
MTHAB_FIG_OUT="$T/figs" python analysis/11_manuscript_figures.py
MTHAB_FIG_OUT="$T/figs" python analysis/16_obs_pred_figure.py

# selected versus unified configuration: main table, pairwise tests, component analysis
export MTHAB_OUT=outputs MTHAB_FINAL_DIR=outputs/run_standard/runs MTHAB_ANALYSIS_OUT=outputs/analysis
python analysis/21_hpsearch_table.py
python analysis/22_ablation_tuned.py

if [ "${EXTRA:-0}" = "1" ]; then
  bash run_selected_extra.sh
fi
echo "== selected configurations: done   ($(date '+%F %T'))"
