#!/usr/bin/env bash
# =====================================================================================
#  MT-HAB-G3D  -  training runs of the manuscript experiment
#
#     bash run_experiment.sh                 # cuda, 10 seeds
#     bash run_experiment.sh cpu 10          # CPU only
#
#  Arguments:  $1 device  cuda | cpu   (default cuda)
#              $2 seeds   integer      (default 10)
#
#  Steps (step 3 trains every run anew, as --force all states; steps 1 and 4 keep finished work):
#     1  bundle_ffill.npz   27 input series (9 variables x the station and its 2 nearest
#                           stations), forward fill + mask channel, log(1+y) target,
#                           10-day window, 2-NN variable graph
#     2  self-check         short test of the data, the models and determinism
#     3  comparison runs    12 learned models x seeds + climatology, on bundle_ffill.npz
#                           -> outputs/run_standard/{runs, results.csv, results_ext.csv}
#     4  component runs     MT-HAB-G3D on four further bundles x seeds
#                           -> outputs/ablation/{runs, ablation_results.csv, ablation_summary.csv}
#                           The run named no_station_graph (nine-node bundle
#                           bundle_ab_k2_s0_l1_T10.npz) is the proposed model of the manuscript;
#                           A_mthab_mse from step 3 is its 27-node variant.
#
#  Input: outputs/daily_station_day.csv (or .parquet), or the raw monitoring files in data/raw.
#  Worker counts are detected automatically; set GPU_WORKERS / CPU_WORKERS / AB_WORKERS to fix them.
#  SUMMARY=1 also writes the run-level reports of src.report, src.tables_pdf, src.figures_paper,
#  src.figures_journal, src.robust_summary and src.fig_reliability.
# =====================================================================================
set -euo pipefail
cd "$(dirname "$0")"

# cuBLAS determinism: must be set before torch creates the CUDA context
export CUBLAS_WORKSPACE_CONFIG=:4096:8

DEVICE="${1:-cuda}"
SEEDS="${2:-10}"
RDIR=outputs/run_standard
mkdir -p outputs "$RDIR"

echo "== step 1: bundle"
if [ ! -f outputs/bundle_ffill.npz ]; then
  if [ ! -f outputs/daily_station_day.csv ]; then
    if [ -f outputs/daily_station_day.parquet ]; then
      python -c "import pandas as pd; pd.read_parquet('outputs/daily_station_day.parquet').to_csv('outputs/daily_station_day.csv', index=False)"
    else
      [ -d data/raw ] || { echo "ERROR: neither outputs/daily_station_day.csv nor data/raw found"; exit 1; }
      python -m src.data.build_daily --raw_dir data/raw \
             --out outputs/daily_station_day.parquet --also_csv
    fi
  fi
  python -m src.data.dataset --daily outputs/daily_station_day.csv --out outputs/bundle_ffill.npz \
         --impute ffill --mask_channel --knn 2 --station_knn 2 --log_target --T 10
  echo "KNN=2 STATION_KNN=2 LOG_TARGET=1 WINDOW=10" > outputs/bundle_ffill.cfg
fi

echo "== step 2: self-check"
if [ "${SKIP_SELFCHECK:-0}" != "1" ]; then
  python -m src.selfcheck --device "$DEVICE" --quick
fi

echo "== step 3: comparison runs"
if [ "$DEVICE" = "cpu" ]; then GW=0; else GW="${GPU_WORKERS:--1}"; fi
python -m src.run_parallel --single_bundle --force all \
       --seeds "$SEEDS" --epochs 60 --patience 15 \
       --gpu_workers "$GW" --cpu_workers "${CPU_WORKERS:--1}" \
       --station_emb 8 \
       --outdir "$RDIR/runs" \
       --results "$RDIR/results.csv" --results_ext "$RDIR/results_ext.csv"

echo "== step 4: component runs (27-node rows reused from step 3)"
python -m src.run_ablation --device "$DEVICE" --seeds "$SEEDS" \
       --workers "${AB_WORKERS:-2}" --reuse_main "$RDIR/runs" \
       --outdir outputs/ablation/runs --out outputs/ablation

if [ "${SUMMARY:-0}" = "1" ]; then
  echo "== run-level reports"
  python -m src.report          --results "$RDIR/results.csv" --results_ext "$RDIR/results_ext.csv" \
                                --runs "$RDIR/runs" --out "$RDIR/report"
  python -m src.tables_pdf      --results "$RDIR/results.csv" --results_ext "$RDIR/results_ext.csv" \
                                --out "$RDIR/tables"
  python -m src.figures_paper   --results "$RDIR/results.csv" --results_ext "$RDIR/results_ext.csv" \
                                --runs "$RDIR/runs" --out "$RDIR/figures" --all_horizons
  python -m src.figures_journal --results "$RDIR/results.csv" --results_ext "$RDIR/results_ext.csv" \
                                --out "$RDIR/journal"
  python -m src.robust_summary  --results "$RDIR/results.csv" "$RDIR/results_ext.csv" --out "$RDIR/robust"
  python -m src.fig_reliability --results "$RDIR/results.csv" "$RDIR/results_ext.csv" --out "$RDIR/robust"
fi

echo "done -> $RDIR, outputs/ablation   (next: bash run_single_task.sh, bash run_clip_check.sh, then analysis/01..09)"
