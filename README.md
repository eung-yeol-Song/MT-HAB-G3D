# MT-HAB-G3D — Multi-Task Spatiotemporal Graph Learning for Coastal Harmful Algal Bloom Forecasting

Code, run manifests and result tables for the manuscript
*Multi-Task Spatiotemporal Graph Learning for Coastal Harmful Algal Bloom Forecasting*
(Song & Oh, submitted to *Ecological Informatics*, ECOINF-D-26-03683).

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24421586.svg)](https://doi.org/10.5281/zenodo.24421586)

**Data:** [`data/daily_station_day.csv`](data/daily_station_day.csv) ([direct download](https://github.com/eung-yeol-Song/MT-HAB-G3D/raw/main/data/daily_station_day.csv), 6.3 MB); columns and sources in [`data/README.md`](data/README.md).

MT-HAB-G3D forecasts two indicators of harmful algal blooms at coastal monitoring stations
from a ten-day window of daily water-quality values: the chlorophyll-a concentration and the
occurrence of a red-tide report, each from one to seven days ahead (D+1 to D+7). The
repository holds the data pipeline, the proposed model, the comparison models, the two
single-task controls, the component analysis, the input-clipping comparison and the scripts
that compute every table and figure of the manuscript from the stored runs.

The experiment uses 19,566 forecasting windows from 17 stations on the Korean coast:
11,562 for training (2015–2018), 4,292 for validation (2019) and 3,712 for testing (2020).

## Contents

```
src/                 data pipeline, models, training and runners
  data/build_daily.py    5-minute station records -> daily station table
  data/dataset.py        daily table -> windowed bundle (forward fill <= 3 days with a mask channel,
                         log(1+y) Chl-a target, variable graph, chronological split)
  models/mthab_g3d.py    proposed model (variable graph, factorised and G3D pathways, two heads)
  models/mtgnn.py, cnn_lstm.py, baselines.py   comparison models
  train.py               one run (model x seed): metrics.json, history.json, preds_test.npz
  run_parallel.py        comparison experiment (121 runs)
  run_ablation.py        component analysis, including the nine-node bundle of the proposed model
  stats_tests.py         bootstrap confidence intervals and paired tests
analysis/            scripts that compute the tables and figures (numpy, pandas, scipy, matplotlib)
  common.py              constants and metric functions
  loaders.py             run tables, loaders of the stored predictions, table conventions
  01_data_numbers.py … 09_clip_compare.py   see "Analysis scripts"
results/             stored result tables and figures (see "Stored results")
run_experiment.sh    bundle, comparison experiment and component analysis
run_single_task.sh   classification-only and regression-only controls
run_clip_check.sh    proposed model trained with and without input clipping
requirements.txt     Python dependencies with lower bounds
requirements-pinned.txt   direct dependencies pinned to the versions used for the manuscript
requirements-lock.txt     complete package set of the experiment environment (pip freeze)
```

## Data

**Download:** [`data/daily_station_day.csv`](data/daily_station_day.csv) (6.3 MB; direct link
<https://github.com/eung-yeol-Song/MT-HAB-G3D/raw/main/data/daily_station_day.csv>)

This daily station table is the input of every experiment: 17 coastal stations, 2015–2020,
eight water-quality variables and the red-tide report history. Columns, sources and station
names are listed in [`data/README.md`](data/README.md). Copy the file
to `outputs/` and the pipeline below builds the bundles and all runs:

```bash
mkdir -p outputs && cp data/daily_station_day.csv outputs/
```

The water-quality observations come from the Marine Water Quality Automatic Monitoring
Network operated by the Korea Marine Environment Management Corporation (KOEM), distributed
through the Marine Environmental Information System (MEIS, <https://meis.go.kr>); the red-tide
reports come from the Red Tide Information System of the National Institute of Fisheries
Science (NIFS,
<https://www.nifs.go.kr/portal/pcon0000040/systA/actionConts.do>).
`src/data/build_daily.py` builds the daily table from the 5-minute station files when these
are placed in `data/raw/`.

## Installation

```bash
python -m venv .venv && source .venv/bin/activate      # Python >= 3.10
pip install -r requirements-lock.txt     # exact environment of the manuscript (torch 2.13.0, CUDA 13.0 build)
# or: pip install -r requirements-pinned.txt   (direct dependencies only)
# or: install the PyTorch build for your CUDA version, then  pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Versions used for the manuscript: Python 3.10.12, PyTorch 2.13.0 (CUDA 13.0),
scikit-learn 1.7.2, NumPy 2.2.6, pandas 2.3.3, SciPy 1.15.3, Matplotlib 3.10.9,
one NVIDIA RTX 4090.

## Running the experiment

```bash
bash run_experiment.sh            # bundle, comparison experiment, component analysis
bash run_single_task.sh           # single-task controls (CPU)
bash run_clip_check.sh            # input-clipping comparison (CPU)
for s in analysis/0[1-9]_*.py; do python "$s"; done      # tables and figures
```

`run_experiment.sh [device] [seeds]` (defaults `cuda`, `10`) performs, in order:

1. **Bundle** – `src.data.dataset` writes `outputs/bundle_ffill.npz`: forward fill of at most
   three days with a missingness mask channel, log(1+y) Chl-a target, ten-day windows, a
   correlation-based 2-nearest-neighbour variable graph, and the series of the two nearest
   stations appended to the nine series of the target station (27 input series).
2. **Self-check** – `src.selfcheck --quick` (skipped with `SKIP_SELFCHECK=1`).
3. **Comparison experiment** – `src.run_parallel`: eleven trained comparison models and the
   27-series variant of MT-HAB-G3D with seeds 0–9, and the day-of-year climatology
   (121 runs, `outputs/run_standard/runs`). Persistence is computed from the bundle by the
   analysis loaders.
4. **Component analysis** – `src.run_ablation` builds one bundle per configuration and trains
   MT-HAB-G3D with seeds 0–9 (`outputs/ablation/runs`). The run `no_station_graph` uses the
   nine series of the target station only (`outputs/bundle_ab_k2_s0_l1_T10.npz`) and **is the
   proposed model of the manuscript**; `A_mthab_mse` of step 3 is its variant with the series
   of neighbouring stations (row "spatial extension").

`run_single_task.sh` trains the classification-only and the regression-only control on the
nine-node bundle with seeds 0–9 (`outputs/single_task/runs`); it runs after
`run_experiment.sh`, which writes that bundle.

`run_clip_check.sh` trains MT-HAB-G3D on the nine-node bundle with the standardized inputs
clipped at ±6 station standard deviations (`w6`, the setting of the proposed model) and without
the clipping (`none`, bundle `outputs/bundle_ab_k2_s0_l1_T10_noclip.npz`, built by the script),
with seeds 0–9 on CPU (`outputs/clip_check/runs`).

### Settings of each model

| run name | model | input series | loss (Chl-a / red tide) | learning rate | dropout | parameters |
|---|---|---|---|---|---|---|
| `no_station_graph` | MT-HAB-G3D (proposed) | 9 | MSE / BCE | 1e-3 | 0.1 | 443,380 |
| `cls_only` | MT-HAB-G3D, classification only | 9 | – / BCE | 1e-3 | 0.1 | 443,380 |
| `reg_only` | MT-HAB-G3D, regression only | 9 | MSE / – | 1e-3 | 0.1 | 443,380 |
| `w6` | MT-HAB-G3D, inputs clipped at ±6 s.d. (clipping comparison) | 9 | MSE / BCE | 1e-3 | 0.1 | 443,380 |
| `none` | MT-HAB-G3D, inputs not clipped (clipping comparison) | 9 | MSE / BCE | 1e-3 | 0.1 | 443,380 |
| `A_mthab_mse` | MT-HAB-G3D with spatial extension | 27 | MSE / BCE | 1e-3 | 0.1 | 461,812 |
| `A_histgb` | gradient-boosted trees | 27 | squared error / log loss | 0.05, 300 iterations | – | – |
| `A_mlp` | MLP | 27 | Huber / BCE | 1e-3 | 0.1 | 397,206 |
| `A_lstm` | LSTM | 27 | MSE / BCE | 1e-3 | 0.1 | 371,862 |
| `A_gru` | GRU | 27 | MSE / BCE | 1e-3 | 0.1 | 287,638 |
| `A_cnn_lstm` | CNN-LSTM | 27 | MSE / BCE | 1e-3 | 0.1 | 1,125,750 |
| `A_tcn` | dilated TCN | 27 | MSE / BCE | 1e-3 | 0.1 | 238,102 |
| `A_transformer` | Transformer | 27 | MSE / BCE | 1e-3 | 0.1 | 335,894 |
| `A_stgcn` | ST-GCN | 27 | MSE / BCE | 1e-3 | 0.1 | 105,878 |
| `G_mtgnn` | MTGNN | 27 | Huber / focal, positive oversampling | 1e-3 | 0.1 | 83,126 |
| `G_am_mtgnn` | AM-MTGNN | 27 | Huber / focal, positive oversampling | 1e-3 | 0.1 | 112,859 |
| `G_mtgnn_nograph` | MTGNN without graph | 27 | Huber / focal, positive oversampling | 1e-3 | 0.1 | 83,126 |
| `A_climatology` | day-of-year climatology | – | – | – | – | – |

The options stored with the runs of each model (batch size, weight decay, gradient clipping,
epoch limit, patience, loss weight, device and the rest) are listed model by model in
`results/analysis/stored_run_configs.csv`, and the epoch of the selected checkpoint of every
run in `results/analysis/convergence_epochs.csv`.

## Analysis scripts

The scripts run from the repository root and read the runs written by the three run scripts.

| script | output |
|---|---|
| `01_data_numbers.py` | data description: summary statistics, completeness, split counts (Table 1, Section 2) |
| `02_manuscript_numbers.py` | Tables 4–11 and the numbers quoted in the text |
| `03_figures.py` | Figs. 3–6 and Supplementary Fig. S3 (runs after `02`, whose tests it reads) |
| `04_events_stations.py` | event-level, onset and per-station results (Supplementary Tables S1, S2) |
| `05_station_figures.py` | one observed-versus-predicted figure per station and `station_summary.csv` (Supplementary Fig. S1) |
| `06_convergence.py` | stored run options and convergence epochs (Table 3) |
| `07_single_task.py` | multi-task model against its single-task controls (Fig. 7, Supplementary Fig. S2, Supplementary Table S3) |
| `08_variable_graph.py` | variable graph of the nine input nodes (Supplementary Fig. S3) |
| `09_clip_compare.py` | MT-HAB-G3D with and without input clipping (Section 4.6.4, Supplementary Table S4) |

| environment variable | meaning | default |
|---|---|---|
| `MTHAB_OUTPUTS` | folder with the runs, the bundles and the daily table | `outputs` |
| `MTHAB_ANALYSIS_OUT` | folder for tables and text files | `outputs/analysis` |
| `MTHAB_FIG_OUT` | folder for figures | `outputs/figures` (station figures: `outputs/figures/stations`) |

`04_events_stations.py` also writes `events_2020.csv`, the list of the red-tide events of the
test year; it is derived from the monitoring data and is not stored in `results/`.

## Stored results

**`results/runs/`** – `results.csv`: the 121 runs of the comparison experiment (model, seed,
parameters, runtime, every metric per lead time); `run_manifest.json`: command line and
environment of that experiment.

**`results/ablation/`** – `ablation_results.csv`, `ablation_summary.csv`, `run_manifest.json`:
the five configurations of the component analysis with ten seeds each, as written by
`src.run_ablation`.

**`results/analysis/`**

| file | manuscript |
|---|---|
| `table1_summary_stats.csv`, `data_numbers.txt` | Table 1 and the numbers of Section 2 |
| `stored_run_configs.csv`, `convergence_epochs.csv`, `convergence_summary.csv` | Table 3 |
| `main_table_median.csv`, `main_table_sd.csv` | Table 4 |
| `operating_by_lead.csv` | Table 5 |
| `lead_medians_all_models.csv`, `per_lead_wilcoxon.csv` | Tables 6 and 7, Fig. 3 |
| `pairwise_wilcoxon.csv` | Table 8, Fig. 5 |
| `pairwise_persistence.csv` | persistence row of Fig. 5 |
| `reliability.csv` | Table 10 |
| `manuscript_numbers.txt` | Tables 4–11 in full, including the confidence intervals of Table 9 and the component analysis of Table 11 |
| `obs_pred_figure_numbers.txt` | numbers quoted with Fig. 4 |
| `task_seed_grids.csv`, `single_task_numbers.txt` | Fig. 7, Supplementary Fig. S2, Supplementary Table S3 |
| `event_level_detection.csv`, `onset_detection.csv`, `events_stations.txt` | Supplementary Table S1 |
| `per_station_results.csv` | Supplementary Table S2 |
| `clip_compare_summary.csv`, `clip_compare_runs.csv`, `clip_compare_numbers.txt` | Section 4.6.4, Supplementary Table S4 |
| `variable_graph_pooled_r.csv`, `variable_graph_adjacency.csv`, `variable_graph_station_mean_r.csv` | Supplementary Fig. S3 |

**`results/figs/`**

| file | manuscript |
|---|---|
| `Fig_lead_time.png` | Fig. 3 |
| `Fig_obs_pred.png` | Fig. 4 |
| `Fig_significance.png` | Fig. 5 |
| `Fig_components.png` | Fig. 6 |
| `Fig_task_grids.png` | Fig. 7 |
| `Fig_station_<nn>_<name>.png` (15 stations) | Supplementary Fig. S1 |
| `Fig_task_grids_reg.png` | Supplementary Fig. S2 |
| `Fig_variable_graph.png` | Supplementary Fig. S3 |

Table conventions: Chl-a forecasts are evaluated in µg/L; red-tide metrics use the
event-adjacent subset (station-days within two days of a reported event); a table value is the
mean over D+1 to D+7 of each run and then the median over the ten seeds; decision thresholds
are selected per lead time on the validation year.

## Determinism

A run is reproducible given the seed and the device; the same seed trained on CPU and on GPU
gives different numbers. The device of the stored runs of each model is recorded in the column
`devices` of `results/analysis/stored_run_configs.csv`. The gradient-boosted trees are trained
with scikit-learn on CPU and depend on the library build; they were produced in the same
environment as the neural runs, with the versions listed above.

## Citation

See `CITATION.cff`. Please cite the article once published; until then cite this repository.

The repository is archived on Zenodo: <https://doi.org/10.5281/zenodo.24421586>.

## License

MIT (see `LICENSE`). The KOEM monitoring data and the NIFS red-tide reports are subject to their
own terms and are not covered by this license.
