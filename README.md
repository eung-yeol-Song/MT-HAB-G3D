# MT-HAB-G3D — Multi-Task Spatiotemporal Graph Learning for Coastal Harmful Algal Bloom Forecasting

Code, run manifests and result tables for the manuscript
*Multi-Task Spatiotemporal Graph Learning for Coastal Harmful Algal Bloom Forecasting*
(Song & Oh, submitted to *Ecological Informatics*, ECOINF-D-26-03683).

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24421586.svg)](https://doi.org/10.5281/zenodo.24421586)

The repository contains everything needed to rebuild every table and figure of the
revised manuscript from the daily station table: data preparation, the proposed
MT-HAB-G3D model, thirteen comparison models, two single-task controls, the per-model
hyperparameter search, the component / candidate analysis, and the post-hoc statistics
(seed-paired Wilcoxon with Benjamini–Hochberg correction, moving-block bootstrap confidence
intervals, Diebold–Mariano tests, event-level detection, permutation importance).

## Two settings

Every result is available under two settings, kept in separate folders:

| setting | where it is reported | folder |
|---|---|---|
| **Validation-selected configurations** – every trained model at the configuration selected for it on the 2019 validation year | main text (Tables 3–11, Figs. 3–6) and Supplement S1–S9 | `results/selected/`, `results/hpsearch/` |
| **Unified configuration** – every neural model at learning rate 1e-3, width ×1, dropout 0.1; gradient-boosted trees at learning rate 0.05, 300 iterations, 31 leaves | Section 4.3.1 and Supplement S10–S14 | `results/unified/` |

### Search protocol

- **Models**: the proposed model, ten neural baselines and gradient-boosted trees (12 models).
  Persistence and climatology have no tunable setting.
- **Grid**: 18 configurations per model. Neural models: learning rate {3e-4, 1e-3, 3e-3} ×
  width multiplier {0.5, 1, 2} × dropout {0.1, 0.3}. Gradient-boosted trees: learning rate
  {0.03, 0.05, 0.1} × iterations {100, 300, 600} × leaves {15, 31}.
- **Budget**: search seeds 0–2 for every configuration of every model (12 × 18 × 3 = 648 runs).
- **Criterion**: seed-mean validation score S = 0.5 · mean_h AUPRC_h + 0.5 · mean_h max(R²_h, −1)
  on the 2019 validation year, read from `preds_val.npz` only
  (`analysis/20_hpsearch_select.py` never opens a test file). Ties go to the unified
  configuration, then to the smaller width, learning rate and dropout (trees: fewer
  iterations, fewer leaves, smaller learning rate).
- **Final runs**: the selected configuration of each model is trained with seeds 0–9 and scored
  once on the 2020 test year. Test-set numbers are reported as they come.
- **Held fixed**: data bundle, split (train 2015–2018 / validation 2019 / test 2020), T = 10,
  H = 7, BCE + MSE with λ = 0.8, Adam, weight decay 1e-4, batch 256, gradient clipping 5.0,
  60 epochs, patience 15, station embedding 8.

The selected configurations are listed in `results/hpsearch/selection.json` and the validation
scores of all 18 configurations of every model in `results/hpsearch/val_scores.csv`
(Supplement S9). The single-task controls and the component / candidate rows are trained at the
configuration selected for the proposed model.

## Contents

```
src/                 data pipeline, models, training, parallel runner
  data/dataset.py      daily table -> windowed bundle (physical QC, ffill<=3 d + mask channel, log1p target)
  models/mthab_g3d.py  proposed model (9-node variable graph, factorised + G3D pathways, two heads)
  models/mtgnn.py, cnn_lstm.py, baselines.py, reference.py   comparison models
  train.py             one run (model x seed), writes metrics.json / preds_test.npz / preds_val.npz
  run_parallel.py      full comparison matrix (142 runs); --selection trains every model at its selected configuration
  run_ablation.py      component / candidate analysis (unified configuration)
  run_hpsearch.py      per-model search (--phase search) and selected configurations with seeds 0-9 (--phase final)
  run_ablation_tuned.py  component / candidate analysis and single-task controls at the selected configuration
  link_selected.py     assembles outputs/tuned: the selected matrix under the run names of the unified matrix
analysis/            post-hoc analysis scripts (numpy/pandas/scipy only)
  01-11                tables and figures of one matrix (chosen with MTHAB_OUT / MTHAB_FINAL_DIR / MTHAB_ANALYSIS_OUT)
  12                   typesets the supplementary tables of the unified tree
  14                   refit comparison;  15 lead-time tables;  16 observed-versus-predicted figure
  20                   validation-only selection;  21 selected versus unified main table and paired tests
  22                   component analysis at both settings
results/             CSV / TeX outputs that back the manuscript (see below)
run_revision.sh      unified configuration, one command (Linux);  run_revision.bat  Windows / Anaconda
run_selected.sh      search, selection, selected matrix and its analysis (run after run_revision.sh)
run_selected_extra.sh  augmented-input matrices and refit at the selected configurations
run_regpu.sh         re-run the unified matrix on GPU only (device unification, see "Determinism")
run_stage2.sh        unified matrix re-trained on the three augmented input bundles
run_stage2_regpu.sh  the same device unification for the three augmented-input matrices
run_refit.sh         unified matrix refitted on training + validation years with a fixed epoch budget
smoke_check.py       validates the artefacts of `run_revision.sh --smoke` (called by that script)
requirements.txt     Python dependencies with lower bounds
requirements-pinned.txt   direct dependencies pinned to the versions used for the manuscript
requirements-lock.txt     complete package set of the experiment environment (pip freeze)
```

### `results/`

File names are shared by the two settings; `table2_*`, `table5_*` and `table8_*` are
historical file names and do not follow the table numbers of the manuscript.

**`results/hpsearch/` – search and selected-versus-unified comparison**

| path | content |
|---|---|
| `selection.json` | selected configuration of every model with its validation score and that of the unified configuration (Table 3) |
| `val_scores.csv`, `val_scores_by_seed.csv` | validation score of all 18 configurations of every model, seed mean and per seed (Supplement S9) |
| `tuned_main_table.csv` | Table 4: every model at its selected configuration, with the value under the unified configuration alongside |
| `tuned_pairs.csv` | Table 8: seed-paired Wilcoxon tests of the proposed model against the eleven trained baselines on eight metrics (88 tests, BH-corrected) |
| `tuned_tables.tex`, `tuned_key_numbers.txt` | the same tables as typeset, and the numbers quoted in the text |
| `ablation_tuned/ablation_both_settings.csv` | Table 11 and Fig. 6 (selected setting) and Supplement S14 (unified setting): every component and candidate row against the final model, with the validation score difference and its p-value |
| `ablation_tuned/single_task_both_settings.csv` | multi-task model against the two single-task controls at both settings |
| `run_devices.csv`, `ablation_tuned/run_devices.csv` | device of each of the 732 search / final runs and of the component runs |

**`results/selected/` – matrix at the validation-selected configurations**

| path | content |
|---|---|
| `run_standard/results.csv` | all 142 runs of the comparison matrix (model, seed, parameters, runtime, every metric per lead time) |
| `run_standard/run_devices.csv` | device of every run (130 PyTorch runs on `cuda:0`, 12 torch-free reference runs) |
| `analysis/table2_reanchored.csv` | main performance table with the event-adjacent subset anchored at the target day |
| `analysis/table4_reanchored_mthab.csv`, `lead_time_medians.csv`, `lead_time_ranks.csv`, `operating_by_lead.tex` | per-lead-time results: operating characteristics (Table 5), proposed model from D+1 to D+7 (Table 6), ranks (Table 7) |
| `analysis/table5_pairs.csv`, `table5_counts.csv` | Fig. 5: the paired tests of `tuned_pairs.csv` extended by the spatial-extension row (12 rows × 8 metrics = 96 tests, BH-corrected within this family) |
| `analysis/sample_ci.csv`, `dm_tests.csv` | moving-block bootstrap CIs (Table 9), Diebold–Mariano tests |
| `analysis/manuscript_tables.tex`, `key_numbers.txt` | table bodies as written by `analysis/10` (including training reliability, Table 10) and the numbers quoted in the text |
| `analysis/table8_ablation.csv`, `validation_selection.csv` | component / candidate rows and the validation-only rule applied to the ten candidate rows |
| `analysis/onset_detection.csv`, `event_level_detection.csv`, `per_station_results.csv` | event-level and per-station results (Supplement S5–S6) |
| `analysis/threshold_rules_summary.csv` | decision-threshold sensitivity (Supplement S4) |
| `analysis/perm_importance.csv`, `residual_mask_top_edges.csv`, `temporal_gates.csv` | model interpretation |
| `analysis/obs_pred_figure_numbers.txt`, `figs/` | numbers quoted with Fig. 4, and the figures as PNG: `Fig_3.png` (Fig. 3), `Fig_obs_pred.png` (Fig. 4), `Fig_4.png` (Fig. 5), `Fig_5.png` (Fig. 6) |
| `stage2_<doy|rthist|doy-rthist>/` | full matrix re-trained with added input channels (Section 4.6.4, Supplement S1–S3), with `run_devices.csv` and `run_manifest.json` |
| `refit/refit_summary.csv`, `refit_per_seed.csv`, `refit_rank.csv`, `refit_pairwise.csv`, `refit_compare.txt` | selected matrix vs fixed-budget control vs refit on 2015–2019, per model and metric (Section 4.6.5, Supplement S7–S8) |
| `refit/<fixed|refit>/` | all 142 runs of the control and refit matrices (`results.csv`) with their main-table / paired-test / onset-detection tables, `run_devices.csv` and `run_manifest.json` |

**`results/unified/` – matrix at the unified configuration (Section 4.3.1, Supplement S10–S14)**

The same layout: `run_standard/` (with `run_manifest.json` and `reference_rows_summary.csv`),
`analysis/` (S10 `table2_reanchored.csv`, S11 `table5_pairs.csv`, S12 `operating_by_lead.tex`,
S13 and the other table bodies in `manuscript_tables.tex`, S14 `table8_ablation.csv`),
`ablation/` (per-run output of `src.run_ablation`; the `full` row of `ablation_summary.csv`
predates the device unification, so use `analysis/table8_ablation.csv`), `stage2_*/` and `refit/`.

## Data

The daily station table (`daily_station_day.csv`: 17 coastal stations, 2015–2020, eight
water-quality variables plus the red-tide report history) is **not redistributed here**.
The water-quality observations come from the Marine Water Quality Automatic Monitoring
Network operated by the Korea Marine Environment Management Corporation (KOEM) and are
published through the Marine Environment Information System (MEIS, <https://meis.go.kr>);
the red-tide reports come from the Red Tide Information System of the National Institute of
Fisheries Science (NIFS, <https://www.nifs.go.kr/portal/pcon0000040/systA/actionConts.do>). The manuscript's Data
availability section states how to obtain them. Once the file is placed at `outputs/daily_station_day.csv`, the
pipeline below rebuilds the bundle and all runs.

Per-seed predictions and model weights (`preds_test.npz`, `model_state.pt`, ~0.5 GB in
total) are archived with the manuscript's data deposit (DOI to be added) rather than in
this repository.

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

## Reproducing the manuscript

```bash
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
bash run_revision.sh --smoke             # 5-10 min sanity check -> "PASSED"
STAGE1=1 bash run_revision.sh            # unified configuration, ~6-8 h on one RTX 4090
bash run_selected.sh                     # search, selection, selected matrix and its analysis
EXTRA=1 bash run_selected.sh             # also the augmented-input matrices and the refit
```

All scripts are resumable: a run that already has a `metrics.json` is skipped.

**Unified configuration** – `run_revision.sh` performs, in order:

1. **Bundle** – `src.data.dataset`: physical QC (pH ∉ [5,10], DO ≤ 0, EC/salinity ≤ 0, Chl-a < 0 set to
   missing), forward fill ≤ 3 days with a missingness mask channel, log1p Chl-a target, T = 10 day
   windows, correlation-based 2-NN variable graph; train 2015–2018 / validation 2019 / test 2020.
2. **Reference rows** – persistence, day-of-year climatology, gradient-boosted trees (10 seeds).
3. **Comparison matrix** – 13 models × 10 seeds + two single-task controls (`src.run_parallel`,
   60 epochs, patience 15, validation-selected thresholds per lead time).
4. **Component / candidate analysis** – `src.run_ablation` (spatial extension, station embedding,
   log target, T = 5, λ ∈ {0.2, 2.0}, persistence-anchored head, class-weighted BCE, added input channels).
5. **Analysis 01–10** – re-anchored event-adjacent subset, significance tests, CIs, event-level
   detection, interpretation and table bodies (`analysis/10`). Outputs go to `outputs/analysis/`.

`run_stage2.sh` and `run_refit.sh` add the augmented-input and refit matrices of this setting.
`python analysis/11_manuscript_figures.py` draws the figures, and
`SUPP_DIR=<folder> python analysis/12_supplement.py` typesets the supplementary tables of this setting.

**Validation-selected configurations** – `run_selected.sh` performs, in order:

1. **Search** – `src.run_hpsearch --phase search`: 12 models × 18 configurations × seeds 0–2.
2. **Selection** – `analysis/20_hpsearch_select.py` writes `outputs/hpsearch/selection.json`
   from the 2019 validation predictions.
3. **Final runs** – `src.run_hpsearch --phase final`: the selected configuration of every
   model with seeds 0–9; the proposed model is trained once more with saved weights and
   permutation importance.
4. **Component analysis** – `src.run_ablation_tuned`: every component / candidate row and
   the two single-task controls at the configuration selected for the proposed model.
5. **Assembly** – `src.link_selected` builds `outputs/tuned/`, the selected matrix under the
   run names of the unified matrix, so that the analysis scripts run on it unchanged.
6. **Analysis** – scripts 01–11, 15 and 16 with `MTHAB_OUT=outputs/tuned`, then 21 and 22 for
   the selected-versus-unified tables.

The search and final runs comprise 732 training runs (about 72 h of training time summed over
the runs, executed in parallel on one RTX 4090). `run_selected_extra.sh` re-trains the full
matrix at the selected configurations on the three augmented input bundles and for the
fixed-budget control and the refit on 2015–2019 (`src.run_parallel --selection`, with
`--epochs_from`, `--refit` and `--thr_from` as in `run_refit.sh`); nothing is tuned in that step.

`src.train` also exposes optional optimiser and weight-averaging switches (`--opt adamw`,
`--sched_tmax`, `--ema`, `--avg_topk`). They are off by default, leave the runs unchanged,
and were not used for any result reported in the manuscript.

Component and candidate rows are judged on the 2019 validation year only: a row replaces the
final configuration only if its validation score S exceeds that of the final configuration with
p < 0.05 in a seed-paired Wilcoxon test. At the selected configuration ten of the eleven rows
do not meet this rule; the removal of the log(1+y) target transform reaches it marginally
(ΔS = +0.011, p = 0.049) and does not remain significant after Benjamini–Hochberg correction
over the eleven rows (q = 0.18). No row meets the rule under the unified configuration, and the
transform is retained. Test-set differences are reported for completeness and are not used for
selection.

## Determinism

Runs are bit-reproducible given the seed **and the device**: the same seed trained on CPU and on
GPU gives different numbers. All PyTorch runs behind the manuscript were trained on `cuda:0`:
the search and final runs, the comparison matrices of both settings, the component and candidate
runs, the control and refit matrices, and the augmented-input matrices (`run_devices.csv` in
each results folder). All pipeline scripts therefore use GPU workers only;
`--auto` (mixed CPU/GPU workers) is retained in `src.run_parallel` for quick exploration but
should not be used for publishable runs. `run_regpu.sh` and `run_stage2_regpu.sh` document how
matrices that had been started with mixed workers were unified (comparison matrix on 2026-11-09,
augmented-input matrices on 2026-11-18).

The gradient-boosted-tree rows are CPU-only (scikit-learn) and depend on the library build. The
rows released with v1.0.0 came from an earlier environment and could not be reproduced under the
versions listed above; they were regenerated on 2026-11-10 in the same environment as the neural
runs (RMSE 3.409 -> 3.465, event-adjacent AUPRC 0.299 -> 0.294), and every table that depends on
them was rebuilt. No other model's results changed; only the Benjamini-Hochberg q-values in
`table5_pairs.csv` shift, because the tree comparisons belong to the same family of tests.

The tables of the unified configuration released with v1.0.2 evaluated the row without the
log(1+y) target transform on the wrong scale (RMSE 212.089). `analysis/common.py` now reads the
target scale from the run configuration, and the row is corrected in
`results/unified/analysis/table8_ablation.csv`, `validation_selection.csv`, `key_numbers.txt` and
`manuscript_tables.tex` (RMSE 3.502, difference from the final model +0.094, p = 0.232). No other
row of those tables changed.

## Citation

See `CITATION.cff`. Please cite the article once published; until then cite this repository.

The DOI <https://doi.org/10.5281/zenodo.24421586> covers all versions and resolves to the
latest one. Release v1.1.0, which holds the results of both settings, is archived as
<https://doi.org/10.5281/zenodo.24690887>; release v1.0.2 (unified configuration only) as
<https://doi.org/10.5281/zenodo.24421587>.

## License

MIT (see `LICENSE`). The KOEM monitoring data and the NIFS red-tide reports are subject to their
own terms and are not covered by this license.
