"""
link_selected.py
================
Assemble the comparison matrix at the validation-selected configurations under
the run names of the reference matrix, so that every analysis script works
unchanged with MTHAB_OUT=outputs/tuned.  Nothing is trained or copied; the tree
consists of links to the runs written by src/run_hpsearch.py (final phase),
run_selected.sh (proposed model with saved state and permutation importance)
and src/run_ablation_tuned.py:

    outputs/tuned/run_standard/runs/A_<model>_s<seed>           -> outputs/hpsearch/runs/<model>__<config>__s<seed>
    outputs/tuned/run_standard/runs/A_mthab_mse_s<seed>         -> outputs/hpsearch/final_mthab/runs/mthab__<config>__s<seed>
    outputs/tuned/run_standard/runs/A_mthab_{cls,reg}_only_s<seed> -> outputs/hpsearch/ablation_tuned/runs/{cls,reg}_only_s<seed>
    outputs/tuned/run_standard/runs/A_{persistence,climatology}_s0 -> outputs/run_standard/runs/...   (no tunable setting)
    outputs/tuned/ablation/runs                                 -> outputs/hpsearch/ablation_tuned/runs
    outputs/tuned/daily_station_day.csv                         -> outputs/daily_station_day.csv

    python -m src.link_selected            # refuses to continue if a target run is missing
    python -m src.link_selected --plan     # print the mapping only
"""

from __future__ import annotations

import argparse
import json
import os

# run-name prefix of every searched model in the reference matrix (src/run_parallel.py)
PREFIX = {"histgb": "A_histgb", "mlp": "A_mlp", "lstm": "A_lstm", "gru": "A_gru",
          "cnn_lstm": "A_cnn_lstm", "tcn": "A_tcn", "transformer": "A_transformer",
          "stgcn": "A_stgcn", "mtgnn": "G_mtgnn", "am_mtgnn": "G_am_mtgnn",
          "mtgnn_nograph": "G_mtgnn_nograph"}


def mapping(sel, seeds, out="outputs"):
    hp = f"{out}/hpsearch"
    m = {}
    for model, pre in PREFIX.items():
        for sd in range(seeds):
            m[f"{pre}_s{sd}"] = f"{hp}/runs/{model}__{sel[model]['config_id']}__s{sd}"
    for sd in range(seeds):
        m[f"A_mthab_mse_s{sd}"] = f"{hp}/final_mthab/runs/mthab__{sel['mthab']['config_id']}__s{sd}"
        for task in ("cls_only", "reg_only"):
            m[f"A_mthab_{task}_s{sd}"] = f"{hp}/ablation_tuned/runs/{task}_s{sd}"
    for ref in ("persistence", "climatology"):
        m[f"A_{ref}_s0"] = f"{out}/run_standard/runs/A_{ref}_s0"
    return m


def link(target, name):
    if os.path.islink(name):
        os.remove(name)
    elif os.path.exists(name):
        raise SystemExit(f"{name} exists and is not a link")
    os.symlink(os.path.relpath(target, os.path.dirname(name)), name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selection", default="outputs/hpsearch/selection.json")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--tree", default="outputs/tuned")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--plan", action="store_true")
    a = ap.parse_args()

    m = mapping(json.load(open(a.selection)), a.seeds, a.out)
    if a.plan:
        for name, target in sorted(m.items()):
            print(f"{a.tree}/run_standard/runs/{name} -> {target}")
        return
    missing = [t for t in m.values() if not os.path.exists(os.path.join(t, "metrics.json"))]
    if missing:
        raise SystemExit(f"{len(missing)} runs are missing, e.g. {missing[0]}")
    runs = f"{a.tree}/run_standard/runs"
    os.makedirs(runs, exist_ok=True)
    os.makedirs(f"{a.tree}/ablation", exist_ok=True)
    for name, target in m.items():
        link(target, f"{runs}/{name}")
    link(f"{a.out}/hpsearch/ablation_tuned/runs", f"{a.tree}/ablation/runs")
    link(f"{a.out}/daily_station_day.csv", f"{a.tree}/daily_station_day.csv")
    print(f"{len(m)} runs linked under {runs}")


if __name__ == "__main__":
    main()
