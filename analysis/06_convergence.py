"""Training options stored with every run, and the epoch of the selected checkpoint and of the end of
training for every neural model (at most 60 epochs, early stopping with a patience of 15 epochs on the
validation score S).

Reads metrics.json and history.json of each run; writes stored_run_configs.csv (one row per model: the options
of its runs, values that differ between runs joined by |), convergence_epochs.csv (per run) and
convergence_summary.csv.
Run from the repository root:  python analysis/06_convergence.py
"""
import json, os
import numpy as np, pandas as pd
from loaders import MODELS, ABLATION, OUT, PERS, CLIM, GBT

MAX_EPOCHS, PATIENCE = 60, 15
SKIP = {"tag", "seed", "outdir", "device", "threads", "verbose"}      # options that only name or place a run

cfg_rows = {}
for name, (base, fmt, n, _) in {**MODELS, **ABLATION}.items():
    cfgs = []
    for s in range(n):
        f = f"{base}/{fmt.format(s)}/metrics.json"
        if os.path.exists(f):
            m = json.load(open(f)); c = dict(m.get("config", {})); c["n_params"] = m.get("n_params"); cfgs.append(c)
    if not cfgs:
        continue
    keys = sorted(set().union(*[c.keys() for c in cfgs]) - SKIP)
    var = {k: sorted({json.dumps(c.get(k)) for c in cfgs}) for k in keys}
    cfg_rows[name] = {k: (v[0] if len(v) == 1 else "|".join(v)) for k, v in var.items()}
    cfg_rows[name]["n_runs"] = len(cfgs)
    cfg_rows[name]["devices"] = "|".join(sorted({str(c.get("device")) for c in cfgs}))
c = pd.DataFrame(cfg_rows).T
c = c[sorted(k for k in c.columns if k not in ("n_runs", "devices")) + ["n_runs", "devices"]]
c.to_csv(f"{OUT}/stored_run_configs.csv")


def best_epoch(scores):
    best, ep = -1e9, 0
    for i, s in enumerate(scores, 1):
        if s > best + 1e-5:
            best, ep = s, i
    return ep, best


rows = []
for name, (base, fmt, n, _) in {**MODELS, **ABLATION}.items():
    if name in (PERS, CLIM, GBT):
        continue
    for s in range(n):
        f = f"{base}/{fmt.format(s)}/history.json"
        if not os.path.exists(f):
            continue
        v = json.load(open(f))["val_score"]
        ep, best = best_epoch(v)
        rows.append(dict(model=name, seed=s, epochs_run=len(v), best_epoch=ep, best_S=best,
                         early_stopped=len(v) < MAX_EPOCHS, best_in_last_15=ep > MAX_EPOCHS - PATIENCE))
d = pd.DataFrame(rows)
d.to_csv(f"{OUT}/convergence_epochs.csv", index=False)
g = d.groupby("model", sort=False)
s = pd.DataFrame(dict(
    runs=g.size(),
    best_median=g.best_epoch.median(), best_min=g.best_epoch.min(), best_max=g.best_epoch.max(),
    run_median=g.epochs_run.median(), run_min=g.epochs_run.min(), run_max=g.epochs_run.max(),
    early_stopped=g.early_stopped.sum(), reached_60=(~d.early_stopped).groupby(d.model, sort=False).sum(),
    best_after_45=g.best_in_last_15.sum()))
s.to_csv(f"{OUT}/convergence_summary.csv")
pd.set_option("display.width", 250)
print(s.to_string())
print("\nruns that reached epoch 60:")
print(d[~d.early_stopped].to_string(index=False))
print(f"\nall runs: {len(d)}; early stopped {int(d.early_stopped.sum())}; reached epoch {MAX_EPOCHS}: {int((~d.early_stopped).sum())}; "
      f"best epoch after {MAX_EPOCHS - PATIENCE}: {int(d.best_in_last_15.sum())}")
