"""Per-model hyperparameter selection on the 2019 VALIDATION year only.

Reads preds_val.npz of every search run (outputs/hpsearch/runs) and scores it with
the quantity train.py uses for checkpoint selection,

    S = 0.5 * mean_h AUPRC_h(val) + 0.5 * mean_h max(R2_h(val), -1).

For each model the grid point with the highest seed-mean S is selected (ties:
reference point, then smaller width / learning rate / dropout).  Test-year files
are never opened here.

    python analysis/20_hpsearch_select.py [--runs outputs/hpsearch/runs] [--seeds 0,1,2]
"""
import sys, os, argparse, json, glob, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--runs", default=f"{U}/hpsearch/runs")
ap.add_argument("--seeds", default="0,1,2")
ap.add_argument("--out", default=f"{U}/hpsearch")
a = ap.parse_args()
SEEDS = [int(s) for s in a.seeds.split(",")]
REF = {"lr": 0.001, "w": 1.0, "dropout": 0.1}
REF_GBT = {"lr": 0.05, "iter": 300.0, "leaves": 31.0}
ORDER = ["mthab", "mlp", "lstm", "gru", "cnn_lstm", "tcn", "transformer", "stgcn",
         "mtgnn", "am_mtgnn", "mtgnn_nograph", "histgb"]
CLI = {"lr": "lr", "w": "width_mult", "dropout": "dropout"}
CLI_GBT = {"lr": "gbt_lr", "iter": "gbt_iter", "leaves": "gbt_leaves"}


def val_score(f):
    z = np.load(f); d = {k: z[k] for k in z.files}
    aps, r2s = [], []
    for h in range(H):
        m = d["m_cls"][:, h]
        v = auprc(d["y_cls"][m, h], d["prob"][m, h])
        aps.append(0.0 if np.isnan(v) else float(v))
        mr = d["m_reg"][:, h]
        r2s.append(max(reg_metrics(d["y_reg_raw"][mr, h], to_ugl(d["reg_raw"][mr, h]))["R2"], -1.0))
    s = 0.5 * np.mean(aps) + 0.5 * np.mean(r2s)
    return (s if np.isfinite(s) else -1.0), float(np.mean(aps)), float(np.mean(r2s))


def parse(cid):
    out = {}
    for tok in cid.split("_"):
        k, v = re.match(r"([a-z]+)([0-9.e+-]+)$", tok).groups()
        out[k] = float(v)
    return out


rows = []
for d in sorted(glob.glob(f"{a.runs}/*__s*")):
    model, cid, sd = os.path.basename(d).split("__")
    sd = int(sd[1:])
    f = f"{d}/preds_val.npz"
    if sd not in SEEDS or not os.path.exists(f) or not os.path.exists(f"{d}/metrics.json"):
        continue
    s, apv, r2v = val_score(f)
    rows.append(dict(model=model, config=cid, seed=sd, S=s, AUPRC_val=apv, R2_val=r2v, **parse(cid)))
df = pd.DataFrame(rows)
df.to_csv(f"{a.out}/val_scores_by_seed.csv", index=False)

sel, table = {}, []
for model in ORDER:
    g = df[df.model == model]
    if g.empty:
        continue
    ref = REF_GBT if model == "histgb" else REF
    keys = list(ref)
    agg = g.groupby("config").agg(n=("S", "size"), S_mean=("S", "mean"), S_sd=("S", "std"),
                                  AUPRC_val=("AUPRC_val", "mean"), R2_val=("R2_val", "mean"),
                                  **{k: (k, "first") for k in keys}).reset_index()
    incomplete = agg[agg.n < len(SEEDS)]
    if len(incomplete):
        print(f"[{model}] WARNING: {len(incomplete)} configurations have fewer than {len(SEEDS)} seeds")
    agg["is_ref"] = (agg[keys] == pd.Series(ref)).all(axis=1)
    full = agg[agg.n == len(SEEDS)].copy()
    full["_s"] = full.S_mean.round(6)
    tie = ["w", "lr", "dropout"] if model != "histgb" else ["iter", "leaves", "lr"]
    full = full.sort_values(["_s", "is_ref"] + tie, ascending=[False, False] + [True] * len(tie))
    win = full.iloc[0]
    agg["selected"] = agg.config == win.config
    agg.insert(0, "model", model)
    table.append(agg)
    cli = CLI_GBT if model == "histgb" else CLI
    cfg = {cli[k]: (int(win[k]) if cli[k] in ("gbt_iter", "gbt_leaves") else float(win[k])) for k in keys}
    refS = agg[agg.is_ref].S_mean.iloc[0] if agg.is_ref.any() else float("nan")
    sel[model] = dict(config=cfg, config_id=win.config, S_mean=float(win.S_mean),
                      S_ref=float(refS), is_ref=bool(win.is_ref), n_configs=int(len(full)))
    print(f"{model:14s} selected {win.config:28s} S={win.S_mean:.4f}  (reference S={refS:.4f}, "
          f"{len(full)} complete configurations){'  = reference' if win.is_ref else ''}")

pd.concat(table).to_csv(f"{a.out}/val_scores.csv", index=False)
json.dump(sel, open(f"{a.out}/selection.json", "w"), indent=1)
print(f"-> {a.out}/val_scores.csv, {a.out}/selection.json")
