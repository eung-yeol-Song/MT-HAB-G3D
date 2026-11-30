"""Test-year results of the per-model selected configurations (hyperparameter search).

For every searched model the configuration selected on the 2019 validation year
(outputs/hpsearch/selection.json, written by 20_hpsearch_select.py) is scored on
the 2020 test year with seeds 0-9, using the conventions of the main table:
value = median over seeds of the D+1..D+7 mean, red-tide metrics on the
target-anchored event-adjacent subset, Chl-a metrics on the full-year timeline,
thresholds from the validation year.  Persistence and the climatology have no
tunable setting and are taken from the reference matrix.

Outputs ($MTHAB_OUT/hpsearch): tuned_main_table.csv, tuned_pairs.csv,
tuned_tables.tex, tuned_key_numbers.txt

    python analysis/21_hpsearch_table.py
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from scipy.stats import wilcoxon

HP = f"{U}/hpsearch"
sel = json.load(open(f"{HP}/selection.json"))
ev_h = np.load(f"{OUT}/event_adj_per_horizon.npy")
NAME = {"histgb": "Gradient-boosted trees", "mlp": "MLP", "lstm": "LSTM", "gru": "GRU", "cnn_lstm": "CNN-LSTM",
        "tcn": "Dilated TCN", "transformer": "Transformer", "stgcn": "ST-GCN (no G3D)", "mtgnn": "MTGNN",
        "am_mtgnn": "AM-MTGNN", "mtgnn_nograph": "MTGNN (no graph)", "mthab": "MT-HAB-G3D (proposed)"}
ORDER = ["Persistence", "Day-of-year climatology"] + list(NAME.values())
METS = ["RMSE", "PeakRMSE", "R2", "F1", "AUPRC", "MCC", "TSS", "acc"]
COLS = [("RMSE", False), ("PeakRMSE", False), ("R2", True), ("F1", True), ("AUPRC", True), ("MCC", True), ("TSS", True)]
LOWER = {"RMSE", "PeakRMSE"}
PROP = "MT-HAB-G3D (proposed)"


def seed_means(plist):
    """As in 09_significance.py: one row per seed, mean over the seven lead times."""
    rows = []
    for p in plist:
        hs = []
        for h in range(H):
            m = p["m_cls"][:, h] & ev_h[:, h]
            c = cls_metrics(p["y_cls"][m, h], p["prob"][m, h], p["thr"][h])
            mf = p["m_cls"][:, h]
            yhat = (p["prob"][mf, h] >= p["thr"][h]).astype(int)
            c["acc"] = float((yhat == p["y_cls"][mf, h].astype(int)).mean())
            mr = p["m_reg"][:, h]
            r = reg_metrics(p["y_reg_raw"][mr, h], p["reg_ugl"][mr, h])
            c.update({k: r[k] for k in ["RMSE", "PeakRMSE", "R2", "TA1"]})
            hs.append(c)
        rows.append(pd.DataFrame(hs).mean(numeric_only=True))
    return pd.DataFrame(rows)


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    q = p[o] * n / np.arange(1, n + 1); q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n); out[o] = np.minimum(q, 1.0); return out


def cfg_text(model, cfg):
    if model == "histgb":
        return f"learning rate {cfg['gbt_lr']:g}, {cfg['gbt_iter']} iterations, {cfg['gbt_leaves']} leaves"
    return f"learning rate {cfg['lr']:g}, width $\\times${cfg['width_mult']:g}, dropout {cfg['dropout']:g}"


ref_preds = load_all(verbose=False)
REF = {n: seed_means(pl) for n, pl in ref_preds.items() if n in ORDER}
TUN, info = {}, {}
for model, name in NAME.items():
    s = sel[model]
    tags = [f"{model}__{s['config_id']}__s{sd}" for sd in range(10)]
    have = [t for t in tags if os.path.exists(f"{HP}/runs/{t}/preds_test.npz")]
    if len(have) < 10:
        print(f"[note] {name}: {len(have)}/10 seeds of the selected configuration available")
    if not have:
        continue
    TUN[name] = seed_means([load_pred(f"{HP}/runs", t) for t in have])
    mj = json.load(open(f"{HP}/runs/{have[0]}/metrics.json"))
    info[name] = dict(model=model, config=cfg_text(model, s["config"]), is_ref=s["is_ref"], n_params=mj.get("n_params"),
                      S_sel=s["S_mean"], S_ref=s["S_ref"], n_seeds=len(have))
for n in ("Persistence", "Day-of-year climatology"):
    TUN[n] = REF[n]

# ------------------------------------------------------------------ main-table analogue
med = {n: TUN[n].median() for n in ORDER if n in TUN}
sd = {n: (TUN[n].std(ddof=1) if len(TUN[n]) > 1 else None) for n in med}
rows = []
for n in ORDER:
    if n not in med:
        continue
    r = dict(model=n, **{k: info.get(n, {}).get(k) for k in ["config", "is_ref", "n_params", "S_sel", "S_ref", "n_seeds"]})
    for c, _ in COLS:
        r[c] = med[n][c]; r[c + "_sd"] = sd[n][c] if sd[n] is not None else np.nan
        r[c + "_reference"] = REF[n][c].median() if n in REF else np.nan
    rows.append(r)
tab = pd.DataFrame(rows); tab.to_csv(f"{HP}/tuned_main_table.csv", index=False)

key = open(f"{HP}/tuned_key_numbers.txt", "w")
best = {}
for c, hi in COLS:
    vals = sorted([(med[n][c], n) for n in med if not np.isnan(med[n][c])], reverse=hi)
    best[c] = vals[0][1]
    if PROP in med:
        rk = [n for _, n in vals].index(PROP) + 1
        tr = [n for _, n in vals if n not in ("Persistence", "Day-of-year climatology")].index(PROP) + 1
        key.write(f"proposed rank on {c}: {rk}/{len(vals)} (among trained {tr}); best {vals[0][1]} {vals[0][0]:.3f}; "
                  f"proposed {med[PROP][c]:.3f} (reference matrix {REF[PROP][c].median():.3f})\n")

# ------------------------------------------------------------------ seed-paired tests, proposed vs every searched model
pr = []
if PROP in TUN and len(TUN[PROP]) == 10:
    for n in ORDER:
        if n in (PROP, "Persistence", "Day-of-year climatology") or n not in TUN or len(TUN[n]) < 10:
            continue
        for k in METS:
            d = TUN[PROP][k].values - TUN[n][k].values
            p = 1.0 if np.allclose(d, 0) else wilcoxon(TUN[PROP][k], TUN[n][k]).pvalue
            pr.append(dict(comparison=n, metric=k, delta_mean=d.mean(), p=p,
                           favours_proposed=bool((d.mean() < 0) if k in LOWER else (d.mean() > 0))))
    pairs = pd.DataFrame(pr); pairs["q_BH"] = bh(pairs.p); pairs.to_csv(f"{HP}/tuned_pairs.csv", index=False)
    sig = pairs[pairs.p < 0.05]; sq = pairs[pairs.q_BH < 0.05]
    key.write(f"paired tests: {len(pairs)} comparisons; raw p<0.05 favouring proposed {int(sig.favours_proposed.sum())}, against "
              f"{int((~sig.favours_proposed).sum())}; BH q<0.05 favouring {int(sq.favours_proposed.sum())}, against {int((~sq.favours_proposed).sum())}\n")
    for r in sig[~sig.favours_proposed].itertuples():
        key.write(f"  against proposed: {r.comparison} {r.metric} d={r.delta_mean:+.4f} p={r.p:.3f} q={r.q_BH:.3f}\n")

# ------------------------------------------------------------------ LaTeX bodies
tex = open(f"{HP}/tuned_tables.tex", "w")
tex.write("% ---- selected configurations (Model & selected configuration & parameters & validation S selected / reference)\n")
for n in ORDER:
    if n in info:
        i = info[n]; npar = "---" if not i["n_params"] else f"{int(i['n_params']):,}".replace(",", "{,}")
        tex.write(f"{n} & {i['config']}{' (reference)' if i['is_ref'] else ''} & {npar} & {i['S_sel']:.3f} & {i['S_ref']:.3f} \\\\\n")
tex.write("\n% ---- test-year results of the selected configurations (same columns as the main table)\n")
for n in ORDER:
    if n not in med:
        continue
    cells = []
    for c, _ in COLS:
        s = f"{med[n][c]:.3f}" + (f" $\\pm$ {sd[n][c]:.3f}" if sd[n] is not None else "")
        cells.append(r"\textbf{" + s + "}" if best[c] == n else s)
    tex.write(n + " & " + " & ".join(cells) + r" \\" + "\n")
if pr:
    tex.write("\n% ---- seed-paired tests (proposed minus comparison): RMSE, F1, AUPRC, MCC as delta & p\n")
    for n in ORDER:
        g = pairs[pairs.comparison == n].set_index("metric")
        if g.empty:
            continue
        cells = []
        for m in ["RMSE", "F1", "AUPRC", "MCC"]:
            p = g.loc[m, "p"]; ps = f"{p:.3f}"
            cells += [f"{g.loc[m, 'delta_mean']:+.3f}", (r"\textbf{" + ps + "}" if p < 0.05 else ps) + (r"$^{\ast}$" if g.loc[m, "q_BH"] < 0.05 else "")]
        tex.write(n + " & " + " & ".join(cells) + r" \\" + "\n")
# supplementary grid: validation score of every grid point (mean over the three search seeds)
vs = pd.read_csv(f"{HP}/val_scores.csv")
tex.write("\n% ---- validation score S of all 18 grid points per model (rows: models; selected point in bold)\n")
for model, name in NAME.items():
    g = vs[vs.model == model]
    keys = ["lr", "iter", "leaves"] if model == "histgb" else ["lr", "w", "dropout"]
    g = g.sort_values(keys)
    tex.write(f"% {name}: columns ordered by ({', '.join(keys)}) = " + "; ".join("/".join(f"{r[k]:g}" for k in keys) for _, r in g.iterrows()) + "\n")
    tex.write(name + " & " + " & ".join((r"\textbf{%.3f}" if r.selected else "%.3f") % r.S_mean for r in g.itertuples()) + r" \\" + "\n")
tex.close(); key.close()

pd.set_option("display.width", 250)
print(tab[["model", "config", "is_ref", "n_seeds"] + [c for c, _ in COLS]].round(3).to_string(index=False))
print("\nreference matrix medians:")
print(tab[["model"] + [c + "_reference" for c, _ in COLS]].round(3).to_string(index=False))
print("\n" + open(f"{HP}/tuned_key_numbers.txt").read())
