"""Ablation variants and single-task controls of the proposed model at the
configuration selected by the hyperparameter search, next to the same rows at
the reference setting.

Conventions of the main analysis: one value per seed = mean over D+1..D+7,
red-tide metrics on the target-anchored event-adjacent subset, Chl-a metrics on
the full-year timeline, seed-paired two-sided Wilcoxon signed-rank tests against
the unmodified model of the same setting.  The validation score S is the
checkpoint-selection quantity of train.py, computed from preds_val.npz.

Runs trained without the log(1+y) target store predictions in ug/L already, so
they are clipped as in train.inv_chl and not passed through expm1.

Outputs ($MTHAB_OUT/hpsearch/ablation_tuned): ablation_both_settings.csv,
single_task_both_settings.csv, ablation_tuned_tables.tex, key_numbers.txt

    python analysis/22_ablation_tuned.py
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from scipy.stats import wilcoxon

HP = f"{U}/hpsearch"; ABT = f"{HP}/ablation_tuned"
cid = json.load(open(f"{HP}/selection.json"))["mthab"]["config_id"]
ev_h = np.load(f"{OUT}/event_adj_per_horizon.npy")
RAW_TARGET = {"no_log_target"}
ROWS = [("plus_station_graph", "+ spatial extension (two nearest stations as nodes)"),
        ("no_station_emb", "$-$ station embedding"),
        ("no_log_target", "$-$ $\\log(1+y)$ target transform"),
        ("window_5", "five-day input window ($T=5$)"),
        ("lam_0.2", "$\\lambda=0.2$"), ("lam_2.0", "$\\lambda=2.0$"),
        ("residual_head", "persistence-anchored Chl-\\emph{a} head"),
        ("wbce", "class-weighted BCE"),
        ("plus_doy", "+ day-of-year channels"), ("plus_rthist", "+ red-tide history channels"),
        ("plus_doy_rthist", "+ day-of-year and history channels")]
# setting -> (unmodified model, variant directory, single-task tag formats)
SETTINGS = {
    "reference": dict(full=(FINAL_DIR, FINAL_FMT), abl=ABL, cls=(RUNS, "A_mthab_cls_only_s{}"), reg=(RUNS, "A_mthab_reg_only_s{}")),
    "selected": dict(full=(f"{HP}/runs", f"mthab__{cid}__s{{}}"), abl=f"{ABT}/runs",
                     cls=(f"{ABT}/runs", "cls_only_s{}"), reg=(f"{ABT}/runs", "reg_only_s{}")),
}


def load_run(base, tag, split="test", raw=False):
    f = f"{base}/{tag}/preds_{split}.npz"
    if not os.path.exists(f) or not os.path.exists(f"{base}/{tag}/metrics.json"):
        return None
    z = np.load(f); d = {k: z[k] for k in z.files}
    d["reg_ugl"] = np.clip(d["reg_raw"], -CHL_MAX, CHL_MAX) if raw else to_ugl(d["reg_raw"])
    return d


def load_set(base, fmt, split="test", raw=False):
    """dict seed -> run, for the seeds that are complete."""
    out = {s: load_run(base, fmt.format(s), split, raw) for s in range(10)}
    return {s: p for s, p in out.items() if p is not None}


def seed_row(p):
    """Mean over the seven lead times of every metric (event-adjacent and full-timeline classification, regression)."""
    ev = ev_h if ev_h.shape[0] == len(p["m_cls"]) else p["event_adj_h"]      # T=5 runs have their own sample set
    hs = []
    for h in range(H):
        mf = p["m_cls"][:, h]; me = mf & ev[:, h]
        c = cls_metrics(p["y_cls"][me, h], p["prob"][me, h], p["thr"][h])
        cf = cls_metrics(p["y_cls"][mf, h], p["prob"][mf, h], p["thr"][h])
        c.update({k + "_full": cf[k] for k in ("AUPRC", "F1")})
        mr = p["m_reg"][:, h]
        c.update(reg_metrics(p["y_reg_raw"][mr, h], p["reg_ugl"][mr, h]))
        hs.append(c)
    return pd.DataFrame(hs).mean(numeric_only=True)


def val_S(p):
    aps, r2s = [], []
    for h in range(H):
        m = p["m_cls"][:, h]
        v = auprc(p["y_cls"][m, h], p["prob"][m, h]); aps.append(0.0 if np.isnan(v) else float(v))
        mr = p["m_reg"][:, h]
        r2s.append(max(reg_metrics(p["y_reg_raw"][mr, h], p["reg_ugl"][mr, h])["R2"], -1.0))
    s = 0.5 * np.mean(aps) + 0.5 * np.mean(r2s)
    return s if np.isfinite(s) else -1.0


def table(runs):
    return pd.DataFrame({s: seed_row(p) for s, p in runs.items()}).T


def pw(a, b_):
    d = np.asarray(a) - np.asarray(b_)
    if len(d) < 5: return np.nan
    if np.allclose(d, 0): return 1.0
    return float(wilcoxon(a, b_).pvalue)


def bh(p):
    p = np.asarray(p, float); ok = ~np.isnan(p); out = np.full(len(p), np.nan)
    q = p[ok]; n = len(q); o = np.argsort(q)
    adj = q[o] * n / np.arange(1, n + 1); adj = np.minimum.accumulate(adj[::-1])[::-1]
    r = np.empty(n); r[o] = np.minimum(adj, 1.0); out[ok] = r
    return out


abl_rows, st_rows = [], []
for setting, S in SETTINGS.items():
    full = table(load_set(*S["full"])); fullS = pd.Series({s: val_S(p) for s, p in load_set(*S["full"], split="val").items()})
    abl_rows.append(dict(setting=setting, config="full", n_seeds=len(full), RMSE=full.RMSE.median(), RMSE_sd=full.RMSE.std(ddof=1),
                         PeakRMSE=full.PeakRMSE.median(), R2=full.R2.median(), F1=full.F1.median(), AUPRC=full.AUPRC.median(),
                         MCC=full.MCC.median(), val_S=fullS.mean()))
    for cfg, _ in ROWS:
        raw = cfg in RAW_TARGET
        V = table(load_set(S["abl"], cfg + "_s{}", raw=raw))
        if V.empty:
            continue
        VS = pd.Series({s: val_S(p) for s, p in load_set(S["abl"], cfg + "_s{}", split="val", raw=raw).items()})
        ix = V.index.intersection(full.index); r = dict(setting=setting, config=cfg, n_seeds=len(V))
        for k in ("RMSE", "PeakRMSE", "R2", "F1", "AUPRC", "MCC"):
            r[k] = V[k].median(); r["d" + k] = (V.loc[ix, k] - full.loc[ix, k]).mean(); r["p_" + k] = pw(V.loc[ix, k], full.loc[ix, k])
        r["RMSE_sd"] = V.RMSE.std(ddof=1) if len(V) > 1 else np.nan
        ixs = VS.index.intersection(fullS.index)
        r["val_S"] = VS.mean(); r["val_dS"] = (VS[ixs] - fullS[ixs]).mean(); r["val_p_S"] = pw(VS[ixs], fullS[ixs])
        abl_rows.append(r)
    # single-task controls: red-tide metrics vs classification only, Chl-a metrics vs regression only
    C, R = table(load_set(*S["cls"])), table(load_set(*S["reg"]))
    block = []
    for ctl, T, mets in (("cls-only", C, ["AUPRC", "F1", "MCC", "TSS", "AUPRC_full", "F1_full"]), ("reg-only", R, ["RMSE", "R2", "PeakRMSE", "TA1"])):
        if T.empty:
            continue
        ix = T.index.intersection(full.index)
        for k in mets:
            d = full.loc[ix, k] - T.loc[ix, k]
            block.append(dict(setting=setting, control=ctl, metric=k, n_seeds=len(ix), MT_median=full.loc[ix, k].median(),
                              ST_median=T.loc[ix, k].median(), delta_mean=d.mean(), delta_median=d.median(),
                              MT_better=bool(d.mean() < 0) if k in ("RMSE", "PeakRMSE") else bool(d.mean() > 0),
                              p=pw(full.loc[ix, k], T.loc[ix, k])))
    if block:
        b = pd.DataFrame(block); b["q_BH"] = bh(b.p); st_rows.append(b)

abl = pd.DataFrame(abl_rows); abl.to_csv(f"{ABT}/ablation_both_settings.csv", index=False)
st = pd.concat(st_rows) if st_rows else pd.DataFrame(); st.to_csv(f"{ABT}/single_task_both_settings.csv", index=False)

# ------------------------------------------------------------------ LaTeX body (selected setting) and key numbers
fmt = lambda v, nd=3: "---" if v is None or np.isnan(v) else f"{v:.{nd}f}"
fp = lambda p: "---" if np.isnan(p) else ((r"\textbf{%.3f}" if p < 0.05 else "%.3f") % p)
lab = dict(ROWS)
with open(f"{ABT}/ablation_tuned_tables.tex", "w") as tex:
    for setting in SETTINGS:
        g = abl[abl.setting == setting].set_index("config")
        tex.write(f"% ---- ablation, {setting} setting: RMSE & dRMSE & p & F1 & dF1 & p & AUPRC & seed s.d. of RMSE & validation dS (p)\n")
        f = g.loc["full"]
        tex.write(f"Final configuration & {f.RMSE:.3f} & --- & --- & {f.F1:.3f} & --- & --- & {f.AUPRC:.3f} & {f.RMSE_sd:.3f} & --- \\\\\n")
        for cfg, _ in ROWS:
            if cfg not in g.index:
                continue
            r = g.loc[cfg]
            tex.write(f"{lab[cfg]} & {r.RMSE:.3f} & {r.dRMSE:+.3f} & {fp(r.p_RMSE)} & {r.F1:.3f} & {r.dF1:+.3f} & {fp(r.p_F1)} & "
                      f"{r.AUPRC:.3f} & {fmt(r.RMSE_sd)} & {r.val_dS:+.3f} ({fmt(r.val_p_S)}) \\\\\n")
        tex.write("\n")
with open(f"{ABT}/key_numbers.txt", "w") as key:
    for setting in SETTINGS:
        g = abl[abl.setting == setting]
        key.write(f"[{setting}] seeds per row: " + ", ".join(f"{r.config} {int(r.n_seeds)}" for r in g.itertuples()) + "\n")
    if len(st):
        for r in st.itertuples():
            key.write(f"[{r.setting}] multi-task vs {r.control} {r.metric}: MT {r.MT_median:.3f} ST {r.ST_median:.3f} "
                      f"d {r.delta_mean:+.4f} p {r.p:.3f} q {r.q_BH:.3f} (n {r.n_seeds})\n")

pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40)
for setting in SETTINGS:
    g = abl[abl.setting == setting]
    print(f"\n=== ablation, {setting} setting ===")
    print(g[["config", "n_seeds", "RMSE", "dRMSE", "p_RMSE", "R2", "F1", "dF1", "p_F1", "AUPRC", "dAUPRC", "p_AUPRC", "MCC", "dMCC", "p_MCC",
             "RMSE_sd", "val_S", "val_dS", "val_p_S"]].round(3).to_string(index=False))
if len(st):
    print("\n=== multi-task vs single-task (delta = multi-task minus single-task) ===")
    print(st.round(4).to_string(index=False))
