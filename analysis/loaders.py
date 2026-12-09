"""Loaders for the 19,566-window experiment (train 11,562 / validation 4,292 / test 3,712).

Each run folder holds preds_test.npz, metrics.json and history.json.  The loaders return
one dictionary per run, to which the metric helpers of common.py apply.

Conventions of this experiment
  - Chl-a forecasts are stored in log1p space and inverted with expm1(clip(v, 0, log1p(500)));
    runs trained without the log target store ug/L and are only clipped.
  - Red-tide metrics use the event-adjacent subset stored with the predictions
    (station-days within +-2 days of a positive event; 151 station-days in 2020).
  - Table values are the mean over D+1..D+7 of each run and then the median over seeds.
  - False alarms per station-month = full-year false positives / (labelled days / 30.4375).

Paths: MTHAB_OUTPUTS (folder with the runs, the bundles and the daily table; default outputs),
MTHAB_ANALYSIS_OUT (output folder; default outputs/analysis).
"""
from __future__ import annotations
import json, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import EN, NODE_VARS, CHL_MAX, H, auprc, auroc, cls_metrics, reg_metrics  # noqa: F401

STORE = os.environ.get("MTHAB_OUTPUTS", "outputs")
OUT = os.environ.get("MTHAB_ANALYSIS_OUT", f"{STORE}/analysis")
os.makedirs(OUT, exist_ok=True)
RUNS, ABL, CTRL = f"{STORE}/run_standard/runs", f"{STORE}/ablation/runs", f"{STORE}/single_task/runs"
BUNDLE_9 = f"{STORE}/bundle_ab_k2_s0_l1_T10.npz"
DAYS_PER_MONTH = 30.4375

PROP, PERS, CLIM, GBT = "MT-HAB-G3D (proposed)", "Persistence", "Day-of-year climatology", "Gradient-boosted trees"
CLS_ONLY, REG_ONLY, SPATIAL = "MT-HAB-G3D (cls only)", "MT-HAB-G3D (reg only)", "MT-HAB-G3D + spatial ext."
# row label -> (folder, tag format, seeds, log target)
MODELS = {
    CLIM:               (RUNS, "A_climatology_s{}", 1, True),
    GBT:                (RUNS, "A_histgb_s{}", 10, True),
    "MLP":              (RUNS, "A_mlp_s{}", 10, True),
    "LSTM":             (RUNS, "A_lstm_s{}", 10, True),
    "GRU":              (RUNS, "A_gru_s{}", 10, True),
    "CNN-LSTM":         (RUNS, "A_cnn_lstm_s{}", 10, True),
    "Dilated TCN":      (RUNS, "A_tcn_s{}", 10, True),
    "Transformer":      (RUNS, "A_transformer_s{}", 10, True),
    "ST-GCN (no G3D)":  (RUNS, "A_stgcn_s{}", 10, True),
    "MTGNN":            (RUNS, "G_mtgnn_s{}", 10, True),
    "AM-MTGNN":         (RUNS, "G_am_mtgnn_s{}", 10, True),
    "MTGNN (no graph)": (RUNS, "G_mtgnn_nograph_s{}", 10, True),
    PROP:               (ABL, "no_station_graph_s{}", 10, True),
    CLS_ONLY:           (CTRL, "cls_only_s{}", 10, True),
    REG_ONLY:           (CTRL, "reg_only_s{}", 10, True),
    SPATIAL:            (RUNS, "A_mthab_mse_s{}", 10, True),
}
# ablation rows (27-node reference minus one component)
ABLATION = {
    "without station embedding": (ABL, "no_station_emb_s{}", 10, True),
    "without log target":        (ABL, "no_log_target_s{}", 10, False),
    "window T=5":                (ABL, "window_5_s{}", 10, True),
}
DEAD_HEAD = {CLS_ONLY: "reg", REG_ONLY: "cls"}
TRAINED = [n for n in MODELS if n not in (CLIM, CLS_ONLY, REG_ONLY, SPATIAL)]      # twelve trained models
TABLE_ROWS = [PERS] + [n for n in MODELS if n not in (CLS_ONLY, REG_ONLY, SPATIAL)]  # fourteen rows


def to_ugl(v, log_target=True):
    if not log_target:
        return np.clip(v, -CHL_MAX, CHL_MAX)
    return np.expm1(np.clip(v, 0.0, np.log1p(CHL_MAX)))


def load_pred(base, tag, log_target=True):
    z = np.load(f"{base}/{tag}/preds_test.npz")
    d = {k: z[k] for k in z.files}
    d["reg_ugl"] = to_ugl(d["reg_raw"], log_target)
    d["date"] = d["date"].astype("datetime64[D]")
    d["ev_h"] = np.repeat(d["event_adj"].astype(bool)[:, None], H, 1)
    d["tag"] = tag
    return d


def load_rows(table, names=None, verbose=True):
    out = {}
    for name, (base, fmt, n, lt) in table.items():
        if names and name not in names:
            continue
        runs = [load_pred(base, fmt.format(s), lt) for s in range(n) if os.path.exists(f"{base}/{fmt.format(s)}/preds_test.npz")]
        if runs:
            out[name] = runs
            if verbose and len(runs) < n:
                print(f"[note] {name}: {len(runs)}/{n} seeds available")
        elif verbose:
            print(f"[note] {name}: no runs under {base}/{fmt}")
    return out


def load_bundle(path=BUNDLE_9):
    z = np.load(path, allow_pickle=True)
    b = {k: z[k] for k in z.files}
    b["date"] = b["date"].astype("datetime64[D]")
    b["cfg"] = json.loads(str(z["cfg"]))
    b["scaler"] = json.loads(str(z["scaler"]))
    b["stations"] = list(z["stations"])
    return b


def load_daily():
    return pd.read_csv(f"{STORE}/daily_station_day.csv", parse_dates=["date"])


def persistence_run(b, ref):
    """Last observed Chl-a value and red-tide label of the forecast origin carried to every lead time.
    Chl-a is scored where the value of the forecast origin was observed."""
    te = np.where(b["split"] == "test")[0]
    assert np.array_equal(b["date"][te], ref["date"]) and np.array_equal(b["station"][te], ref["station"])
    CHL, RT = NODE_VARS.index("chl"), NODE_VARS.index("redtide")
    st = b["station"][te]
    mu = np.array([b["scaler"][s]["mu"]["chl"] for s in b["stations"]])[st]
    sd = np.array([b["scaler"][s]["sd"]["chl"] for s in b["stations"]])[st]
    chl_last = np.clip(b["X"][te, -1, CHL, 0] * sd + mu, 0.0, CHL_MAX)
    ok_last = b["X"][te, -1, CHL, 1] > 0.5
    rt_last = b["X"][te, -1, RT, 0]
    return dict(prob=np.repeat(rt_last[:, None], H, 1).astype(float), reg_ugl=np.repeat(chl_last[:, None], H, 1),
                y_cls=ref["y_cls"], m_cls=ref["m_cls"], y_reg_raw=ref["y_reg_raw"], m_reg=ref["m_reg"] & ok_last[:, None],
                station=ref["station"], date=ref["date"], thr=np.full(H, 0.5), ev_h=ref["ev_h"],
                event_adj=ref["event_adj"], tag="persistence")


def load_all(verbose=True):
    preds = load_rows(MODELS, verbose=verbose)
    b = load_bundle()
    preds = {PERS: [persistence_run(b, preds[PROP][0])], **preds}
    return preds, b


def station_months(p, h):
    return p["m_cls"][:, h].sum() / DAYS_PER_MONTH


def run_table(p, dead=None):
    """Per-lead metrics of one run: Chl-a on the full-year timeline, red tide on the event-adjacent subset
    and on the full-year timeline (suffix _full)."""
    rows = []
    for h in range(H):
        mr = p["m_reg"][:, h]; me = p["m_cls"][:, h] & p["ev_h"][:, h]; mf = p["m_cls"][:, h]
        r = reg_metrics(p["y_reg_raw"][mr, h], p["reg_ugl"][mr, h])
        c = cls_metrics(p["y_cls"][me, h], p["prob"][me, h], p["thr"][h])
        f = cls_metrics(p["y_cls"][mf, h], p["prob"][mf, h], p["thr"][h])
        d = dict(RMSE=r["RMSE"], PeakRMSE=r["PeakRMSE"], R2=r["R2"], TA1=r["TA1"], MAE=r["MAE"], bias=r["bias"], n_reg=r["n"],
                 F1=c["F1"], AUPRC=c["AUPRC"], MCC=c["MCC"], TSS=c["TSS"], POD=c["POD"], FAR=c["FAR"], CSI=c["CSI"],
                 precision=c["precision"], TP=c["TP"], FP=c["FP"], FN=c["FN"], TN=c["TN"], n_ea=c["n"], pos_ea=c["n_pos"],
                 AUPRC_full=f["AUPRC"], AUROC_full=auroc(p["y_cls"][mf, h], p["prob"][mf, h]), F1_full=f["F1"],
                 TP_full=f["TP"], FP_full=f["FP"], FN_full=f["FN"], n_full=f["n"], pos_full=f["n_pos"],
                 acc=float(((p["prob"][mf, h] >= p["thr"][h]).astype(int) == p["y_cls"][mf, h].astype(int)).mean()),
                 FA_month=f["FP"] / station_months(p, h))
        if dead == "reg":
            for k in ("RMSE", "PeakRMSE", "R2", "TA1", "MAE", "bias"): d[k] = np.nan
        if dead == "cls":
            for k in ("F1", "AUPRC", "MCC", "TSS", "POD", "FAR", "CSI", "precision", "AUPRC_full", "AUROC_full", "F1_full", "acc", "FA_month"): d[k] = np.nan
        rows.append(d)
    return pd.DataFrame(rows, index=[f"D+{h+1}" for h in range(H)])


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    q = p[o] * n / np.arange(1, n + 1); q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n); out[o] = np.minimum(q, 1.0); return out
