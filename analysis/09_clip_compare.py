"""MT-HAB-G3D trained with and without the clipping of standardized inputs at +-6 s.d. (Supplementary Table S4).
Runs: outputs/clip_check/runs/{w6,none}_s{0..9} (run_clip_check.sh; both settings on the same device).
Writes clip_compare_runs.csv, clip_compare_summary.csv and clip_compare_numbers.txt to $MTHAB_ANALYSIS_OUT.
Run from the repository root:  python analysis/09_clip_compare.py"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loaders import *
from scipy.stats import wilcoxon

RUN, NOCLIP = f"{STORE}/clip_check/runs", f"{STORE}/bundle_ab_k2_s0_l1_T10_noclip.npz"
SIG, CHL = 6.0, NODE_VARS.index("chl")

b = load_bundle(NOCLIP); te = np.where(b["split"] == "test")[0]
big = np.abs(b["X"][te][:, :, :8, 0]) > SIG                  # test window x day x water-quality variable
anyc, chlc = big.any((1, 2)), big[:, :, CHL].any(1)

log = open(f"{OUT}/clip_compare_numbers.txt", "w")


def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n")


def rmse(e): return float(np.sqrt(np.mean(e ** 2))) if e.size else np.nan


def one(tag):
    if not os.path.exists(f"{RUN}/{tag}/preds_test.npz"): return None
    p = load_pred(RUN, tag); t = run_table(p)
    assert np.array_equal(p["date"], b["date"][te]) and np.array_equal(p["station"], b["station"][te]), tag
    r = {k: t[k].mean() for k in ("RMSE", "MAE", "R2", "PeakRMSE", "TA1", "AUPRC", "F1", "precision", "POD", "MCC", "TSS", "AUPRC_full", "FA_month")}
    for h in (0, 6):
        r[f"RMSE_D+{h+1}"] = t["RMSE"].iloc[h]; r[f"PeakRMSE_D+{h+1}"] = t["PeakRMSE"].iloc[h]
    err, ok = p["reg_ugl"] - p["y_reg_raw"], p["m_reg"]
    for nm, sel in (("not_clipped", ~anyc), ("clipped_any", anyc), ("clipped_chl", chlc)):
        r[f"RMSE_{nm}"] = rmse(err[sel][ok[sel]]); r[f"n_{nm}"] = int(ok[sel].sum())
    # peak samples of the full test set (top decile of each lead time), split by the clipping flag of their window
    pk = np.zeros_like(ok)
    for h in range(H):
        pk[:, h] = ok[:, h] & (p["y_reg_raw"][:, h] >= np.quantile(p["y_reg_raw"][ok[:, h], h], 0.9))
    for nm, sel in (("not_clipped", ~anyc), ("clipped_any", anyc)):
        r[f"PeakRMSE_{nm}"] = rmse(err[sel][pk[sel]]); r[f"n_peak_{nm}"] = int(pk[sel].sum())
    r["zero_F1_cells"] = int((t["F1"] == 0).sum())
    m = json.load(open(f"{RUN}/{tag}/metrics.json"))
    r["runtime_s"] = m.get("runtime_s", np.nan); r["device"] = m.get("config", {}).get("device", "")
    hist = f"{RUN}/{tag}/history.json"
    hs = json.load(open(hist)) if os.path.exists(hist) else None
    r["epochs"] = len(hs["train_loss"]) if hs else np.nan
    r["val_S"] = max(hs["val_score"]) if hs else np.nan      # validation score of the selected checkpoint
    return r


rows = []
for s in range(10):
    a, c = one(f"w6_s{s}"), one(f"none_s{s}")
    if a is None or c is None: continue
    rows += [dict(arm="w6", seed=s, **a), dict(arm="none", seed=s, **c)]
df = pd.DataFrame(rows); df.to_csv(f"{OUT}/clip_compare_runs.csv", index=False)
w, n = df[df.arm == "w6"].set_index("seed"), df[df.arm == "none"].set_index("seed")
say(f"test windows {len(te)}; with a clipped input {int(anyc.sum())} ({anyc.mean()*100:.1f}%); with a clipped Chl-a input {int(chlc.sum())}")
say(f"paired seeds {list(w.index)} | devices {sorted(df.device.unique())} | runtime median {df.runtime_s.median():.0f} s")
say(f"target values over D+1..D+7: not clipped {int(w.n_not_clipped.iloc[0])} | clipped input {int(w.n_clipped_any.iloc[0])} | clipped Chl-a input {int(w.n_clipped_chl.iloc[0])}")
say(f"peak samples over D+1..D+7: not clipped {int(w.n_peak_not_clipped.iloc[0])} | clipped input {int(w.n_peak_clipped_any.iloc[0])}")
say(f"epochs run, median: with clipping {w.epochs.median():.0f} ({int(w.epochs.min())}-{int(w.epochs.max())}), without {n.epochs.median():.0f} ({int(n.epochs.min())}-{int(n.epochs.max())})")
say(f"zero-F1 cells (lead x seed): with clipping {int(w.zero_F1_cells.sum())}/{7*len(w)}, without {int(n.zero_F1_cells.sum())}/{7*len(n)}")
res = []
for c in [c for c in df.columns if c not in ("arm", "seed", "device", "runtime_s", "epochs", "zero_F1_cells") and not c.startswith("n_")]:
    d = (n[c] - w[c]).to_numpy()
    p = wilcoxon(d).pvalue if len(d) > 5 and np.any(d != 0) else np.nan
    res.append(dict(metric=c, clip_median=w[c].median(), clip_sd=w[c].std(ddof=1), none_median=n[c].median(), none_sd=n[c].std(ddof=1),
                    diff_mean=d.mean(), none_lower_in=int((d < 0).sum()), seeds=len(d), wilcoxon_p=p))
res = pd.DataFrame(res); ty = res.metric != "val_S"                      # Benjamini-Hochberg over the test-year metrics
res.loc[ty, "bh_q"] = bh(res.wilcoxon_p[ty].fillna(1.0)); res.to_csv(f"{OUT}/clip_compare_summary.csv", index=False)
pd.set_option("display.width", 250); say(res.round(4).to_string(index=False))

# the clipped arm against the stored runs of the proposed model (same data, same training setting)
ref = load_rows(MODELS, names=[PROP], verbose=False)[PROP]
rt = pd.DataFrame([run_table(p)[["RMSE", "PeakRMSE", "AUPRC", "F1", "MCC", "TSS"]].mean() for p in ref])
say("stored runs of the proposed model, median over seeds: " + " ".join(f"{k} {rt[k].median():.3f}" for k in rt))
say("clipped arm of this comparison,   median over seeds: " + " ".join(f"{k} {w[k].median():.3f}" for k in rt))
log.close()
