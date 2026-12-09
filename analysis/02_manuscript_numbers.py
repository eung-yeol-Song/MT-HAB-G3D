"""Tables and text numbers of the manuscript for the 19,566-window experiment
(train 11,562 / validation 4,292 / test 3,712), computed from the stored predictions.

Run from the repository root:  python analysis/02_manuscript_numbers.py
Output: $MTHAB_ANALYSIS_OUT/manuscript_numbers.txt and the CSV files named in each section.
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loaders import *
from scipy.stats import wilcoxon, fisher_exact
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from src import stats_tests  # noqa: E402

pd.set_option("display.width", 260); pd.set_option("display.max_columns", 60); pd.set_option("display.max_rows", 400)
preds, b = load_all()
abl = load_rows(ABLATION)
stations = b["stations"]
LOG = open(f"{OUT}/manuscript_numbers.txt", "w")


def say(*a):
    s = " ".join(str(x) for x in a); print(s); LOG.write(s + "\n")


tabs = {n: [run_table(p, DEAD_HEAD.get(n)) for p in pl] for n, pl in preds.items()}
tabs_abl = {n: [run_table(p) for p in pl] for n, pl in abl.items()}
METS = ["RMSE", "PeakRMSE", "R2", "F1", "AUPRC", "MCC", "TSS"]
LOWER = {"RMSE", "PeakRMSE", "MAE"}


def seed_means(tl, cols):
    return pd.DataFrame([t[cols].mean() for t in tl])


# ------------------------------------------------------------------ A. main table
say("=" * 30, "A. main table: mean over D+1..D+7 per run, median over seeds, s.d. (n-1)")
A = {}
for n, tl in tabs.items():
    sm = seed_means(tl, METS + ["TA1", "MAE", "AUPRC_full", "AUROC_full", "F1_full", "acc", "FA_month"])
    A[n] = sm
    md, sd = sm.median(), sm.std(ddof=1) if len(sm) > 1 else None
    say(f"{n:28s} " + "  ".join(f"{k} {md[k]:.3f}" + (f"±{sd[k]:.3f}" if sd is not None else "") for k in METS)
        + f" | TA1 {md.TA1:.3f} MAE {md.MAE:.3f} AUPRC_full {md.AUPRC_full:.3f} AUROC_full {md.AUROC_full:.3f} F1_full {md.F1_full:.3f} acc {md.acc:.4f}")
med = pd.DataFrame({n: A[n][METS].median() for n in A}).T
med.to_csv(f"{OUT}/main_table_median.csv")
pd.DataFrame({n: A[n][METS].std(ddof=1) for n in A if len(A[n]) > 1}).T.to_csv(f"{OUT}/main_table_sd.csv")
rows14 = [n for n in TABLE_ROWS if n in A]
for k in METS:
    o = med.loc[rows14, k].sort_values(ascending=k in LOWER)
    tr = [n for n in o.index if n in TRAINED]
    say(f"  rank on {k}: proposed {list(o.index).index(PROP)+1}/{len(o)} (trained {tr.index(PROP)+1}/{len(tr)}); order: " + ", ".join(f"{n} {v:.3f}" for n, v in o.items()))
say("persistence Chl-a samples per lead:", [int(x) for x in tabs[PERS][0].n_reg], " all valid targets:", [int(x) for x in tabs[PROP][0].n_reg])
# proposed and GBT on the persistence regression samples
pp = preds[PERS][0]
for n in (PROP, GBT, "MLP"):
    v = [np.mean([reg_metrics(p["y_reg_raw"][pp["m_reg"][:, h], h], p["reg_ugl"][pp["m_reg"][:, h], h])["RMSE"] for h in range(H)]) for p in preds[n]]
    say(f"  RMSE on the persistence samples, {n}: median {np.median(v):.3f}")

# ------------------------------------------------------------------ B. operating points
say("\n" + "=" * 30, "B. operating points (event-adjacent subset; rates from the median counts over seeds)")
OPS = [PERS, CLIM, GBT, "MLP", "LSTM", "Dilated TCN", PROP] + [n for n in (CLS_ONLY,) if n in tabs]


def op_from_counts(tp, fp, fn, tn):
    pod = tp / (tp + fn) if tp + fn else np.nan
    far = fp / (tp + fp) if tp + fp else np.nan
    csi = tp / (tp + fp + fn) if tp + fp + fn else np.nan
    prec = tp / (tp + fp) if tp + fp else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    tss = pod + (tn / (tn + fp) if tn + fp else 0.0) - 1.0
    return pod, far, csi, prec, f1, tss


op_rows = []
for h in range(H):
    for n in OPS:
        d = pd.DataFrame([t.iloc[h] for t in tabs[n]])
        tp, fp, fn, tn = (d[k].median() for k in ("TP", "FP", "FN", "TN"))
        pod, far, csi, prec, f1, tss = op_from_counts(tp, fp, fn, tn)
        op_rows.append(dict(lead=f"D+{h+1}", model=n, TP=tp, pos=d.pos_ea.median(), precision=prec, POD=pod, F1=f1, FAR=far, CSI=csi, TSS=tss,
                            FA_month=d.FA_month.median(), FP_full=d.FP_full.median(), TP_full=d.TP_full.median(), alerts=tp + fp,
                            med_F1=d.F1.median(), med_POD=d.POD.median(), med_FAR=d.FAR.median(), med_CSI=d.CSI.median(), med_TSS=d.TSS.median(),
                            runs_alert=int((d.TP + d.FP > 0).sum())))
op = pd.DataFrame(op_rows); op.to_csv(f"{OUT}/operating_by_lead.csv", index=False)
for h in (0, 3, 6):
    say(f"--- D+{h+1}"); say(op[op.lead == f"D+{h+1}"].drop(columns="lead").round(3).to_string(index=False))
say("--- mean of the seven per-lead entries (count-based)")
say(op.groupby("model")[["TP", "pos", "precision", "POD", "F1", "FAR", "CSI", "TSS", "FA_month", "FP_full", "alerts"]].mean().loc[OPS].round(3).to_string())
say("--- mean over D+1..D+7 of each run, median over seeds (convention of the main table)")
for n in OPS:
    sm = seed_means(tabs[n], ["TP", "pos_ea", "precision", "POD", "F1", "CSI", "TSS", "FA_month", "FP_full"])
    far = np.array([np.nanmean(t.FAR) if t.FAR.notna().any() else np.nan for t in tabs[n]])
    m = sm.median()
    say(f"  {n:26s} TP {m.TP:.1f}/{m.pos_ea:.1f} POD {m.POD:.3f} F1 {m.F1:.3f} FAR {np.nanmedian(far):.3f} CSI {m.CSI:.3f} TSS {m.TSS:.3f} FA/month {m.FA_month:.2f}")

# ------------------------------------------------------------------ C. proposed model per lead
say("\n" + "=" * 30, "C. per-lead medians over seeds")
PL = ["RMSE", "R2", "TA1", "PeakRMSE", "MAE", "bias", "F1", "AUPRC", "MCC", "TSS", "POD", "FAR", "n_ea", "pos_ea", "n_reg", "n_full", "pos_full", "AUPRC_full", "FA_month"]
lead_med = {}
for n, tl in tabs.items():
    lead_med[n] = pd.concat(tl).groupby(level=0).median().loc[[f"D+{h+1}" for h in range(H)]]
say(PROP); say(lead_med[PROP][PL].round(3).to_string())
for n in (CLS_ONLY, REG_ONLY, SPATIAL, GBT, CLIM, PERS, "MLP"):
    if n in lead_med:
        say(n); say(lead_med[n][["RMSE", "R2", "TA1", "PeakRMSE", "F1", "AUPRC", "MCC", "TSS", "POD", "FAR", "AUPRC_full"]].round(3).to_string())
pd.concat({n: v for n, v in lead_med.items()}).to_csv(f"{OUT}/lead_medians_all_models.csv")
say("stored thresholds of the proposed model, median over seeds per lead:", np.round(np.median([p["thr"] for p in preds[PROP]], 0), 3))

# ------------------------------------------------------------------ D. ranks per lead
say("\n" + "=" * 30, "D. per-lead medians and ranks (fourteen rows; twelve trained models in parentheses)")
for k in ["RMSE", "PeakRMSE", "R2", "AUPRC", "F1", "MCC", "TSS"]:
    M = pd.DataFrame({n: lead_med[n][k] for n in rows14}).T
    say(f"-- {k}"); say(M.round(3).to_string())
    ra, rt, best, sec = [], [], [], []
    for c in M.columns:
        o = M[c].sort_values(ascending=k in LOWER); tr = [n for n in o.index if n in TRAINED]
        ra.append(list(o.index).index(PROP) + 1); rt.append(tr.index(PROP) + 1)
        best.append(f"{o.index[0]} {o.iloc[0]:.3f}"); sec.append(f"{o.index[1]} {o.iloc[1]:.3f}")
    say(f"   proposed rank all {ra}  trained {rt}"); say("   best  ", best); say("   second", sec)

# ------------------------------------------------------------------ E. per-lead Wilcoxon
say("\n" + "=" * 30, "E. per-lead seed-paired Wilcoxon, proposed vs model: median difference (p)")
SV = {(n, k): np.array([t[k].values for t in tabs[n]]) for n in tabs for k in ["RMSE", "PeakRMSE", "R2", "AUPRC", "F1", "MCC", "TSS"]}
plead = []
for k in ["RMSE", "AUPRC", "F1", "R2", "MCC", "TSS", "PeakRMSE"]:
    for n in tabs:
        if n == PROP or len(tabs[n]) < 10 or np.isnan(SV[(n, k)]).all():
            continue
        cells = []
        for h in range(H):
            d = SV[(PROP, k)][:, h] - SV[(n, k)][:, h]
            p = wilcoxon(d).pvalue if np.any(d != 0) else np.nan
            cells.append(f"{np.median(d):+.3f} ({p:.3f})"); plead.append(dict(metric=k, model=n, lead=h + 1, med_diff=np.median(d), mean_diff=d.mean(), p=p))
        say(f"  {k:8s} vs {n:26s} " + "  ".join(cells))
pd.DataFrame(plead).to_csv(f"{OUT}/per_lead_wilcoxon.csv", index=False)

# ------------------------------------------------------------------ F. seed-paired tests over the lead-time mean
say("\n" + "=" * 30, "F. seed-paired Wilcoxon on the D+1..D+7 mean (difference = proposed - model, mean over seeds)")
M8 = METS + ["acc"]
rows = []
for n in [x for x in MODELS if x not in (CLIM, PROP, CLS_ONLY, REG_ONLY)]:
    for k in M8:
        a, c = A[PROP][k].values, A[n][k].values; d = a - c
        p = 1.0 if np.allclose(d, 0) else wilcoxon(a, c).pvalue
        rows.append(dict(model=n, metric=k, delta=d.mean(), p=p, favours=(d.mean() < 0) if k in LOWER else (d.mean() > 0)))
F = pd.DataFrame(rows); F["q"] = bh(F.p.values); F.to_csv(f"{OUT}/pairwise_wilcoxon.csv", index=False)
say(F.pivot(index="model", columns="metric", values="delta").loc[[x for x in MODELS if x in F.model.values], M8].round(3).to_string())
say(F.pivot(index="model", columns="metric", values="p").loc[[x for x in MODELS if x in F.model.values], M8].round(3).to_string())
say("BH q:"); say(F.pivot(index="model", columns="metric", values="q").loc[[x for x in MODELS if x in F.model.values], M8].round(3).to_string())
say(f"tests {len(F)}: favour proposed at p<0.05: {int((F.favours & (F.p < 0.05)).sum())}; after BH: {int((F.favours & (F.q < 0.05)).sum())}; "
    f"against at p<0.05: {int((~F.favours & (F.p < 0.05)).sum())}; against after BH: {int((~F.favours & (F.q < 0.05)).sum())}")
say("not significant after BH:", [(r.model, r.metric, round(r.delta, 3), round(r.p, 3), round(r.q, 3)) for r in F[~(F.favours & (F.q < 0.05))].itertuples()])
# persistence is one deterministic forecast: signed-rank test of the ten seed-level means against its value
rows = []
for k in M8:
    d = A[PROP][k].values - A[PERS][k].values[0]
    rows.append(dict(model=PERS, metric=k, delta=d.mean(), p=wilcoxon(d).pvalue, favours=(d.mean() < 0) if k in LOWER else (d.mean() > 0),
                     seeds_favouring=int(((d < 0) if k in LOWER else (d > 0)).sum())))
FP = pd.DataFrame(rows); FP["q"] = bh(FP.p.values); FP.to_csv(f"{OUT}/pairwise_persistence.csv", index=False)
say("proposed against persistence (value of the single run; q over these eight tests):"); say(FP.round(4).to_string(index=False))

# ------------------------------------------------------------------ G. block-bootstrap intervals
say("\n" + "=" * 30, "G. moving-block bootstrap (block 7 days, 500 resamples per lead), run with the median RMSE")
for n in [PROP, PERS, GBT, "MLP", "LSTM", CLIM]:
    rec = []
    for p in preds[n]:
        o = np.lexsort((p["date"], p["station"])); r = []; a_ = []
        for h in range(H):
            idx = o[p["m_reg"][o, h]]
            r.append(stats_tests.bootstrap_ci(lambda y, yh: float(np.sqrt(np.mean((yh - y) ** 2))), p["y_reg_raw"][idx, h], p["reg_ugl"][idx, h], n_boot=500, block=7, seed=h))
            idx = o[p["m_cls"][o, h] & p["ev_h"][o, h]]
            a_.append(stats_tests.bootstrap_ci(auprc, p["y_cls"][idx, h], p["prob"][idx, h], n_boot=500, block=7, seed=h))
        r = np.nanmean(np.array(r, float), 0); a_ = np.nanmean(np.array(a_, float), 0)
        rec.append(dict(RMSE=r[0], RMSE_lo=r[1], RMSE_hi=r[2], AUPRC=a_[0], AUPRC_lo=a_[1], AUPRC_hi=a_[2]))
    d = pd.DataFrame(rec); m = d.iloc[(d.RMSE - d.RMSE.median()).abs().argsort().iloc[0]]
    say(f"  {n:26s} RMSE {m.RMSE:.2f} [{m.RMSE_lo:.2f}, {m.RMSE_hi:.2f}]   AUPRC {m.AUPRC:.2f} [{m.AUPRC_lo:.2f}, {m.AUPRC_hi:.2f}]")

# ------------------------------------------------------------------ H. Diebold-Mariano
say("\n" + "=" * 30, "H. Diebold-Mariano on squared Chl-a errors, per lead and seed (70 comparisons)")
for n in [PERS, GBT, "MLP", "LSTM", "AM-MTGNN"]:
    better = worse = tot = 0
    for s, p in enumerate(preds[PROP]):
        q = preds[n][s if len(preds[n]) > 1 else 0]; o = np.lexsort((p["date"], p["station"]))
        for h in range(H):
            idx = o[p["m_reg"][o, h] & q["m_reg"][o, h]]
            r = stats_tests.diebold_mariano(p["y_reg_raw"][idx, h], p["reg_ugl"][idx, h], q["reg_ugl"][idx, h], h=h + 1)
            tot += 1; better += int(r["p_value"] < 0.05 and r["mean_loss_diff"] < 0); worse += int(r["p_value"] < 0.05 and r["mean_loss_diff"] > 0)
    say(f"  vs {n:24s} proposed better {better}/{tot} ({better/tot*100:.0f}%)  comparison better {worse}/{tot} ({worse/tot*100:.0f}%)")

# ------------------------------------------------------------------ I. reliability
say("\n" + "=" * 30, "I. reliability across seeds")
rel = []
for n in [x for x in list(MODELS) if x != CLIM and x != REG_ONLY and x in tabs]:
    tl = tabs[n]
    f1 = np.array([t.F1.values for t in tl]); tp = np.array([t.TP.values for t in tl])
    r2 = np.array([t.R2.values for t in tl]); rm = np.array([t.RMSE.values.mean() for t in tl])
    rel.append(dict(model=n, diverged_R2mean_neg=int((r2.mean(1) < 0).sum()) if not np.isnan(r2).all() else np.nan,
                    diverged_rmse_gt_clim=int((rm > A[CLIM].RMSE.iloc[0]).sum()) if not np.isnan(rm).all() else np.nan,
                    diverged_any_R2_lt_m1=int((r2 < -1).any(1).sum()) if not np.isnan(r2).all() else np.nan,
                    failures=int((tp == 0).sum()), f1zero=int((f1 == 0).sum()), seeds_fail=int((tp == 0).any(1).sum()),
                    worst_F1=f1.mean(1).min(), best_F1=f1.mean(1).max(), worst_RMSE=np.nanmax(rm) if not np.isnan(rm).all() else np.nan,
                    best_RMSE=np.nanmin(rm) if not np.isnan(rm).all() else np.nan))
R = pd.DataFrame(rel); R.to_csv(f"{OUT}/reliability.csv", index=False); say(R.round(3).to_string(index=False))
for n in (PROP, CLS_ONLY, GBT, "GRU"):
    if n in tabs:
        tp = np.array([t.TP.values for t in tabs[n]])
        say(f"  {n}: failures by lead {list((tp == 0).sum(0))}  by seed {list((tp == 0).sum(1))}")

# ------------------------------------------------------------------ J. ablation (reference = 27-node model with all components)
say("\n" + "=" * 30, "J. ablation; reference = all components (27-node input); differences = row - reference, mean over seeds")


def val_best(base, fmt, n=10):
    return np.array([max(json.load(open(f"{base}/{fmt.format(s)}/history.json"))["val_score"]) for s in range(n)])


def sel_epoch(base, fmt, n=10):
    return [int(np.argmax(json.load(open(f"{base}/{fmt.format(s)}/history.json"))["val_score"])) + 1 for s in range(n)]


ref = A[SPATIAL]; vref = val_best(*MODELS[SPATIAL][:2])
say(f"reference: RMSE {ref.RMSE.median():.3f} (s.d. {ref.RMSE.std(ddof=1):.3f})  F1 {ref.F1.median():.3f}  AUPRC {ref.AUPRC.median():.3f}  PeakRMSE {ref.PeakRMSE.median():.3f} R2 {ref.R2.median():.3f} MCC {ref.MCC.median():.3f} TSS {ref.TSS.median():.3f}; validation S median {np.median(vref):.3f}")
J = [("without spatial extension (final)", A[PROP], val_best(*MODELS[PROP][:2]))]
for n, (base, fmt, k, lt) in ABLATION.items():
    J.append((n, seed_means(tabs_abl[n], METS + ["TA1"]), val_best(base, fmt)))
for n, sm, vb in J:
    out = [f"{n:34s}"]
    for k in ("RMSE", "F1", "AUPRC", "PeakRMSE", "R2", "MCC", "TSS"):
        d = sm[k].values - ref[k].values
        out.append(f"{k} {sm[k].median():.3f} d {d.mean():+.3f} p {wilcoxon(sm[k].values, ref[k].values).pvalue:.3f}")
    dv = vb - vref
    out.append(f"RMSE s.d. {sm.RMSE.std(ddof=1):.3f} | val S {np.median(vb):.3f} dS {dv.mean():+.3f} p {wilcoxon(vb, vref).pvalue:.3f}")
    say("  ".join(out))
say("selected epochs, proposed:", sel_epoch(*MODELS[PROP][:2]), " reference:", sel_epoch(*MODELS[SPATIAL][:2]))
for n, pl in abl.items():
    t = tabs_abl[n][0]; say(f"  {n}: test samples {len(pl[0]['m_cls'])}, regression samples D+1 {int(t.n_reg.iloc[0])}, event-adjacent {int(t.n_ea.iloc[0])} (pos {int(t.pos_ea.iloc[0])})")
say("parameters:", {n: json.load(open(f"{base}/{fmt.format(0)}/metrics.json")).get("n_params") for n, (base, fmt, k, lt) in {**MODELS, **ABLATION}.items() if os.path.exists(f"{base}/{fmt.format(0)}/metrics.json")})
LOG.close()
