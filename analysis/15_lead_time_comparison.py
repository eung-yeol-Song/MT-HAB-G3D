"""Lead-time comparison of all models (manuscript Section 4.4) and the operating
characteristics at D+1, D+4 and D+7 (extended tab:operating).

Same conventions as 10_manuscript_tables.py: red-tide metrics on the target-anchored
event-adjacent subset with the validation-selected threshold of each lead time, Chl-a
metrics on the full-year timeline, value = median over seeds.
Output: $MTHAB_ANALYSIS_OUT/lead_time_medians.csv, lead_time_ranks.csv,
        operating_by_lead.tex, lead_time_key_numbers.txt
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from scipy.stats import wilcoxon

ev_h = np.load(f"{OUT}/event_adj_per_horizon.npy")
preds = load_all()
b = load_bundle(BUNDLE_9)
PROP = "MT-HAB-G3D (proposed)"
ROWS = [n for n in MODELS if n in preds and n not in DEAD_HEAD and "spatial" not in n]
METRICS = [("RMSE", False), ("R2", True), ("PeakRMSE", False), ("AUPRC", True), ("F1", True), ("MCC", True), ("TSS", True)]
key = open(f"{OUT}/lead_time_key_numbers.txt", "w")


def per_seed_h(plist, metric):
    out = []
    for p in plist:
        v = []
        for h in range(H):
            if metric in ("RMSE", "R2", "PeakRMSE", "TA1"):
                mr = p["m_reg"][:, h]; v.append(reg_metrics(p["y_reg_raw"][mr, h], p["reg_ugl"][mr, h])[metric])
            else:
                m = p["m_cls"][:, h] & ev_h[:, h]; v.append(cls_metrics(p["y_cls"][m, h], p["prob"][m, h], p["thr"][h])[metric])
        out.append(v)
    return np.array(out)


# ---------------------------------------------------------------- medians and ranks per lead time
recs, ranks = [], []
seedvals = {}
for metric, hi in METRICS:
    med = {}
    for n in ROWS:
        a = per_seed_h(preds[n], metric); seedvals[(n, metric)] = a
        med[n] = np.median(a, 0)
        recs.append(dict(metric=metric, model=n, **{f"D+{h+1}": med[n][h] for h in range(H)}))
    for h in range(H):
        order = sorted(ROWS, key=lambda n: -med[n][h] if hi else med[n][h])
        trained = [n for n in order if n not in ("Persistence", "Day-of-year climatology")]
        ranks.append(dict(metric=metric, lead=f"D+{h+1}", proposed=med[PROP][h],
                          rank_all=order.index(PROP) + 1, n_all=len(order),
                          rank_trained=trained.index(PROP) + 1, n_trained=len(trained),
                          best=order[0], best_value=med[order[0]][h],
                          second=order[1], second_value=med[order[1]][h]))
pd.DataFrame(recs).to_csv(f"{OUT}/lead_time_medians.csv", index=False)
rk = pd.DataFrame(ranks); rk.to_csv(f"{OUT}/lead_time_ranks.csv", index=False)
for metric, _ in METRICS:
    r = rk[rk.metric == metric]
    key.write(f"{metric}: proposed rank among {int(r.n_all.iloc[0])} rows per lead = {r.rank_all.tolist()}; "
              f"among {int(r.n_trained.iloc[0])} trained = {r.rank_trained.tolist()}\n")
    key.write("   proposed " + ", ".join(f"{v:.3f}" for v in r.proposed) + "\n")
    key.write("   best     " + ", ".join(f"{m} {v:.3f}" for m, v in zip(r.best, r.best_value)) + "\n")
    key.write("   second   " + ", ".join(f"{m} {v:.3f}" for m, v in zip(r["second"], r.second_value)) + "\n")

# seed-paired Wilcoxon of the proposed model against every trained row, per lead time
key.write("\nPer-lead seed-paired Wilcoxon, proposed vs model (p; sign of median difference proposed - model)\n")
for metric, hi in METRICS:
    for n in ROWS:
        if n == PROP or len(preds[n]) < 10:
            continue
        cells = []
        for h in range(H):
            d = seedvals[(PROP, metric)][:, h] - seedvals[(n, metric)][:, h]
            p = wilcoxon(d).pvalue if np.any(d != 0) else np.nan
            cells.append(f"{np.median(d):+.3f} (p={p:.3f})")
        key.write(f"  {metric:8s} vs {n:26s} " + "  ".join(cells) + "\n")

# ---------------------------------------------------------------- operating characteristics
RT = NODE_VARS.index("redtide"); tei = np.where(b["split"] == "test")[0]
ref = preds[PROP][0]
rt_last = b["X"][tei, -1, RT, 0]
pers = dict(prob=np.repeat(rt_last[:, None], H, 1), y_cls=ref["y_cls"], m_cls=ref["m_cls"],
            station=ref["station"], date=ref["date"], thr=np.full(H, 0.5))
rows3 = [("Persistence", [pers])] + [(n, preds[n]) for n in
        ["Day-of-year climatology", "Gradient-boosted trees", "MLP", "LSTM", "Dilated TCN", PROP] if n in preds]
tex = open(f"{OUT}/operating_by_lead.tex", "w")
for h in (0, 3, 6):
    tex.write(f"% ---- D+{h+1}  (station-months {station_months(ref, h)})\n")
    for n, pl in rows3:
        v = []
        for p in pl:
            me = p["m_cls"][:, h] & ev_h[:, h]; c = cls_metrics(p["y_cls"][me, h], p["prob"][me, h], p["thr"][h])
            mf = p["m_cls"][:, h]; cf = cls_metrics(p["y_cls"][mf, h], p["prob"][mf, h], p["thr"][h])
            v.append([c["TP"], c["n_pos"], c["POD"], c["FAR"], c["CSI"], cf["FP"] / station_months(p, h), cf["FP"], cf["TP"],
                      c["TP"] + c["FP"]])
        a = np.array(v, float)
        # FAR is undefined for a run that issues no alert in the subset: median over the runs that do,
        # and "---" when the median number of alerts in the subset is zero
        n_alert = int(np.isfinite(a[:, 3]).sum())
        farm = "---" if np.median(a[:, 8]) == 0 else f"{np.nanmedian(a[:, 3]):.3f}"
        tex.write(f"{n} & {np.median(a[:,0]):g}/{np.median(a[:,1]):.0f} & {np.median(a[:,2]):.3f} & {farm} & "
                  f"{np.median(a[:,4]):.3f} & {np.median(a[:,5]):.2f} \\\\\n")
        key.write(f"Operating D+{h+1} {n}: TP {np.median(a[:,0]):.1f}/{np.median(a[:,1]):.0f} POD {np.median(a[:,2]):.3f} "
                  f"FAR {farm} [{n_alert}/{len(a)} runs alert in the subset; median alerts {np.median(a[:,8]):.1f}] "
                  f"CSI {np.median(a[:,4]):.3f} FA/station-month {np.median(a[:,5]):.3f} (FP full-year {np.median(a[:,6]):.1f}, "
                  f"TP full-year {np.median(a[:,7]):.1f}; station-months {station_months(ref, h)})\n")
tex.close(); key.close()
print(open(f"{OUT}/operating_by_lead.tex").read())
