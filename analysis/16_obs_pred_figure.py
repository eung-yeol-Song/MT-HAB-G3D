"""Main-text figure: observed versus predicted values of both indicators.

  (a, c) observed and predicted Chl-a (D+1, D+7) at two stations of the 2020 test year
  (b, d) predicted red-tide probability (D+1, D+7) at the same stations, with the
         validation-selected thresholds and the reported red-tide days
  (e)    observed versus predicted Chl-a, all stations, D+1 and D+7
  (f)    precision-recall curves on the event-adjacent subset, D+1 and D+7
Predictions are the per-sample median over the ten seeds, as in 04_figures_table6.py.
Writes Fig_obs_pred.pdf/.png to $MTHAB_FIG_OUT (default: $MTHAB_ANALYSIS_OUT).
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.metrics import precision_recall_curve

FIG = os.environ.get("MTHAB_FIG_OUT", OUT); os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
PICK = os.environ.get("MTHAB_FIG_STATIONS", "광양적량,마산삼귀").split(",")

b = load_bundle(BUNDLE_9); stations = list(b["stations"])
P = load_all(["MT-HAB-G3D (proposed)", "Day-of-year climatology"], verbose=False)
mt = P["MT-HAB-G3D (proposed)"]; ref = mt[0]
ev_h = np.load(f"{OUT}/event_adj_per_horizon.npy")
df = load_daily(); d20 = df[df.year == 2020]
prob_med = np.median(np.stack([p["prob"] for p in mt]), 0)
reg_med = np.median(np.stack([p["reg_ugl"] for p in mt]), 0)
thr_med = np.median(np.stack([p["thr"] for p in mt]), 0)
LEADS = [(0, "tab:blue", "-"), (6, "tab:red", "--")]


def gaps(t, v):
    """Break a line where consecutive target days are more than one day apart."""
    t = np.asarray(t).astype("datetime64[h]"); v = np.asarray(v, float)
    cut = np.where(np.diff(t) > np.timedelta64(24, "h"))[0] + 1
    return np.insert(t, cut, t[cut - 1] + np.timedelta64(12, "h")), np.insert(v, cut, np.nan)


fig = plt.figure(figsize=(7.4, 6.6))
gs = fig.add_gridspec(4, 2, width_ratios=[2.5, 1], height_ratios=[1.25, 0.9, 1.25, 0.9], hspace=0.55, wspace=0.28)
xlim = (np.datetime64("2020-01-01"), np.datetime64("2020-12-31"))
for r, s in enumerate(PICK):
    si = stations.index(s); m = ref["station"] == si
    dd = d20[d20.station == s].sort_values("date")
    pos = dd[dd.redtide_30km == 1].date
    ax = fig.add_subplot(gs[2 * r, 0]); axp = fig.add_subplot(gs[2 * r + 1, 0], sharex=ax)
    ax.plot(dd.date, dd.chl, color="0.2", lw=0.9, label="observed")
    for h, c, ls in LEADS:
        tgt = ref["date"][m] + np.timedelta64(h, "D"); ok = ref["m_reg"][m, h]
        ax.plot(*gaps(tgt[ok], reg_med[m, h][ok]), color=c, lw=0.9, ls=ls, label=f"predicted, D+{h+1}")
        okc = ref["m_cls"][m, h]
        axp.plot(*gaps(tgt[okc], prob_med[m, h][okc]), color=c, lw=0.9, ls=ls, label=f"predicted, D+{h+1}")
        axp.axhline(thr_med[h], color=c, lw=0.6, ls=":")
    for a_ in (ax, axp):
        for d in pos:
            a_.axvspan(d - pd.Timedelta(hours=12), d + pd.Timedelta(hours=12), color="orange", alpha=0.35, lw=0)
    ax.set_ylabel("Chl-a ($\\mu$g L$^{-1}$)"); axp.set_ylabel("P(red tide)")
    ax.set_title(f"({'ac'[r]}) {EN[s]}: Chl-a", loc="left", fontsize=8)
    axp.set_title(f"({'bd'[r]}) {EN[s]}: red-tide probability", loc="left", fontsize=8)
    axp.set_ylim(0, max(0.5, float(np.nanmax(prob_med[m][:, [0, 6]])) * 1.1))
    ax.set_xlim(*xlim); axp.xaxis.set_major_formatter(mdates.DateFormatter("%b")); plt.setp(ax.get_xticklabels(), visible=False)
    if r == 0:
        hd, lb = ax.get_legend_handles_labels()
        ax.legend(hd + [plt.Rectangle((0, 0), 1, 1, color="orange", alpha=0.35)], lb + ["reported red tide"], ncol=4, fontsize=6.5,
                  loc="lower left", bbox_to_anchor=(0.0, 1.14), frameon=False, handlelength=1.6, columnspacing=1.0, borderaxespad=0)
        axp.text(0.01, 0.93, "dotted: validation-selected thresholds", transform=axp.transAxes, ha="left", va="top", fontsize=6.5)

# (e) observed vs predicted Chl-a, all stations
ax = fig.add_subplot(gs[0:2, 1])
for h, c, _ in LEADS:
    ok = ref["m_reg"][:, h]
    ax.scatter(ref["y_reg_raw"][ok, h], reg_med[ok, h], s=3, alpha=0.3, color=c, label=f"D+{h+1}", rasterized=True)
ok = ref["m_reg"][:, 0]; q = np.quantile(ref["y_reg_raw"][ok, 0], 0.9)
ax.plot([0, 60], [0, 60], "k:", lw=0.8); ax.axvline(q, color="0.4", lw=0.6, ls="--")
ax.text(q + 1.5, 56, "upper decile", color="0.3", fontsize=6.5)
ax.set_xlim(0, 60); ax.set_ylim(0, 60); ax.set_aspect("equal")
ax.set_xlabel("observed Chl-a ($\\mu$g L$^{-1}$)"); ax.set_ylabel("predicted Chl-a ($\\mu$g L$^{-1}$)")
ax.set_title("(e) Chl-a, all stations", loc="left", fontsize=8); ax.legend(fontsize=6.5, loc="lower right", frameon=False, markerscale=2.5)

# (f) precision-recall on the event-adjacent subset
ax = fig.add_subplot(gs[2:4, 1])
for h, c, ls in LEADS:
    m = ref["m_cls"][:, h] & ev_h[:, h]; y = ref["y_cls"][m, h]
    pr, rc, _ = precision_recall_curve(y, prob_med[m, h]); ax.step(rc, pr, where="post", color=c, lw=1.0, ls=ls, label=f"MT-HAB-G3D, D+{h+1}")
cl = P["Day-of-year climatology"][0]
m = cl["m_cls"][:, 0] & ev_h[:, 0]; y = cl["y_cls"][m, 0]
pr, rc, _ = precision_recall_curve(y, cl["prob"][m, 0]); ax.step(rc, pr, where="post", color="0.5", lw=0.9, label="climatology, D+1")
ax.axhline(y.mean(), color="k", ls=":", lw=0.7); ax.text(0.98, y.mean() - 0.045, "prevalence", fontsize=6.5, ha="right")
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xlabel("recall (POD)"); ax.set_ylabel("precision (1 $-$ FAR)")
ax.set_title("(f) red tide, event-adjacent days", loc="left", fontsize=8); ax.legend(fontsize=6.5, loc="upper right", frameon=False)

fig.savefig(f"{FIG}/Fig_obs_pred.pdf", bbox_inches="tight", dpi=300); fig.savefig(f"{FIG}/Fig_obs_pred.png", dpi=200, bbox_inches="tight")

# numbers quoted with the figure
with open(f"{OUT}/obs_pred_figure_numbers.txt", "w") as key:
    for s in PICK:
        si = stations.index(s); m = ref["station"] == si
        dd = d20[d20.station == s]
        key.write(f"{EN[s]}: reported red-tide days 2020 = {int((dd.redtide_30km == 1).sum())}; observed Chl-a max {dd.chl.max():.1f}\n")
        for h in (0, 6):
            ok = ref["m_reg"][m, h]; r_ = reg_metrics(ref["y_reg_raw"][m, h][ok], reg_med[m, h][ok])
            okc = ref["m_cls"][m, h]; y = ref["y_cls"][m, h][okc]; pp = prob_med[m, h][okc]
            al = pp >= thr_med[h]
            key.write(f"   D+{h+1}: n_reg {int(ok.sum())} RMSE {r_['RMSE']:.2f} R2 {r_['R2']:.2f} | labelled {int(okc.sum())} pos {int(y.sum())} "
                      f"alerts(seed-median prob >= median thr {thr_med[h]:.3f}) {int(al.sum())} TP {int((al & (y == 1)).sum())} "
                      f"| median P on positive days {np.median(pp[y == 1]) if y.sum() else float('nan'):.3f}, on negative days {np.median(pp[y == 0]):.3f}\n")
    for h in (0, 6):
        ok = ref["m_reg"][:, h]; y = ref["y_reg_raw"][ok, h]; yh = reg_med[ok, h]; pk = y >= np.quantile(y, 0.9)
        key.write(f"pooled D+{h+1}: seed-median prediction RMSE {reg_metrics(y, yh)['RMSE']:.2f}; mean bias all {np.mean(yh - y):+.2f}, "
                  f"upper decile (obs >= {np.quantile(y, 0.9):.1f}) {np.mean(yh[pk] - y[pk]):+.2f}\n")
        m = ref["m_cls"][:, h] & ev_h[:, h]; yc = ref["y_cls"][m, h]
        key.write(f"event-adjacent D+{h+1}: n {int(m.sum())} pos {int(yc.sum())} AP(seed-median prob) {auprc(yc, prob_med[m, h]):.3f} "
                  f"median P pos {np.median(prob_med[m, h][yc == 1]):.3f} neg {np.median(prob_med[m, h][yc == 0]):.3f}\n")
print(open(f"{OUT}/obs_pred_figure_numbers.txt").read())

# precision-recall detail and station maxima quoted in the text
with open(f"{OUT}/obs_pred_figure_numbers.txt", "a") as key:
    for h in (0, 6):
        m = ref["m_cls"][:, h] & ev_h[:, h]; y = ref["y_cls"][m, h]; o = np.argsort(-prob_med[m, h])
        tp = np.cumsum(y[o]); k = np.arange(1, len(o) + 1)
        key.write(f"PR D+{h+1} (event-adjacent, seed-median prob): " + "; ".join(
            f"top {n}: precision {tp[n-1]/n:.2f} recall {tp[n-1]/y.sum():.2f}" for n in (5, 8, 10, 15, 20, 30, 40)) + "\n")
    for s in PICK:
        si = stations.index(s); m = ref["station"] == si
        key.write(f"{EN[s]}: max seed-median P D+1 {np.nanmax(prob_med[m, 0][ref['m_cls'][m, 0]]):.3f}, D+7 {np.nanmax(prob_med[m, 6][ref['m_cls'][m, 6]]):.3f}\n")
    tr = df[df.year <= 2018]; ok = tr.chl.notna() & tr.redtide_30km.isin([0, 1])
    key.write(f"training years: Pearson r(Chl-a, red-tide label) {np.corrcoef(tr.chl[ok], tr.redtide_30km[ok])[0, 1]:.3f}, "
              f"r(log1p Chl-a, label) {np.corrcoef(np.log1p(tr.chl[ok].clip(lower=0)), tr.redtide_30km[ok])[0, 1]:.3f}, n {int(ok.sum())}; "
              f"median Chl-a on positive days {tr.chl[ok & (tr.redtide_30km == 1)].median():.2f}, on negative days {tr.chl[ok & (tr.redtide_30km == 0)].median():.2f}\n")
print(open(f"{OUT}/obs_pred_figure_numbers.txt").read())
