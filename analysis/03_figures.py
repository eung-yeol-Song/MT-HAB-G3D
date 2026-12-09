"""Figures of the 19,566-window experiment (stored runs; loaders in loaders.py).
  Fig_obs_pred  observed and predicted Chl-a and red-tide occurrence (two stations, pooled scatter, precision-recall)
  Fig_lead_time       lead-time dependence: Chl-a RMSE, event-adjacent AUPRC and F1
  Fig_significance    significance grid (persistence and 12 comparison rows x 8 metrics; reads pairwise_persistence.csv
                      and pairwise_wilcoxon.csv of 02_manuscript_numbers.py, which has to run first)
  Fig_components      component analysis as paired differences from the reference with all components
  Fig_variable_graph  variable graph of the nine input nodes
Writes PDF+PNG to $MTHAB_FIG_OUT (default outputs/figures) and obs_pred_figure_numbers.txt to the analysis folder.
Run from the repository root:  python analysis/03_figures.py"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loaders import *
from scipy.stats import wilcoxon
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Rectangle
from sklearn.metrics import precision_recall_curve

FIG = os.environ.get("MTHAB_FIG_OUT", "outputs/figures"); os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
PICK = os.environ.get("MTHAB_FIG_STATIONS", "광양적량,마산삼귀").split(",")
preds, b = load_all(verbose=False)
stations = b["stations"]; mt = preds[PROP]; ref = mt[0]; ev_h = ref["ev_h"]
HZ = np.arange(1, H + 1)


def save(fig, name, **kw):
    fig.savefig(f"{FIG}/{name}.pdf", **kw); fig.savefig(f"{FIG}/{name}.png", dpi=200, **kw); plt.close(fig)


def by_h(plist, metric):
    """array (runs x H): Chl-a metrics on the full-year timeline, red-tide metrics on the event-adjacent subset."""
    out = []
    for p in plist:
        v = []
        for h in range(H):
            if metric in ("RMSE", "R2", "PeakRMSE", "TA1"):
                mr = p["m_reg"][:, h]; v.append(reg_metrics(p["y_reg_raw"][mr, h], p["reg_ugl"][mr, h])[metric])
            else:
                m = p["m_cls"][:, h] & p["ev_h"][:, h]; v.append(cls_metrics(p["y_cls"][m, h], p["prob"][m, h], p["thr"][h])[metric])
        out.append(v)
    return np.array(out)


# ---------------------------------------------------------------- Fig_obs_pred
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
    ax.set_ylabel("Chl-a ($\\mu$g/L)"); axp.set_ylabel("P(red tide)")
    ax.set_title(f"({'ac'[r]}) {EN[s]}: Chl-a", loc="left", fontsize=8)
    axp.set_title(f"({'bd'[r]}) {EN[s]}: red-tide probability", loc="left", fontsize=8)
    axp.set_ylim(0, max(0.5, float(np.nanmax(prob_med[m][:, [0, 6]])) * 1.1))
    ax.set_xlim(*xlim); axp.xaxis.set_major_formatter(mdates.DateFormatter("%b")); plt.setp(ax.get_xticklabels(), visible=False)
    if r == 0:
        hd, lb = ax.get_legend_handles_labels()
        ax.legend(hd + [plt.Rectangle((0, 0), 1, 1, color="orange", alpha=0.35)], lb + ["reported red tide"], ncol=4, fontsize=6.5,
                  loc="lower left", bbox_to_anchor=(0.0, 1.14), frameon=False, handlelength=1.6, columnspacing=1.0, borderaxespad=0)
        axp.text(0.01, 0.93, "dotted: validation-selected thresholds", transform=axp.transAxes, ha="left", va="top", fontsize=6.5)

ax = fig.add_subplot(gs[0:2, 1])
for h, c, _ in LEADS:
    ok = ref["m_reg"][:, h]
    ax.scatter(ref["y_reg_raw"][ok, h], reg_med[ok, h], s=3, alpha=0.3, color=c, label=f"D+{h+1}", rasterized=True)
ok = ref["m_reg"][:, 0]; q = np.quantile(ref["y_reg_raw"][ok, 0], 0.9)
ax.plot([0, 60], [0, 60], "k:", lw=0.8); ax.axvline(q, color="0.4", lw=0.6, ls="--")
ax.text(q + 1.5, 56, "upper decile", color="0.3", fontsize=6.5)
ax.set_xlim(0, 60); ax.set_ylim(0, 60); ax.set_aspect("equal")
ax.set_xlabel("observed Chl-a ($\\mu$g/L)"); ax.set_ylabel("predicted Chl-a ($\\mu$g/L)")
ax.set_title("(e) Chl-a, all stations", loc="left", fontsize=8); ax.legend(fontsize=6.5, loc="lower right", frameon=False, markerscale=2.5)

ax = fig.add_subplot(gs[2:4, 1])
for h, c, ls in LEADS:
    m = ref["m_cls"][:, h] & ev_h[:, h]; y = ref["y_cls"][m, h]
    pr, rc, _ = precision_recall_curve(y, prob_med[m, h]); ax.step(rc, pr, where="post", color=c, lw=1.0, ls=ls, label=f"MT-HAB-G3D, D+{h+1}")
cl = preds[CLIM][0]
m = cl["m_cls"][:, 0] & ev_h[:, 0]; y = cl["y_cls"][m, 0]
pr, rc, _ = precision_recall_curve(y, cl["prob"][m, 0]); ax.step(rc, pr, where="post", color="0.5", lw=0.9, label="climatology, D+1")
ax.axhline(y.mean(), color="k", ls=":", lw=0.7); ax.text(0.98, y.mean() - 0.045, "prevalence", fontsize=6.5, ha="right")
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xlabel("recall (POD)"); ax.set_ylabel("precision (1 $-$ FAR)")
ax.set_title("(f) red tide, event-adjacent days", loc="left", fontsize=8); ax.legend(fontsize=6.5, loc="upper right", frameon=False)
fig.savefig(f"{FIG}/Fig_obs_pred.pdf", bbox_inches="tight", dpi=300); fig.savefig(f"{FIG}/Fig_obs_pred.png", dpi=200, bbox_inches="tight"); plt.close(fig)

with open(f"{OUT}/obs_pred_figure_numbers.txt", "w") as key:
    key.write("median validation-selected thresholds per lead: " + " ".join(f"{t:.3f}" for t in thr_med) + "\n")
    for s in PICK:
        si = stations.index(s); m = ref["station"] == si
        dd = d20[d20.station == s]
        key.write(f"{EN[s]}: reported red-tide days 2020 = {int((dd.redtide_30km == 1).sum())}; observed Chl-a max {dd.chl.max():.1f}; "
                  f"max seed-median P D+1 {np.nanmax(prob_med[m, 0][ref['m_cls'][m, 0]]):.3f}, D+7 {np.nanmax(prob_med[m, 6][ref['m_cls'][m, 6]]):.3f}\n")
        for h in (0, 6):
            ok = ref["m_reg"][m, h]; r_ = reg_metrics(ref["y_reg_raw"][m, h][ok], reg_med[m, h][ok])
            okc = ref["m_cls"][m, h]; y = ref["y_cls"][m, h][okc]; pp = prob_med[m, h][okc]
            al = pp >= thr_med[h]
            key.write(f"   D+{h+1}: n_reg {int(ok.sum())} RMSE {r_['RMSE']:.2f} R2 {r_['R2']:.2f} | labelled {int(okc.sum())} pos {int(y.sum())} "
                      f"alerts(seed-median prob >= median thr {thr_med[h]:.3f}) {int(al.sum())} TP {int((al & (y == 1)).sum())} "
                      f"| median P on positive days {np.median(pp[y == 1]) if y.sum() else float('nan'):.3f}, on negative days {np.median(pp[y == 0]):.3f}\n")
    for h in (0, 6):
        ok = ref["m_reg"][:, h]; y = ref["y_reg_raw"][ok, h]; yh = reg_med[ok, h]; pk = y >= np.quantile(y, 0.9)
        key.write(f"pooled D+{h+1}: seed-median prediction RMSE {reg_metrics(y, yh)['RMSE']:.2f} R2 {reg_metrics(y, yh)['R2']:.2f}; mean bias all {np.mean(yh - y):+.2f}, "
                  f"upper decile (obs >= {np.quantile(y, 0.9):.1f}) {np.mean(yh[pk] - y[pk]):+.2f}; predictions above 30 ug/L {int((yh > 30).sum())}\n")
        m = ref["m_cls"][:, h] & ev_h[:, h]; yc = ref["y_cls"][m, h]; o = np.argsort(-prob_med[m, h]); tp = np.cumsum(yc[o])
        key.write(f"event-adjacent D+{h+1}: n {int(m.sum())} pos {int(yc.sum())} AP(seed-median prob) {auprc(yc, prob_med[m, h]):.3f} "
                  f"median P pos {np.median(prob_med[m, h][yc == 1]):.3f} neg {np.median(prob_med[m, h][yc == 0]):.3f}; "
                  + "; ".join(f"top {n}: precision {tp[n-1]/n:.2f} recall {tp[n-1]/yc.sum():.2f}" for n in (5, 8, 10, 15, 20, 30, 40)) + "\n")
    m = cl["m_cls"][:, 0] & ev_h[:, 0]
    key.write(f"climatology D+1 event-adjacent AP {auprc(cl['y_cls'][m, 0], cl['prob'][m, 0]):.3f}\n")
print(open(f"{OUT}/obs_pred_figure_numbers.txt").read())

# ---------------------------------------------------------------- Fig_lead_time
SHOW = [(PROP, "tab:red", "-", "o"), (GBT, "tab:green", "-", "s"), ("MLP", "tab:blue", "-", "^"), ("LSTM", "tab:purple", "--", "v"), (CLIM, "0.45", ":", "d")]
fig, axes = plt.subplots(1, 3, figsize=(11, 3.3))
panels = [("RMSE", "(a) Chl-$a$ RMSE, full-year timeline (µg/L)"), ("AUPRC", "(b) red-tide AUPRC, event-adjacent subset"), ("F1", "(c) red-tide F1, event-adjacent subset")]
gbt = {m: by_h(preds[GBT], m) for m, _ in panels}
for ax, (metric, title) in zip(axes, panels):
    for name, c, ls, mk in SHOW:
        v = by_h(preds[name], metric); med = np.median(v, 0)
        ax.plot(HZ, med, color=c, ls=ls, marker=mk, ms=3.5, lw=1.1, label=name)
        if name == PROP:
            ax.fill_between(HZ, np.quantile(v, .25, 0), np.quantile(v, .75, 0), color=c, alpha=0.15, lw=0)
            for h in range(H):   # two-sided seed-paired Wilcoxon against gradient-boosted trees
                if np.allclose(v[:, h] - gbt[metric][:, h], 0): continue
                p = wilcoxon(v[:, h], gbt[metric][:, h]).pvalue
                if p < 0.05:
                    better = (med[h] < np.median(gbt[metric][:, h])) if metric == "RMSE" else (med[h] > np.median(gbt[metric][:, h]))
                    off = (0, 6 if metric != "RMSE" else -11) if better else ((-9, 3) if metric == "RMSE" else (0, -11))
                    ax.annotate("*" if better else "○", (HZ[h], med[h]), textcoords="offset points", xytext=off,
                                ha="center", fontsize=9 if better else 7, color="tab:red" if better else "tab:green")
    ax.plot(HZ, by_h(preds[PERS], metric)[0], color="k", ls="-.", marker="x", ms=3.5, lw=0.9, label="Persistence")
    ax.set_title(title, fontsize=8, loc="left"); ax.set_xlabel("lead time (days)"); ax.set_xticks(HZ); ax.set_xticklabels([f"D+{h}" for h in HZ])
axes[0].legend(fontsize=6.5, loc="lower right", frameon=False)
fig.tight_layout(); save(fig, "Fig_lead_time")

# ---------------------------------------------------------------- Fig_significance
t5 = pd.concat([pd.read_csv(f"{OUT}/pairwise_persistence.csv"), pd.read_csv(f"{OUT}/pairwise_wilcoxon.csv")], ignore_index=True)
ROWS = [PERS] + [n for n in TRAINED if n != PROP] + [SPATIAL]
METS = ["RMSE", "PeakRMSE", "R2", "F1", "AUPRC", "MCC", "TSS", "acc"]
LABM = ["RMSE", "Peak\nRMSE", "$R^2$", "$F_1$", "AUPRC", "MCC", "TSS", "Accuracy"]
STY = dict(f=dict(facecolor="0.07"), n=dict(facecolor="white"), a=dict(facecolor="white", hatch="xxxx"))
BW, BH_, cnt = 0.68, 0.7, dict(f=0, fb=0, a=0, n=0)
with plt.rc_context({"font.family": "serif", "mathtext.fontset": "dejavuserif", "hatch.linewidth": 0.6}):
    fig, ax = plt.subplots(figsize=(6.2, 4.9))
    for i, r in enumerate(ROWS):
        for j, m in enumerate(METS):
            g = t5[(t5.model == r) & (t5.metric == m)].iloc[0]; sig = g.p < 0.05
            if r != PERS:   # the 96 seed-paired tests of the trained rows
                cnt["n"] += 1; cnt["f"] += int(sig and g.favours); cnt["fb"] += int(g.q < 0.05 and g.favours); cnt["a"] += int(sig and not g.favours)
            kind = ("f" if g.favours else "a") if sig else "n"
            ax.add_patch(Rectangle((j + (1 - BW) / 2, len(ROWS) - 1 - i + (1 - BH_) / 2), BW, BH_, edgecolor="k", lw=0.6, **STY[kind]))
    ax.set_xlim(0, len(METS)); ax.set_ylim(0, len(ROWS))
    ax.set_xticks(np.arange(len(METS)) + 0.5); ax.set_xticklabels(LABM, fontsize=8)
    ax.set_yticks(np.arange(len(ROWS)) + 0.5); ax.set_yticklabels([r.replace(SPATIAL, "+ spatial extension") for r in ROWS[::-1]], fontsize=8)
    for s_ in ax.spines.values(): s_.set_visible(False)
    ax.tick_params(length=0)
    hs = [Rectangle((0, 0), 1, 1, edgecolor="k", lw=0.6, **STY[k]) for k in ("f", "n", "a")]
    ax.legend(hs, ["proposed better ($p<0.05$)", "no significant difference", "proposed worse ($p<0.05$)"],
              fontsize=8.5, loc="upper center", bbox_to_anchor=(0.42, -0.11), frameon=False, ncol=3, handlelength=1.2, handleheight=1.0, columnspacing=1.4)
    fig.tight_layout(); save(fig, "Fig_significance", bbox_inches="tight")
print("Fig_significance counts (trained rows)", cnt)

# ---------------------------------------------------------------- Fig_components (differences from the reference with all components)
abl = load_rows(ABLATION, verbose=False)
ABLROWS = [(preds[PROP], "$-$ spatial extension (final)", False), (abl["without station embedding"], "$-$ station embedding", False),
           (abl["without log target"], "$-$ $\\log(1+y)$ target", False), (abl["window T=5"], "$T=5$ window$^{\\ddagger}$", True)]
refv = {m: by_h(preds[SPATIAL], m).mean(1) for m in ["RMSE", "AUPRC", "F1"]}
fig, axes = plt.subplots(1, 3, figsize=(11, 2.4), sharey=True)
for ax, (metric, lab) in zip(axes, [("RMSE", "$\\Delta$ Chl-$a$ RMSE (µg/L)"), ("AUPRC", "$\\Delta$ event-adjacent AUPRC"), ("F1", "$\\Delta$ event-adjacent F1")]):
    for i, (pl, name, other_set) in enumerate(ABLROWS):
        d = by_h(pl, metric).mean(1) - refv[metric]; p = wilcoxon(d).pvalue; y = len(ABLROWS) - 1 - i
        ax.scatter(d, np.full(len(d), y) + np.random.default_rng(0).uniform(-0.18, 0.18, len(d)), s=9, color="0.6", alpha=0.7, lw=0)
        ax.plot([np.quantile(d, .25), np.quantile(d, .75)], [y, y], color="k", lw=2)
        ax.scatter([np.median(d)], [y], s=40, facecolor="white" if other_set else ("tab:red" if p < 0.05 else "k"), edgecolor="k", zorder=3)
        ax.annotate(f"{np.median(d):+.3f}  (p={p:.3f})", (np.median(d), y), textcoords="offset points", xytext=(0, 7), fontsize=6, ha="center",
                    color="tab:red" if p < 0.05 else "0.25")
    ax.axvline(0, color="k", ls="--", lw=0.8); ax.set_xlabel(lab); ax.set_ylim(-0.6, len(ABLROWS) - 0.2)
axes[0].set_yticks(range(len(ABLROWS))); axes[0].set_yticklabels([n for _, n, _ in ABLROWS][::-1], fontsize=7)
fig.suptitle("Seed-paired difference from the reference with all components (10 seeds; dots = seeds, bar = IQR, marker = median; red = $p<0.05$)", fontsize=8)
fig.tight_layout(); save(fig, "Fig_components")

# ---------------------------------------------------------------- Fig_variable_graph
LAB = ["EC", "Temp", "pH", "DO", "Turb", "Sal", "Chl-a", "COD", "Red tide"]
W, A = np.asarray(b["W"], float).copy(), np.asarray(b["A"], float).copy(); np.fill_diagonal(W, 0); np.fill_diagonal(A, 0)
fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.7), gridspec_kw=dict(width_ratios=[1.12, 1]))
im = axes[0].imshow(W, cmap="Blues", vmin=0, vmax=np.ceil(W.max() * 10) / 10)
for i in range(9):
    for j in range(9):
        if i != j: axes[0].text(j, i, f"{W[i, j]:.2f}", ha="center", va="center", fontsize=6, color="white" if W[i, j] > 0.45 else "0.1")
axes[0].set_title("(a) |Pearson r|, training period (pooled)", fontsize=8)
cb = fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)
axes[1].imshow(A, cmap="Greys", vmin=0, vmax=1); axes[1].set_title("(b) symmetric 2-NN adjacency A", fontsize=8)
for ax in axes:
    ax.set_xticks(range(9)); ax.set_xticklabels(LAB, rotation=60, ha="right", fontsize=7); ax.set_yticks(range(9)); ax.set_yticklabels(LAB, fontsize=7)
fig.tight_layout(); save(fig, "Fig_variable_graph", bbox_inches="tight")
print(f"Fig_variable_graph: edges {int(np.triu(A, 1).sum())}; training samples {int((b['split'] == 'train').sum())}")
print("written", FIG)
