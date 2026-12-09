"""Seed-by-horizon grids of MT-HAB-G3D and of its single-task controls (19,566-window experiment).
  Fig_task_grids      event-adjacent F1: (a) MT-HAB-G3D, (b) classification-only control
  Fig_task_grids_reg  Chl-a RMSE: (a) MT-HAB-G3D, (b) regression-only control
Writes PDF+PNG to $MTHAB_FIG_OUT (default outputs/figures), task_seed_grids.csv and single_task_numbers.txt.
Run from the repository root:  python analysis/07_single_task.py"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loaders import *
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy.stats import wilcoxon, fisher_exact

FIG = os.environ.get("MTHAB_FIG_OUT", "outputs/figures"); os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42})
preds = load_rows(MODELS, names=[PROP, CLS_ONLY, REG_ONLY], verbose=False)
CLS_M = ["F1", "precision", "POD", "AUPRC", "MCC", "TSS", "AUPRC_full", "AUROC_full", "FA_month"]
REG_M = ["RMSE", "PeakRMSE", "R2", "TA1"]
tabs = {n: [run_table(p) for p in preds[n]] for n in preds}
g = {(n, k): np.array([t[k].to_numpy() for t in tabs[n]]) for n in tabs for k in CLS_M + REG_M}
rows = [dict(model=n, seed=s, horizon=h + 1, metric=k, value=v[s, h]) for (n, k), v in g.items()
        if not (n == CLS_ONLY and k in REG_M) and not (n == REG_ONLY and k in CLS_M)
        for s in range(v.shape[0]) for h in range(H)]
pd.DataFrame(rows).to_csv(f"{OUT}/task_seed_grids.csv", index=False)


def grid_figure(name, k, single, single_name, cmap, lab):
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.7))
    lo = 0.0 if k == "F1" else min(g[n, k].min() for n in (PROP, single))
    hi = max(g[n, k].max() for n in (PROP, single))
    for j, (n, title) in enumerate(((PROP, "MT-HAB-G3D"), (single, single_name))):
        ax, v = axes[j], g[n, k]
        im = ax.imshow(v, cmap=cmap, vmin=lo, vmax=hi, aspect="auto")
        for s in range(v.shape[0]):
            for h in range(H):
                ax.text(h, s, f"{v[s, h]:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if (v[s, h] - lo) > 0.6 * (hi - lo) else "0.15")
                if k == "F1" and v[s, h] == 0:
                    ax.add_patch(Rectangle((h - 0.5, s - 0.5), 1, 1, fill=False, ec="tab:red", lw=1.6, zorder=5))
        ax.set_xticks(range(H)); ax.set_xticklabels([f"D+{h + 1}" for h in range(H)]); ax.set_yticks(range(v.shape[0]))
        ax.set_xlabel("lead time"); ax.set_ylabel("seed" if j == 0 else "")
        tail = (f"median of seed means {np.median(v.mean(1)):.3f}" if k == "F1" else f"median of seed means {np.median(v.mean(1)):.2f} µg/L")
        ax.set_title(f"({'ab'[j]}) {title}\n{tail}")
        ax.tick_params(length=0)
        for sp in ax.spines.values(): sp.set_visible(False)
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02); cb.set_label(lab); cb.outline.set_visible(False)
    for ext in ("pdf", "png"):
        fig.savefig(f"{FIG}/{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


grid_figure("Fig_task_grids", "F1", CLS_ONLY, "classification-only control", "Blues", "event-adjacent F1")
grid_figure("Fig_task_grids_reg", "RMSE", REG_ONLY, "regression-only control", "Oranges", "Chl-a RMSE (µg/L)")

log = open(f"{OUT}/single_task_numbers.txt", "w")


def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n")


res = []


def line(k, single, better):
    a, b = g[PROP, k], g[single, k]; sa, sb = a.mean(1), b.mean(1); d = sa - sb
    win = int((d > 0).sum()) if better == "high" else int((d < 0).sum())
    cw = int((a > b).sum()) if better == "high" else int((a < b).sum())
    p = wilcoxon(sa, sb).pvalue; res.append((k, single, p))
    say(f"  {k:10s} multi-task {np.median(sa):.3f} (seed mean {sa.min():.3f}-{sa.max():.3f}, sd {sa.std(ddof=1):.3f}) | "
        f"single-task {np.median(sb):.3f} ({sb.min():.3f}-{sb.max():.3f}, sd {sb.std(ddof=1):.3f}) | mean diff {d.mean():+.3f} | "
        f"multi-task better in {win}/{len(d)} seeds, {cw}/{a.size} cells, Wilcoxon p {p:.3f}")
    say(f"             by lead, seed median: multi-task {' '.join(f'{x:.3f}' for x in np.median(a, 0))} | single-task {' '.join(f'{x:.3f}' for x in np.median(b, 0))}")
    say(f"             cells where multi-task is better, by lead: {((a > b) if better == 'high' else (a < b)).sum(0).tolist()}")


say("red tide: multi-task vs classification-only (median over seeds of the seed mean over D+1..D+7)")
for k in CLS_M: line(k, CLS_ONLY, "low" if k == "FA_month" else "high")
for n in (PROP, CLS_ONLY):
    v = g[n, "F1"]; z = v == 0
    say(f"  F1 cells, {n}: zero {int(z.sum())}/{z.size}; range {v.min():.3f}-{v.max():.3f}; per-lead s.d. across seeds {' '.join(f'{x:.3f}' for x in v.std(0, ddof=1))}")
    say(f"     per-seed mean F1 {' '.join(f'{x:.3f}' for x in v.mean(1))}")
    say(f"     per-seed mean POD {' '.join(f'{x:.3f}' for x in g[n, 'POD'].mean(1))}")
say("Chl-a: multi-task vs regression-only")
for k in REG_M: line(k, REG_ONLY, "low" if "RMSE" in k else "high")
for n in (PROP, REG_ONLY):
    say(f"     per-seed mean RMSE {n}: {' '.join(f'{x:.3f}' for x in g[n, 'RMSE'].mean(1))}")
q = bh([p for _, _, p in res])
say("Benjamini-Hochberg over the", len(res), "tests on the D+1..D+7 mean:")
for (k, s, p), qq in zip(res, q): say(f"  {k:10s} vs {s:22s} p {p:.3f}  q {qq:.3f}")
log.close()
