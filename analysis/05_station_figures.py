"""Per-station figures: observed versus predicted values of both indicators in the 2020 test year.

One figure per station with two panels on a common time axis (target day):
  (a) Chl-a: observed, predicted D+1, predicted D+7                     (regression head)
  (b) red tide: observed reports (0/1, right axis) and predicted
      probability at D+1 and D+7 (left axis), with the validation-selected thresholds  (classification head)
Series are separated by line style (solid / dashed / dotted) so that the figure reads in greyscale.
Predictions are the per-sample median over the ten seeds of the 19,566-window experiment (loaders.py).

MTHAB_FIG_VARIANT selects the layout:
  A (default) reports only in panel (b), drawn on the right axis
  B           reports drawn as bands that run through both panels
  C           panel (b) also carries the observed Chl-a on the right axis; reports as bands in (b)
MTHAB_FIG_RAW (optional) is a pickle with the 5-minute records of 2020 (columns station, datetime, chl, rt30); when set,
the 5-minute Chl-a record is drawn behind the daily series in panel (a), the red-tide days are read from the 5-minute
record, and the output folder is <variant>_raw.
MTHAB_FIG_TITLE=0 leaves out the station name above the panels (for figures whose caption names the station).
Writes Fig_station_<nn>_<name>.pdf/.png and station_obs_pred_all_<variant>.pdf to $MTHAB_FIG_OUT/<variant>,
and station_summary.csv/.md to $MTHAB_FIG_OUT (default outputs/figures/stations).
Run from the repository root:  python analysis/05_station_figures.py
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loaders import *
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

VAR = os.environ.get("MTHAB_FIG_VARIANT", "A")
RAW = os.environ.get("MTHAB_FIG_RAW", "")
ROOT = os.environ.get("MTHAB_FIG_OUT", "outputs/figures/stations"); FIG = f"{ROOT}/{VAR}" + ("_raw" if RAW else ""); os.makedirs(FIG, exist_ok=True)
ONLY = [s for s in os.environ.get("MTHAB_FIG_STATIONS", "").split(",") if s]
TITLE = os.environ.get("MTHAB_FIG_TITLE", "1") != "0"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
# station order of manuscript Fig. 1
ORDER = ["인천송도", "시화조력", "시화반월", "금강하구", "새만금", "영산영암", "영산목포", "광양망덕", "광양초남", "광양적량",
         "마산양덕", "마산삼귀", "마산봉암", "울산온산", "부산수영", "낙동을숙", "낙동명지"]

b = load_bundle(BUNDLE_9); stations = list(b["stations"])
mt = load_rows(MODELS, [PROP], verbose=False)[PROP]; ref = mt[0]
df = load_daily(); d20 = df[df.year == 2020]
raw = pd.read_pickle(RAW) if RAW else None
prob_med = np.median(np.stack([p["prob"] for p in mt]), 0)
reg_med = np.median(np.stack([p["reg_ugl"] for p in mt]), 0)
thr_med = np.median(np.stack([p["thr"] for p in mt]), 0)
OBS = dict(color="black", lw=1.3, ls="-")
LEADS = [(0, dict(color="#0b5cad", lw=1.15, ls=(0, (4.5, 1.6)))), (6, dict(color="#d1495b", lw=1.3, ls=(0, (1, 1.3))))]
BAND = "#ffe98f"; RAWC = "0.60"
XLIM = (np.datetime64("2020-01-01"), np.datetime64("2020-12-31"))


def gaps(t, v):
    """Break a line where consecutive target days are more than one day apart."""
    t = np.asarray(t).astype("datetime64[h]"); v = np.asarray(v, float)
    cut = np.where(np.diff(t) > np.timedelta64(24, "h"))[0] + 1
    return np.insert(t, cut, t[cut - 1] + np.timedelta64(12, "h")), np.insert(v, cut, np.nan)


def gaps5(t, v):
    """Break the 5-minute record where consecutive samples are more than one hour apart."""
    t = np.asarray(t).astype("datetime64[m]"); v = np.asarray(v, float)
    cut = np.where(np.diff(t) > np.timedelta64(60, "m"))[0] + 1
    return np.insert(t, cut, t[cut - 1] + np.timedelta64(5, "m")), np.insert(v, cut, np.nan)


def month_axis(a):
    a.xaxis.set_major_locator(mdates.MonthLocator())
    a.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    a.tick_params(axis="x", labelsize=6.5, labelbottom=True)


def bands(a, days, **kw):
    for d in days:
        a.axvspan(d - pd.Timedelta(hours=12), d + pd.Timedelta(hours=12), color=BAND, lw=0, **kw)


def draw(s):
    si = stations.index(s); m = ref["station"] == si
    dd = d20[d20.station == s].sort_values("date")
    H = 5.5 if RAW else 4.9; top = 0.85 if RAW else 0.835; bot = 0.085 if RAW else 0.095
    if not TITLE:                                          # the station name takes 0.25 in above the panels
        top, bot, H = 1 - ((1 - top) * H - 0.25) / (H - 0.25), bot * H / (H - 0.25), H - 0.25
    fig, (ax, axp) = plt.subplots(2, 1, figsize=(7.2, H), sharex=True,
                                  gridspec_kw=dict(height_ratios=[1.6 if RAW else 1.15, 1.0], hspace=0.80 if not RAW else 0.62))
    fig.subplots_adjust(left=0.085, right=0.915, top=top, bottom=bot)
    off = np.timedelta64(12, "h") if RAW else np.timedelta64(0, "h")      # daily values at mid-day when drawn on the 5-minute time axis
    pos = dd[dd.redtide_30km == 1].date + pd.Timedelta(off)
    if raw is not None:
        rs = raw[raw.station == s]; rr = rs[rs.chl.notna()]
        pos_raw = pd.Series(sorted(rs[rs.rt30 == 1].datetime.dt.normalize().unique()))      # the flag is constant within a day
        assert set(pos_raw) == set(dd[dd.redtide_30km == 1].date), f"red-tide days differ between raw and daily records: {s}"
        pos = pos_raw + pd.Timedelta(off)
        if len(rr):
            ax.plot(*gaps5(rr.datetime.values, rr.chl.values), color=RAWC, lw=0.35, zorder=1, rasterized=True)
    ax.plot(dd.date.values + off, dd.chl, **OBS)
    for h, st in LEADS:
        tgt = ref["date"][m] + np.timedelta64(h, "D"); ok = ref["m_reg"][m, h]; okc = ref["m_cls"][m, h]
        ax.plot(*gaps(tgt[ok] + off, reg_med[m, h][ok]), **st)
        axp.plot(*gaps(tgt[okc] + off, prob_med[m, h][okc]), **st)
        axp.axhline(thr_med[h], color="0.35", lw=0.6)
    tk = dict(fontsize=6, color="0.25", va="bottom", bbox=dict(fc="white", ec="none", pad=0.4, alpha=0.85))
    if abs(thr_med[0] - thr_med[6]) < 0.03:               # the two lines nearly coincide: one label for both
        axp.text(XLIM[0] + np.timedelta64(3, "D"), max(thr_med[0], thr_med[6]) + 0.006,
                 f"D+1 and D+7 thresholds ({thr_med[0]:.2f}, {thr_med[6]:.2f})", **tk)
    else:
        for h, _ in LEADS:
            axp.text(XLIM[0] + np.timedelta64(3, "D"), thr_med[h] + 0.006, f"D+{h+1} threshold ({thr_med[h]:.2f})", **tk)
    ptop = max(0.5, float(np.nanmax(prob_med[m][:, [0, 6]])) * 1.1)
    axp.set_ylim(0, ptop); ax.set_ylim(bottom=0); ax.set_xlim(*XLIM)
    ax.set_ylabel("Chl-a ($\\mu$g/L)"); axp.set_ylabel("Predicted red-tide probability")
    if dd.chl.notna().sum() == 0:
        ax.set_ylim(0, 1); ax.text(0.5, 0.5, "no Chl-a observations in 2020", transform=ax.transAxes, ha="center", va="center", fontsize=7.5, color="0.35")
    lines = [Line2D([], [], **st) for _, st in LEADS]
    lab_rt = "reported red tide (observed, 0/1)"; lab_obs = "observed Chl-a, daily mean"
    hp = [Patch(color=BAND, lw=0)] + lines; lp = [lab_rt, "predicted red-tide probability, D+1", "predicted red-tide probability, D+7"]
    if VAR == "B":
        p1, p0 = ax.get_position(), axp.get_position()
        bg = fig.add_axes([p0.x0, p0.y0, p0.width, p1.y1 - p0.y0], zorder=-1); bg.axis("off")
        bg.set_xlim(mdates.date2num(XLIM[0]), mdates.date2num(XLIM[1])); bg.set_ylim(0, 1)
        for d in pos:
            x = mdates.date2num(d); bg.axvspan(x - 0.5, x + 0.5, color=BAND, lw=0)
        ax.patch.set_visible(False); axp.patch.set_visible(False)
    if VAR == "C":                                         # panel (b) carries the observed Chl-a on the right axis, behind the probabilities
        tw = axp.twinx(); bands(tw, pos, zorder=0)
        tw.plot(dd.date.values + off, dd.chl, zorder=2, **OBS)   # same line as in panel (a)
        tw.set_ylim(bottom=0); tw.set_ylabel("Observed Chl-a ($\\mu$g/L)"); tw.spines["right"].set_visible(True)
        if dd.chl.notna().sum() == 0:
            tw.set_ylim(0, 1); tw.set_yticks([])
        axp.set_zorder(tw.get_zorder() + 1); axp.patch.set_visible(False)
        hp = [Patch(color=BAND, lw=0), Line2D([], [], **OBS)] + lines
        lp = [lab_rt, lab_obs, "predicted red-tide probability, D+1", "predicted red-tide probability, D+7"]
    elif VAR == "A":
        tw = axp.twinx(); tw.bar(pos, 1.0, width=1.0, color=BAND, lw=0)
        tw.set_ylim(0, 1); tw.set_yticks([0, 1]); tw.set_ylabel("Reported red tide (0 = no, 1 = yes)"); tw.spines["right"].set_visible(True)
        axp.set_zorder(tw.get_zorder() + 1); axp.patch.set_visible(False)
    for a in (ax, axp):
        month_axis(a)
    kw = dict(loc="lower left", bbox_to_anchor=(-0.005, 1.0), frameon=False, fontsize=6.5, handlelength=2.6, columnspacing=1.2, borderaxespad=0.2)   # legend rows sit between the panel title and the axes
    ha = [Line2D([], [], **OBS)] + lines; la = [lab_obs, "predicted Chl-a, D+1", "predicted Chl-a, D+7"]
    if raw is not None:
        ha = [Line2D([], [], color=RAWC, lw=1.0)] + ha; la = ["observed Chl-a, 5-min raw"] + la
    if VAR == "B":                                         # the bands run through panel (a) as well
        ha = ha + [Patch(color=BAND, lw=0)]; la = la + [lab_rt]
    for a, h, l, t in ((ax, ha, la, "(a) Chl-a concentration"), (axp, hp, lp, "(b) Red-tide occurrence")):
        nc = len(h) if sum(map(len, l)) + 6 * len(h) <= 125 else -(-len(h) // 2); rows = -(-len(h) // nc)
        a.legend(h, l, ncol=nc, **kw); a.set_title(t, loc="left", fontsize=8, pad=5 + 10.5 * rows)
    if TITLE:
        fig.suptitle(f"{EN[s]}, 2020 test year", x=0.085, y=0.965, ha="left", fontsize=9, fontweight="bold")
    return fig


def summary(s):
    si = stations.index(s); m = ref["station"] == si; dd = d20[d20.station == s]
    row = {"station": EN[s], "test samples": int(m.sum()), "days with Chl-a": int(dd.chl.notna().sum()), "reported red-tide days": int((dd.redtide_30km == 1).sum()),
           "max Chl-a": round(float(dd.chl.max()), 1)}
    for h in (0, 6):
        ok = ref["m_reg"][m, h]; okc = ref["m_cls"][m, h]; y = ref["y_cls"][m, h][okc]; pp = prob_med[m, h][okc]; al = pp >= thr_med[h]
        r_ = reg_metrics(ref["y_reg_raw"][m, h][ok], reg_med[m, h][ok]) if ok.sum() > 1 else {"RMSE": np.nan, "R2": np.nan}
        row.update({f"D+{h+1} RMSE": round(r_["RMSE"], 2), f"D+{h+1} R2": round(r_["R2"], 2), f"D+{h+1} positives": int(y.sum()),
                    f"D+{h+1} alerts": int(al.sum()), f"D+{h+1} hits": int((al & (y == 1)).sum()),
                    f"D+{h+1} max P": round(float(pp.max()), 2) if len(pp) else np.nan})
    return row


todo = [s for s in ORDER if (not ONLY or s in ONLY)]
rows = []
with PdfPages(f"{FIG}/station_obs_pred_all_{VAR}.pdf") as pdf:
    for s in todo:
        n = int((ref["station"] == stations.index(s)).sum())
        if n == 0:
            print(f"[skip] {EN[s]}: no 2020 test samples"); continue
        fig = draw(s); tag = f"{ORDER.index(s) + 1:02d}_{EN[s].replace(' ', '-')}"
        fig.savefig(f"{FIG}/Fig_station_{tag}.pdf", dpi=400); fig.savefig(f"{FIG}/Fig_station_{tag}.png", dpi=200); pdf.savefig(fig, dpi=400); plt.close(fig)
        rows.append(summary(s)); print("[ok]", tag)
if not ONLY and not RAW:
    t = pd.DataFrame(rows); t.to_csv(f"{ROOT}/station_summary.csv", index=False)
    with open(f"{ROOT}/station_summary.md", "w") as f:
        f.write("| " + " | ".join(t.columns) + " |\n|" + "---|" * len(t.columns) + "\n")
        for _, r in t.iterrows():
            f.write("| " + " | ".join(str(v) for v in r.values) + " |\n")
    print(t.to_string(index=False))
