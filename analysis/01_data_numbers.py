"""Data description of the 19,566-window experiment (nine-node bundle bundle_ab_k2_s0_l1_T10.npz).

Summary statistics of the daily values, labelling, completeness and forward-fill accounting, input
clipping at +-6 station s.d., split counts, event-adjacent subset and variable graph.
Output ($MTHAB_ANALYSIS_OUT, default outputs/analysis): data_numbers.txt, table1_summary_stats.csv,
variable_graph_pooled_r.csv, variable_graph_adjacency.csv
Run from the repository root:  python analysis/01_data_numbers.py
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import EN

STORE = os.environ.get("MTHAB_OUTPUTS", "outputs")
OUT = os.environ.get("MTHAB_ANALYSIS_OUT", f"{STORE}/analysis"); os.makedirs(OUT, exist_ok=True)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
WQ = ["ec", "temp", "ph", "do", "turbidity", "salinity", "chl", "cod"]
REQ = [v for v in WQ if v != "chl"]
LAB = ["EC", "Temp", "pH", "DO", "Turbidity", "Salinity", "Chl-a", "COD", "Red tide"]
SIG, T, H = 6.0, 10, 7
log = open(f"{OUT}/data_numbers.txt", "w")


def say(s=""):
    print(s); log.write(str(s) + "\n")


df = pd.read_csv(f"{STORE}/daily_station_day.csv", parse_dates=["date"])
d = df[df.year.between(2015, 2020)].copy()
b = np.load(f"{STORE}/bundle_ab_k2_s0_l1_T10.npz", allow_pickle=True)
names = [EN.get(s, s) for s in b["stations"]]
split = b["split"]

# ---------------------------------------------------------------- summary statistics
say("=== daily values, 2015-2020 ===")
st = d[WQ].describe().T[["count", "mean", "std", "min", "max"]]; st["missing_%"] = (1 - d[WQ].notna().mean()) * 100
say(st.round(3).to_string()); st.to_csv(f"{OUT}/table1_summary_stats.csv")
lab = d.redtide_30km
say(f"station-days {len(d)}, stations {d.station.nunique()}; labelled {int(lab.notna().sum())}, positive {int((lab == 1).sum())} "
    f"({(lab == 1).sum() / lab.notna().sum() * 100:.2f}% of labelled) at {d[lab == 1].station.nunique()} stations")
if "redtide_10km" in d: say(f"10 km: positive station-days {int((d.redtide_10km == 1).sum())}")
say("values outside plausible ranges: " + f"pH outside 5-10 {int(((d.ph < 5) | (d.ph > 10)).sum())}, DO <= 0 {int((d.do <= 0).sum())}, "
    f"EC == 0 {int((d.ec == 0).sum())}, salinity == 0 {int((d.salinity == 0).sum())}, Chl-a < 0 {int((d.chl < 0).sum())}")

# ---------------------------------------------------------------- completeness, forward fill, clipping (calendar grid)
say("\n=== completeness and forward fill ===")
say(f"station-days with all seven required variables: {int(d[REQ].notna().all(1).sum())} of {len(d)} "
    f"({(1 - d[REQ].notna().all(1).mean()) * 100:.1f}% lack at least one)")
tr = d[d.year <= 2018]
fill_n = pd.Series(0.0, index=WQ); cells = pd.Series(0.0, index=WQ); complete_after = 0
clip_rows, chl_clip = [], []
grid = {}
for s, g in d.groupby("station"):
    g = g.sort_values("date").set_index("date"); g = g.reindex(pd.date_range(g.index.min(), g.index.max(), freq="D"))
    raw = g[WQ]; filled = raw.ffill(limit=3); imp = raw.isna() & filled.notna()
    fill_n += imp.sum(); cells += len(raw); complete_after += int(filled[REQ].notna().all(1).sum())
    t = tr[tr.station == s]; mu = t[WQ].mean().fillna(tr[WQ].mean()); sd = t[WQ].std().replace(0, np.nan).fillna(tr[WQ].std()).replace(0, 1.0)
    z = (filled - mu) / sd
    zo = (raw - mu) / sd
    for v in WQ:
        clip_rows.append(dict(station=s, var=v, n=int(zo[v].notna().sum()), clipped=int((zo[v].abs() > SIG).sum())))
    c = raw[zo.chl > SIG]
    for dt, r in c.iterrows():
        chl_clip.append(dict(station=EN.get(s, s), date=dt.date(), chl=r.chl, redtide=g.loc[dt, "redtide_30km"]))
    grid[s] = dict(dates=g.index.values.astype("datetime64[D]"), imp=imp.to_numpy(), clip=(z.abs() > SIG).to_numpy())
say(f"complete station-days after forward fill (<= 3 days): {complete_after}")
say("forward-filled share of cells per variable (%): " + ", ".join(f"{v} {x:.1f}" for v, x in (fill_n / cells * 100).items()))
say(f"   required variables: {(fill_n[REQ] / cells[REQ] * 100).min():.1f}-{(fill_n[REQ] / cells[REQ] * 100).max():.1f}; all eight: {(fill_n / cells * 100).min():.1f}-{(fill_n / cells * 100).max():.1f}")

say("\n=== forecasting samples ===")
say(f"windows {len(split)}: " + ", ".join(f"{k} {int((split == k).sum())}" for k in ["train", "val", "test"]))
# windows with a forward-filled or clipped day (window = the ten days ending the day before the stored D+1 date)
win_fill = np.zeros(len(WQ)); has_fill = np.zeros(len(split), bool); has_clip = np.zeros(len(split), bool); clip_cells = 0; has_clip_chl = np.zeros(len(split), bool)
pos = {s: {dd: i for i, dd in enumerate(grid[s]["dates"])} for s in grid}
for i in range(len(split)):
    s = b["stations"][b["station"][i]]; j = pos[s][b["date"][i].astype("datetime64[D]")] - 1
    w = slice(j - T + 1, j + 1)
    has_fill[i] = grid[s]["imp"][w].any(); win_fill += grid[s]["imp"][w].sum(0); cw = grid[s]["clip"][w]
    has_clip[i] = cw.any(); clip_cells += int(cw.sum()); has_clip_chl[i] = cw[:, WQ.index("chl")].any()
say(f"windows with observed values only {int((~has_fill).sum())} ({(~has_fill).mean() * 100:.1f}%), with a forward-filled day {int(has_fill.sum())} ({has_fill.mean() * 100:.1f}%)")
say("forward-filled share of the cells of the input windows per variable (%): " + ", ".join(f"{v} {x:.1f}" for v, x in zip(WQ, win_fill / (len(split) * T) * 100)))
for k in ["train", "val", "test"]:
    m = split == k; stn = np.unique(b["station"][m])
    say(f"  {k}: stations {len(stn)}; labelled at D+1 {int(b['m_cls'][m, 0].sum())}, positive {int(b['y_cls'][m, 0][b['m_cls'][m, 0]].sum())} "
        f"({b['y_cls'][m, 0][b['m_cls'][m, 0]].mean() * 100:.2f}%); valid Chl-a target at D+1 {int(b['m_reg'][m, 0].sum())}")
cnt = pd.Series(b["station"]).map(lambda k: names[k]).groupby([split, pd.Series(b["station"]).map(lambda k: names[k])]).size().unstack(0).fillna(0).astype(int)
say(cnt.to_string()); say("stations without a sample: " + ", ".join(sorted(set(names) - set(cnt.index))))

say("\n=== input clipping at +-6 station s.d. ===")
C = pd.DataFrame(clip_rows).groupby("var")[["n", "clipped"]].sum().loc[WQ]; C["pct"] = C.clipped / C.n * 100
say(C.round(3).to_string()); say(f"all variables: {int(C.clipped.sum())} of {int(C.n.sum())} = {C.clipped.sum() / C.n.sum() * 100:.2f}%")
K = pd.DataFrame(chl_clip)
say(f"Chl-a values above +6 s.d.: {len(K)}, range {K.chl.min():.1f}-{K.chl.max():.1f} ug/L, on reported red-tide days {int((K.redtide == 1).sum())}")
say(f"windows with a clipped value: {int(has_clip.sum())} of {len(split)} ({has_clip.mean() * 100:.1f}%); with a clipped Chl-a input: {int(has_clip_chl.sum())} (test {int((has_clip_chl & (split == 'test')).sum())})")
x = b["X"][..., 0]; say(f"check against the stored inputs: largest |z| {np.abs(x[:, :, :8]).max():.3f}; cells at the bound {int((np.abs(x[:, :, :8]) >= SIG - 1e-6).sum())}, counted on the grid {clip_cells}")

# ---------------------------------------------------------------- event-adjacent subset
say("\n=== event-adjacent subset (test) ===")
te = split == "test"; ev = b["event_adj"][te]
for h in range(H):
    m = b["m_cls"][te][:, h] & ev; mf = b["m_cls"][te][:, h]
    say(f"  D+{h + 1}: event-adjacent station-days {int(m.sum())}, positives {int(b['y_cls'][te][m, h].sum())} ({b['y_cls'][te][m, h].mean() * 100:.1f}%); "
        f"full year labelled {int(mf.sum())}, positives {int(b['y_cls'][te][mf, h].sum())} ({b['y_cls'][te][mf, h].mean() * 100:.2f}%); valid Chl-a targets {int(b['m_reg'][te][:, h].sum())}")
m0 = b["m_cls"][te][:, 0] & ev
say(f"stored subset at D+1: {int(m0.sum())} station-days; stations with a positive in the 2020 test set: "
    + ", ".join(sorted({names[k] for k in b['station'][te][b['m_cls'][te][:, 0] & (b['y_cls'][te][:, 0] == 1)]})))

# ---------------------------------------------------------------- variable graph
say("\n=== variable graph ===")


def corr(Z):
    Z = Z - Z.mean(0, keepdims=True); sd = Z.std(0, keepdims=True); sd[sd == 0] = 1.0; Z = Z / sd
    return Z.T @ Z / len(Z)


def knn_graph(W, k):
    A = np.zeros_like(W)
    for i in range(len(W)):
        A[i, np.argsort(-W[i])[:k]] = 1
    return np.maximum(A, A.T)


def edges(A): return {(LAB[i], LAB[j]) for i in range(9) for j in range(i + 1, 9) if A[i, j] > 0}


trm = split == "train"; Z = b["X"][trm][:, -1, :, 0].astype(np.float64); stn = b["station"][trm]
R = corr(Z); W = np.abs(R); np.fill_diagonal(W, 0); A = knn_graph(W, 2)
say(f"training samples {len(Z)} from {len(np.unique(stn))} stations")
say(f"stored W equals the recomputed pooled |r|: {np.allclose(W, b['W'], atol=1e-5)}; stored A equals the recomputed 2-NN graph: {np.array_equal(A, b['A'])}")
say(pd.DataFrame(R, LAB, LAB).round(2).to_string()); say(f"edges {len(edges(b['A']))}: {sorted(edges(b['A']))}")
say("degree " + str(dict(zip(LAB, b["A"].sum(1).astype(int)))))
pd.DataFrame(R, LAB, LAB).to_csv(f"{OUT}/variable_graph_pooled_r.csv"); pd.DataFrame(b["A"].astype(int), LAB, LAB).to_csv(f"{OUT}/variable_graph_adjacency.csv")
Rs, rows = {}, []
for k in np.unique(stn):
    m = stn == k; Rs[k] = corr(Z[m]); Wk = np.abs(np.nan_to_num(Rs[k])); np.fill_diagonal(Wk, 0); Ak = knn_graph(Wk, 2)
    rows.append(dict(station=names[k], n=int(m.sum()), edges=len(edges(Ak)), shared_with_pooled=len(edges(Ak) & edges(b["A"]))))
S = pd.DataFrame(rows); say(S.to_string(index=False))
n = np.array([(stn == k).sum() for k in Rs]); stack = np.stack([np.nan_to_num(Rs[k]) for k in Rs])
Rm = (stack * n[:, None, None]).sum(0) / n.sum(); Wm = np.abs(Rm); np.fill_diagonal(Wm, 0); Am = knn_graph(Wm, 2); iu = np.triu_indices(9, 1)
say(f"sample-weighted mean of station matrices: largest |difference| to pooled {np.abs(Wm - W)[iu].max():.3f}; edges {len(edges(Am))}, shared with pooled {len(edges(Am) & edges(b['A']))}; "
    f"only pooled {sorted(edges(b['A']) - edges(Am))}; only station mean {sorted(edges(Am) - edges(b['A']))}")
say(f"single-station graphs share {S.shared_with_pooled.min()}-{S.shared_with_pooled.max()} of {len(edges(b['A']))} edges (stations with >= 100 samples: "
    f"{S[S.n >= 100].shared_with_pooled.min()}-{S[S.n >= 100].shared_with_pooled.max()})")
# training-year correlation between daily Chl-a and the label
tt = tr[["chl", "redtide_30km"]].dropna(); say(f"\ntraining years: correlation of daily Chl-a and the red-tide label {np.corrcoef(tt.chl, tt.redtide_30km)[0, 1]:.3f} (n {len(tt)})")
log.close()
