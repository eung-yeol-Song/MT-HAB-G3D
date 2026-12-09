"""Variable graph of the nine input nodes: pooled correlation matrix and 2-NN adjacency, and the same graph
built from the average of station-specific correlation matrices.
Writes variable_graph_pooled_r.csv, variable_graph_adjacency.csv and variable_graph_station_mean_r.csv.
Run from the repository root:  python analysis/08_variable_graph.py"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from src.data.dataset import knn_graph
from common import EN
pd.set_option("display.width", 250)
STORE = os.environ.get("MTHAB_OUTPUTS", "outputs")
OUT = os.environ.get("MTHAB_ANALYSIS_OUT", f"{STORE}/analysis"); os.makedirs(OUT, exist_ok=True)
a = np.load(f"{STORE}/bundle_ab_k2_s0_l1_T10.npz", allow_pickle=True)
LAB = ["EC", "Temp", "pH", "DO", "Turbidity", "Salinity", "Chl-a", "COD", "Red tide"]
tr = a["split"] == "train"; Z = a["X"][tr][:, -1, :, 0].astype(np.float64); st = a["station"][tr]
names = [EN.get(s, s) for s in a["stations"]]


def corr(Z):
    Z = Z - Z.mean(0, keepdims=True); sd = Z.std(0, keepdims=True); sd[sd == 0] = 1.0; Z = Z / sd
    return Z.T @ Z / len(Z)


def edges(A): return {(LAB[i], LAB[j]) for i in range(9) for j in range(i + 1, 9) if A[i, j] > 0}


R = corr(Z); W = np.abs(R); np.fill_diagonal(W, 0); A = knn_graph(W.astype(np.float32), 2)
print(f"training samples {len(Z)} from {len(np.unique(st))} stations (last day of each training window, station-standardised inputs)")
print("stored W equals the recomputed pooled |r|:", np.allclose(W, a["W"], atol=1e-5), "| stored A equals the recomputed 2-NN graph:", np.array_equal(A, a["A"]))
print("\n=== pooled Pearson r (signed) ==="); print(pd.DataFrame(R, LAB, LAB).round(2).to_string())
print("\n=== adjacency (2-NN, symmetric), edges", len(edges(A)), "==="); print(pd.DataFrame(A.astype(int), LAB, LAB).to_string())
print("degree", dict(zip(LAB, A.sum(1).astype(int))))
pd.DataFrame(R, LAB, LAB).to_csv(f"{OUT}/variable_graph_pooled_r.csv"); pd.DataFrame(A.astype(int), LAB, LAB).to_csv(f"{OUT}/variable_graph_adjacency.csv")
# station-specific matrices
Rs = {}; rows = []
for k in np.unique(st):
    m = st == k
    Rs[k] = corr(Z[m]); Wk = np.abs(np.nan_to_num(Rs[k])); np.fill_diagonal(Wk, 0); Ak = knn_graph(Wk.astype(np.float32), 2)
    rows.append(dict(station=names[k], n=int(m.sum()), red_tide_samples=int(a["X"][tr][m][:, -1, 8, 0].max() > a["X"][tr][m][:, -1, 8, 0].min()),
                     edges=len(edges(Ak)), shared_with_pooled=len(edges(Ak) & edges(A)), mean_abs_diff=float(np.abs(Wk - W)[np.triu_indices(9, 1)].mean())))
S = pd.DataFrame(rows); print("\n=== station-specific graphs ==="); print(S.round(3).to_string(index=False))
n = np.array([(st == k).sum() for k in Rs]); stack = np.stack([np.nan_to_num(Rs[k]) for k in Rs])
for nm, Rm in (("mean of station matrices", stack.mean(0)), ("sample-weighted mean of station matrices", (stack * n[:, None, None]).sum(0) / n.sum()), ("mean of |r| over stations", np.abs(stack).mean(0))):
    Wm = np.abs(Rm); np.fill_diagonal(Wm, 0); Am = knn_graph(Wm.astype(np.float32), 2); iu = np.triu_indices(9, 1)
    print(f"\n{nm}: max |difference| to pooled |r| {np.abs(Wm - W)[iu].max():.3f}, mean {np.abs(Wm - W)[iu].mean():.3f}, correlation of the 36 entries {np.corrcoef(Wm[iu], W[iu])[0, 1]:.3f}; "
          f"edges {len(edges(Am))}, shared with pooled {len(edges(Am) & edges(A))}; only pooled {sorted(edges(A) - edges(Am))}; only this {sorted(edges(Am) - edges(A))}")
    if nm.startswith("sample"): pd.DataFrame(Rm, LAB, LAB).to_csv(f"{OUT}/variable_graph_station_mean_r.csv"); print(pd.DataFrame(Rm, LAB, LAB).round(2).to_string())
print("\npooled edges:", sorted(edges(A)))
