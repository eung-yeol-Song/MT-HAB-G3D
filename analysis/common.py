"""Constants and metric functions of the analysis scripts (numpy implementation of the metrics
in src/metrics.py, so that the analysis runs without torch)."""
from __future__ import annotations
import numpy as np

NODE_VARS = ["ec", "temp", "ph", "do", "turbidity", "salinity", "chl", "cod", "redtide"]
CHL_MAX = 500.0
H = 7

# station names as printed in manuscript Fig. 1 (figures must not depend on a CJK font)
EN = {"인천송도": "Incheon-Songdo", "시화조력": "Sihwa-tidal", "시화반월": "Sihwa-Banwol", "금강하구": "Geum estuary",
      "새만금": "Saemangeum", "영산영암": "Yeongsan-Yeongam", "영산목포": "Yeongsan-Mokpo",
      "광양망덕": "Gwangyang-Mangdeok", "광양초남": "Gwangyang-Chonam", "광양적량": "Gwangyang-Jeokryang",
      "마산양덕": "Masan-Yangdeok", "마산봉암": "Masan-Bongam", "마산삼귀": "Masan-Samgwi", "울산온산": "Ulsan-Onsan",
      "부산수영": "Busan-Suyeong", "낙동을숙": "Nakdong-Eulsuk", "낙동명지": "Nakdong-Myeongji"}


# ----------------------------------------------------------------- metrics
def auprc(y, p):
    y = np.asarray(y).astype(int); p = np.asarray(p, float)
    if y.sum() == 0:
        return np.nan
    o = np.argsort(-p, kind="mergesort"); y, ps = y[o], p[o]
    tp = np.cumsum(y); fp = np.cumsum(1 - y)
    last = np.r_[ps[1:] != ps[:-1], True]
    tp, fp = tp[last], fp[last]
    prec = tp / np.maximum(tp + fp, 1e-12); rec = tp / y.sum()
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def auroc(y, p):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y).astype(int)
    if y.sum() == 0 or y.sum() == len(y):
        return np.nan
    return float(roc_auc_score(y, p))


def cls_metrics(y, p, thr):
    y = np.asarray(y).astype(int); p = np.asarray(p, float)
    yh = (p >= thr).astype(int)
    tp = int(((y == 1) & (yh == 1)).sum()); fp = int(((y == 0) & (yh == 1)).sum())
    fn = int(((y == 1) & (yh == 0)).sum()); tn = int(((y == 0) & (yh == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    den = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    mcc = (tp * tn - fp * fn) / den if den > 0 else 0.0
    return dict(F1=f1, precision=prec, recall=rec, POD=rec, FAR=(fp / (tp + fp) if tp + fp else np.nan),
                CSI=(tp / (tp + fp + fn) if tp + fp + fn else np.nan),
                specificity=spec, MCC=mcc, TSS=rec + spec - 1.0,
                AUPRC=auprc(y, p), TP=tp, FP=fp, FN=fn, TN=tn, n=len(y), n_pos=int(y.sum()),
                prevalence=float(y.mean()) if len(y) else np.nan)


def reg_metrics(y, yh, tol=1.0, peak_q=0.9):
    y = np.asarray(y, float); yh = np.asarray(yh, float)
    e = yh - y
    rmse = float(np.sqrt(np.mean(e ** 2)))
    var = float(np.var(y))
    r2 = float(1 - np.mean(e ** 2) / var) if var > 0 else np.nan
    thr = np.quantile(y, peak_q); pk = y >= thr
    return dict(RMSE=rmse, MAE=float(np.mean(np.abs(e))), R2=r2,
                PeakRMSE=float(np.sqrt(np.mean(e[pk] ** 2))) if pk.sum() else np.nan,
                TA1=float(np.mean(np.abs(e) <= tol)), bias=float(e.mean()), n=len(y))
