"""Event-level, onset, per-station and threshold statistics of the 19,566-window experiment.

Events are runs of reported red-tide days at one station with gaps of at most two days (2020 daily labels).
Writes $MTHAB_ANALYSIS_OUT/{events_stations.txt, events_2020.csv, onset_detection.csv,
event_level_detection.csv, per_station_results.csv}.
Run from the repository root:  python analysis/04_events_stations.py
"""
import sys, os, io, contextlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loaders import *
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)

preds, b = load_all(verbose=False)
stations = b["stations"]; ref = preds[PROP][0]
te = np.where(b["split"] == "test")[0]
RT = NODE_VARS.index("redtide"); rt_last = b["X"][te, -1, RT, 0]
df = load_daily(); d20 = df[df.year == 2020]
SHOW = [m for m in [PERS, CLIM, GBT, "MLP", "LSTM", "MTGNN (no graph)", PROP, CLS_ONLY] if m in preds]
buf = io.StringIO()
def P(*a):
    print(*a); print(*a, file=buf)

# ---------------------------------------------------------------- events
events = []
for s, g in d20.groupby("station"):
    pos = g.sort_values("date").loc[g.redtide_30km == 1, "date"].dt.normalize().tolist()
    if not pos: continue
    cur = [pos[0]]
    for d in pos[1:]:
        if (d - cur[-1]).days <= 2: cur.append(d)
        else: events.append((s, cur[0], cur[-1])); cur = [d]
    events.append((s, cur[0], cur[-1]))
ev = pd.DataFrame(events, columns=["station", "start", "end"]); ev["days"] = (ev.end - ev.start).dt.days + 1
ev.to_csv(f"{OUT}/events_2020.csv", index=False)
P("M. EVENTS in 2020")
P(f"positive station-days {int((d20.redtide_30km == 1).sum())}; station-level events {len(ev)}; mean duration {ev.days.mean():.1f} d; max {ev.days.max()} d")
P("events per station:", {EN.get(s, s): int(n) for s, n in ev.station.value_counts().items()})
P("longest:", ev.sort_values("days").tail(3).assign(station=lambda x: x.station.map(EN)).to_string(index=False))
pos_days = {s: set(g.loc[g.redtide_30km == 1, "date"].values.astype("datetime64[D]")) for s, g in d20.groupby("station")}


def event_hits(p, h, lead=2):
    tgt = p["date"] + np.timedelta64(h, "D"); alert = (p["prob"][:, h] >= p["thr"][h]) & p["m_cls"][:, h]
    hits = n = on_n = on_hit = 0
    for r in ev.itertuples():
        si = stations.index(r.station); a = np.datetime64(r.start - pd.Timedelta(days=lead)); st = p["station"] == si
        win = st & (tgt >= a) & (tgt <= np.datetime64(r.end)); won = st & (tgt >= a) & (tgt <= np.datetime64(r.start))
        if p["m_cls"][win, h].any(): n += 1; hits += int(alert[win].any())
        if p["m_cls"][won, h].any(): on_n += 1; on_hit += int(alert[won].any())
    fa = 0
    for si, s in enumerate(stations):
        days = np.sort(tgt[(p["station"] == si) & alert])
        if len(days) == 0: continue
        runs = [[days[0]]]
        for d in days[1:]:
            if (d - runs[-1][-1]).astype(int) <= 2: runs[-1].append(d)
            else: runs.append([d])
        fa += sum(not any((d + np.timedelta64(k, "D")) in pos_days.get(s, set()) for d in run for k in range(-2, 3)) for run in runs)
    return dict(events=n, hits=hits, event_POD=hits / n if n else np.nan, FA_episodes=fa,
                onsets=on_n, onset_hits=on_hit, onset_POD=on_hit / on_n if on_n else np.nan)

rows = []
for name in SHOW:
    for h in range(H):
        v = pd.DataFrame([event_hits(p, h) for p in preds[name]]).median()
        rows.append(dict(model=name, horizon=f"D+{h+1}", **v.to_dict()))
et = pd.DataFrame(rows); et.to_csv(f"{OUT}/event_level_detection.csv", index=False)
et[["model", "horizon", "onsets", "onset_hits", "onset_POD"]].to_csv(f"{OUT}/onset_detection.csv", index=False)
cols = [f"D+{h+1}" for h in range(H)]
P("\nonsets evaluable per lead:", et[et.model == PROP].onsets.astype(int).tolist(), " events evaluable:", et[et.model == PROP].events.astype(int).tolist())
for k in ["onset_POD", "onset_hits", "event_POD", "hits", "FA_episodes"]:
    P(f"\n-- {k} (median over seeds) --"); P(et.pivot(index="model", columns="horizon", values=k).loc[SHOW, cols].round(2).to_string())

# share of D+1 true positives on days with red tide reported at the forecast origin
P("\nD+1 true positives of the event-adjacent subset: share with a report at the forecast origin")
for name in [m for m in [PROP, "MLP", GBT, CLS_ONLY] if m in preds]:
    tp = on = 0; per = []
    for p in preds[name]:
        m = p["m_cls"][:, 0] & p["ev_h"][:, 0] & (p["prob"][:, 0] >= p["thr"][0]) & (p["y_cls"][:, 0] == 1)
        tp += m.sum(); on += (rt_last[m] > 0.5).sum(); per.append((int(m.sum()), int((rt_last[m] > 0.5).sum())))
    P(f"  {name:26s} {on}/{tp} = {on / max(tp, 1):.3f}   per seed (TP, at-origin): {per}")
pe = ref["m_cls"][:, 0] & ref["ev_h"][:, 0] & (ref["y_cls"][:, 0] == 1)
P(f"  D+1 positives of the subset: {int(pe.sum())}; with a report at the forecast origin: {int((rt_last[pe] > 0.5).sum())}")

# ---------------------------------------------------------------- per station
P("\nL. PER-STATION results of MT-HAB-G3D (mean over D+1..D+7 per run, median over seeds); positives/TP/FP on the event-adjacent subset; FP_full on all labelled days")
rows = []
for si, s in enumerate(stations):
    per = []
    for p in preds[PROP]:
        hs = []
        for h in range(H):
            m = p["station"] == si; mr = m & p["m_reg"][:, h]; mc = m & p["m_cls"][:, h]; me = mc & p["ev_h"][:, h]
            d = dict(n_reg=int(mr.sum()), n_cls=int(mc.sum()), n_ea=int(me.sum()), pos=int(p["y_cls"][me, h].sum()), pos_full=int(p["y_cls"][mc, h].sum()))
            if mr.sum() > 10:
                d.update({k: v for k, v in reg_metrics(p["y_reg_raw"][mr, h], p["reg_ugl"][mr, h]).items() if k in ("RMSE", "R2", "TA1")})
            al = p["prob"][:, h] >= p["thr"][h]
            d["TP"] = int((al & me & (p["y_cls"][:, h] == 1)).sum()); d["FP"] = int((al & me & (p["y_cls"][:, h] == 0)).sum())
            d["TP_full"] = int((al & mc & (p["y_cls"][:, h] == 1)).sum()); d["FP_full"] = int((al & mc & (p["y_cls"][:, h] == 0)).sum())
            hs.append(d)
        per.append(pd.DataFrame(hs).mean(numeric_only=True))
    md = pd.DataFrame(per).median()
    if md.n_cls == 0: continue
    # D+1 counts
    d1 = [(int(((p["prob"][:, 0] >= p["thr"][0]) & (p["station"] == si) & p["m_cls"][:, 0] & p["ev_h"][:, 0] & (p["y_cls"][:, 0] == 1)).sum())) for p in preds[PROP]]
    rows.append(dict(station=EN.get(s, s), labelled=md.n_cls, chl_days=md.n_reg, RMSE=md.get("RMSE", np.nan), R2=md.get("R2", np.nan), TA1=md.get("TA1", np.nan),
                     ea_days=md.n_ea, pos=md.pos, TP=md.TP, FP=md.FP, pos_full=md.pos_full, TP_full=md.TP_full, FP_full=md.FP_full,
                     TP_D1_median=float(np.median(d1)), TP_D1_sum=int(np.sum(d1))))
ps = pd.DataFrame(rows); ps.to_csv(f"{OUT}/per_station_results.csv", index=False)
P(ps.round(3).to_string(index=False))
P(f"D+1 true positives summed over seeds: {ps.TP_D1_sum.sum()}; share per station: " + ", ".join(f"{r.station} {r.TP_D1_sum / ps.TP_D1_sum.sum():.2f}" for r in ps.itertuples() if r.TP_D1_sum))
P("stations with D+1 event-adjacent positives:", {r.station: int(((ref['station'] == stations.index([k for k, v in EN.items() if v == r.station][0])) & pe).sum()) for r in ps.itertuples()})

# ---------------------------------------------------------------- thresholds
P("\nN. THRESHOLDS of MT-HAB-G3D (event-adjacent subset; median over seeds)")
GRID = np.linspace(0.01, 0.99, 99)
for name in [m for m in [PROP, CLS_ONLY, "MLP", GBT] if m in preds]:
    val, orc, thr, orc_thr = [], [], [], []
    for h in range(H):
        v, o, ot = [], [], []
        for p in preds[name]:
            me = p["m_cls"][:, h] & p["ev_h"][:, h]; y = p["y_cls"][me, h]; pr = p["prob"][me, h]
            f = [cls_metrics(y, pr, t)["F1"] for t in GRID]
            v.append(cls_metrics(y, pr, p["thr"][h])["F1"]); o.append(max(f)); ot.append(GRID[int(np.argmax(f))])
        val.append(np.median(v)); orc.append(np.median(o)); orc_thr.append(np.median(ot)); thr.append(np.median([p["thr"][h] for p in preds[name]]))
    P(f"  {name}")
    P("    validation-selected threshold:", np.round(thr, 3), " range over seeds and leads: %.2f-%.2f" % (min(p["thr"].min() for p in preds[name]), max(p["thr"].max() for p in preds[name])))
    P("    F1 at validation threshold   :", np.round(val, 3))
    P("    F1 at test-selected threshold:", np.round(orc, 3), " (threshold", np.round(orc_thr, 2), ")")
open(f"{OUT}/events_stations.txt", "w").write(buf.getvalue())
