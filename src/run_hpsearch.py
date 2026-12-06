"""
run_hpsearch.py
===============
Per-model hyperparameter search.

Every model receives the same search budget: an 18-point grid, three search
seeds, and the configuration is chosen on the 2019 validation year only
(analysis/20_hpsearch_select.py).  The selected configuration of each model is
then trained with seeds 0-9 and scored on the 2020 test year.

    python -m src.run_hpsearch --phase search --workers 6
    python analysis/20_hpsearch_select.py
    python -m src.run_hpsearch --phase final  --workers 6

Everything that is not searched is passed exactly as in the reference matrix
(src/run_parallel.py with --single_bundle --station_emb 8), so the reference
grid point reproduces the reference run of the same seed.  A job whose
metrics.json exists is skipped, so an interrupted run can be restarted.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import queue
import subprocess
import sys
import threading
import time

BUNDLE = "outputs/bundle_main.npz"
NEURAL = ["mthab", "mlp", "lstm", "gru", "cnn_lstm", "tcn", "transformer", "stgcn",
          "mtgnn", "am_mtgnn", "mtgnn_nograph"]
MODELS = NEURAL + ["histgb"]

# 18-point grids; the reference configuration is one of the points
GRID_NN = dict(lr=[3e-4, 1e-3, 3e-3], width_mult=[0.5, 1.0, 2.0], dropout=[0.1, 0.3])
GRID_GBT = dict(gbt_lr=[0.03, 0.05, 0.1], gbt_iter=[100, 300, 600], gbt_leaves=[15, 31])
REF_NN = dict(lr=1e-3, width_mult=1.0, dropout=0.1)
REF_GBT = dict(gbt_lr=0.05, gbt_iter=300, gbt_leaves=31)

COST = {"mthab": 100, "cnn_lstm": 6, "transformer": 5, "am_mtgnn": 4, "mtgnn": 4,
        "mtgnn_nograph": 4, "stgcn": 4, "tcn": 4, "lstm": 4, "gru": 4, "mlp": 3, "histgb": 3}

_lock = threading.Lock()


def log(msg, fh=None):
    with _lock:
        print(msg, flush=True)
        if fh:
            fh.write(msg + "\n")
            fh.flush()


def grid(model):
    g = GRID_GBT if model == "histgb" else GRID_NN
    keys = list(g)
    return [dict(zip(keys, v)) for v in itertools.product(*(g[k] for k in keys))]


def cfg_id(cfg):
    return "_".join(f"{k.replace('gbt_', '').replace('width_mult', 'w')}{v:g}" for k, v in cfg.items())


def tag_of(model, cfg, seed):
    return f"{model}__{cfg_id(cfg)}__s{seed}"


def job_cmd(j, a):
    cmd = [sys.executable, "-m", "src.train",
           "--bundle", BUNDLE, "--outdir", a.outdir, "--tag", j["tag"],
           "--seed", str(j["seed"]), "--device", a.device,
           "--epochs", "60", "--patience", "15", "--batch_size", "256",
           "--channels", "32,64,128", "--select_metric", "auprc",
           "--station_emb", "8", "--save_val_preds",
           "--model", j["model"]]
    if j["model"] != "histgb":
        cmd += ["--reg_loss", "mse", "--cls_loss", "bce"]
        if a.phase == "final":
            cmd.append("--save_state")
    for k, v in j["cfg"].items():
        cmd += [f"--{k}", f"{v:g}"]
    return cmd


def build_jobs(a):
    models = [m for m in a.models.split(",") if m] or MODELS
    seeds = [int(s) for s in a.seeds.split(",")]
    jobs = []
    if a.phase == "search":
        for m in models:
            for cfg in grid(m):
                if a.ref_only and cfg != (REF_GBT if m == "histgb" else REF_NN):
                    continue
                for sd in seeds:
                    jobs.append(dict(model=m, cfg=cfg, seed=sd, tag=tag_of(m, cfg, sd)))
    else:
        sel = json.load(open(a.selection))
        for m in models:
            for sd in seeds:
                cfg = sel[m]["config"]
                jobs.append(dict(model=m, cfg=cfg, seed=sd, tag=tag_of(m, cfg, sd)))
    for j in jobs:
        j["done"] = os.path.exists(os.path.join(a.outdir, j["tag"], "metrics.json"))
    # interleave models so every model progresses together; longest jobs first within a round
    jobs.sort(key=lambda j: (j["seed"], -j["cfg"].get("width_mult", 1.0), -COST.get(j["model"], 5)))
    return jobs


def worker(jobs_q, a, state, fh):
    while True:
        try:
            j = jobs_q.get_nowait()
        except queue.Empty:
            return
        t0 = time.time()
        env = dict(os.environ)
        if j["model"] == "histgb":
            env.update(OMP_NUM_THREADS="8")
        r = subprocess.run(job_cmd(j, a), capture_output=True, text=True, env=env)
        dt = time.time() - t0
        with state["lock"]:
            state["finished"] += 1
            k = state["finished"]
        if r.returncode == 0:
            log(f"  [{k:3d}/{state['total']}] OK   {j['tag']:44s} {dt:6.0f}s", fh)
        else:
            state["failed"].append(j["tag"])
            err = (r.stderr.strip().splitlines() or ["?"])[-1]
            log(f"  [{k:3d}/{state['total']}] FAIL {j['tag']:44s} {dt:6.0f}s   {err[:120]}", fh)
        jobs_q.task_done()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["search", "final"], required=True)
    ap.add_argument("--models", default="")
    ap.add_argument("--seeds", default="", help="default: 0,1,2 (search) / 0..9 (final)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--outdir", default="outputs/hpsearch/runs")
    ap.add_argument("--selection", default="outputs/hpsearch/selection.json")
    ap.add_argument("--log", default="outputs/hpsearch/progress.log")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--ref_only", action="store_true",
                    help="search phase: only the reference grid point (reproduction check)")
    a = ap.parse_args()
    if not a.seeds:
        a.seeds = "0,1,2" if a.phase == "search" else ",".join(str(s) for s in range(10))

    jobs = build_jobs(a)
    todo = [j for j in jobs if not j["done"]]
    print(f"phase={a.phase}  jobs={len(jobs)}  done={len(jobs) - len(todo)}  todo={len(todo)}  "
          f"workers={a.workers}", flush=True)
    if a.plan:
        for j in todo[:20]:
            print("  ", " ".join(job_cmd(j, a)[3:]))
        return
    os.makedirs(a.outdir, exist_ok=True)
    fh = open(a.log, "a")
    log(f"=== {time.strftime('%F %T')}  phase={a.phase}  todo={len(todo)}  workers={a.workers}", fh)
    q = queue.Queue()
    for j in todo:
        q.put(j)
    state = dict(lock=threading.Lock(), finished=0, total=len(todo), failed=[])
    t0 = time.time()
    th = [threading.Thread(target=worker, args=(q, a, state, fh), daemon=True)
          for _ in range(a.workers)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    log(f"=== done in {(time.time() - t0) / 60:.1f} min; failed: {state['failed'] or 'none'}", fh)


if __name__ == "__main__":
    main()
