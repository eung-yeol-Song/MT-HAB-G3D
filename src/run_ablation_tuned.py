"""
run_ablation_tuned.py
=====================
Ablation variants and single-task controls of the proposed model at the
configuration selected by the hyperparameter search
(outputs/hpsearch/selection.json, key "mthab").

Every row changes exactly one ingredient relative to the selected configuration,
with the same variant definitions as src/run_ablation.py (CONFIGS) and the same
single-task controls as the reference matrix (--task cls / --task reg).  The
unmodified row is the search run itself (outputs/hpsearch/runs/mthab__<cfg>__s*);
`full_s0` is retrained here once as a reproduction check of the command line.

    python -m src.run_ablation_tuned --workers 12
    python -m src.run_ablation_tuned --plan

A job whose metrics.json exists is skipped, so an interrupted run can be restarted.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time

from .run_ablation import CONFIGS, bundle_path

VARIANTS = ["plus_station_graph", "no_station_emb", "no_log_target", "window_5", "lam_0.2", "lam_2.0",
            "residual_head", "wbce", "plus_doy", "plus_rthist", "plus_doy_rthist"]
SINGLE = {"cls_only": "cls", "reg_only": "reg"}

_lock = threading.Lock()


def log(msg, fh=None):
    with _lock:
        print(msg, flush=True)
        if fh:
            fh.write(msg + "\n")
            fh.flush()


def job_cmd(key, seed, sel, a):
    cfg = CONFIGS["full" if (key == "full" or key in SINGLE) else key]
    cmd = [sys.executable, "-m", "src.train",
           "--bundle", bundle_path(cfg), "--outdir", a.outdir, "--tag", f"{key}_s{seed}",
           "--seed", str(seed), "--device", a.device,
           "--epochs", "60", "--patience", "15", "--batch_size", "256",
           "--channels", "32,64,128", "--select_metric", "auprc",
           "--station_emb", str(cfg["station_emb"]), "--save_val_preds", "--save_state",
           "--model", "mthab", "--reg_loss", "mse", "--cls_loss", cfg.get("cls_loss", "bce")]
    for k, v in sel.items():
        cmd += [f"--{k}", f"{v:g}"]
    if "lam" in cfg:
        cmd += ["--lam", str(cfg["lam"])]
    if cfg.get("residual"):
        cmd.append("--residual")
    if key in SINGLE:
        cmd += ["--task", SINGLE[key]]
    return cmd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="comma-separated keys")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--outdir", default="outputs/hpsearch/ablation_tuned/runs")
    ap.add_argument("--selection", default="outputs/hpsearch/selection.json")
    ap.add_argument("--log", default="outputs/hpsearch/ablation_tuned/progress.log")
    ap.add_argument("--plan", action="store_true")
    a = ap.parse_args()

    sel = json.load(open(a.selection))["mthab"]["config"]
    keys = list(SINGLE) + VARIANTS
    if a.only:
        keys = [k for k in keys if k in a.only.split(",")]
    jobs = ([] if a.only else [("full", 0)]) + [(k, sd) for sd in range(a.seeds) for k in keys]
    for k, _ in jobs:
        cfg = CONFIGS["full" if (k == "full" or k in SINGLE) else k]
        if not os.path.exists(bundle_path(cfg)):
            raise SystemExit(f"missing bundle for {k}: {bundle_path(cfg)}")
    todo = [j for j in jobs if not os.path.exists(os.path.join(a.outdir, f"{j[0]}_s{j[1]}", "metrics.json"))]
    print(f"selected configuration: {sel}\njobs={len(jobs)}  done={len(jobs) - len(todo)}  todo={len(todo)}  "
          f"workers={a.workers}", flush=True)
    if a.plan:
        seen = set()
        for k, sd in todo:
            if k not in seen:
                seen.add(k)
                print("  ", " ".join(job_cmd(k, sd, sel, a)[3:]))
        return
    os.makedirs(a.outdir, exist_ok=True)
    fh = open(a.log, "a")
    log(f"=== {time.strftime('%F %T')}  todo={len(todo)}  workers={a.workers}", fh)
    q = queue.Queue()
    for j in todo:
        q.put(j)
    state = dict(lock=threading.Lock(), finished=0, total=len(todo), failed=[])

    def worker():
        while True:
            try:
                k, sd = q.get_nowait()
            except queue.Empty:
                return
            t0 = time.time()
            r = subprocess.run(job_cmd(k, sd, sel, a), capture_output=True, text=True)
            dt = time.time() - t0
            with state["lock"]:
                state["finished"] += 1
                n = state["finished"]
            tag = f"{k}_s{sd}"
            if r.returncode == 0:
                log(f"  [{n:3d}/{state['total']}] OK   {tag:28s} {dt:6.0f}s", fh)
            else:
                state["failed"].append(tag)
                err = (r.stderr.strip().splitlines() or ["?"])[-1]
                log(f"  [{n:3d}/{state['total']}] FAIL {tag:28s} {dt:6.0f}s   {err[:120]}", fh)
            q.task_done()

    t0 = time.time()
    th = [threading.Thread(target=worker, daemon=True) for _ in range(a.workers)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    log(f"=== done in {(time.time() - t0) / 60:.1f} min; failed: {state['failed'] or 'none'}", fh)


if __name__ == "__main__":
    main()
