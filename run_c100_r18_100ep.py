#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CIFAR-100 | ResNet-18 | 100 epochs
- GPU1: Random (fixed p=0.2) [starts immediately]
- GPU0: Suppressor / Guided Dropout (DR schedule) [starts immediately]
- Baseline: starts automatically on the free GPU once either finishes
Logs: ./logs/*.log, summary CSV: ./logs/summary_c100_r18_100ep.csv
Usage: python run_c100_r18_100ep.py
"""

import os
import re
import csv
import time
import signal
import datetime
import subprocess
from pathlib import Path
from typing import List, Optional

# =========================
# Common hyperparameters
# =========================
DATASET = "cifar100"
ARCH = "resnet18"
EPOCHS = 100
BS = 256
LR = 0.1
WD = 5e-4
SCHED = "cosine"

# Directories
LOG_DIR = Path("logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)

BASELINE_DIR = "runs/c100_r18_baseline_100"
RANDOM_DIR   = "runs/c100_r18_random_fixed_100"
SUPPR_DIR    = "runs/c100_r18_suppressor_dr_100"

# p-schedule
RANDOM_PSCHED = "1-100@0.2"
SUPPR_PSCHED  = "1-40@0.0,41-70@0.20,71-90@0.15,91-100@0.10"

# Reduce memory fragmentation (optional)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:256,expandable_segments:True")

# =========================
# Utilities
# =========================
def now() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def run_job(gpu: int, name: str, cmd: List[str]) -> subprocess.Popen:
    """
    - Redirect stdout/stderr to logs/<name>.log
    - Set CUDA_VISIBLE_DEVICES
    - Run in the background and return the Popen object
    """
    log_path = LOG_DIR / f"{name}.log"
    print(f"[{now()}] LAUNCH {name} on GPU{gpu} -> {log_path}")
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    log_f = open(log_path, "w", buffering=1)  # line-buffered
    # Note: log_f is left open so the parser can read it when the process exits
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env)
    proc._log_file = log_f  # kept so it can be closed later
    proc._name = name
    proc._log_path = str(log_path)
    return proc

def is_alive(proc: Optional[subprocess.Popen]) -> bool:
    return (proc is not None) and (proc.poll() is None)

def wait_all(procs: List[subprocess.Popen]):
    for p in procs:
        if p is None: 
            continue
        try:
            p.wait()
        except Exception:
            pass

def close_logs(procs: List[subprocess.Popen]):
    for p in procs:
        if p is None:
            continue
        try:
            lf = getattr(p, "_log_file", None)
            if lf and not lf.closed:
                lf.flush()
                lf.close()
        except Exception:
            pass

def graceful_terminate(proc: subprocess.Popen, timeout: float = 10.0):
    if not is_alive(proc): 
        return
    try:
        proc.terminate()
        t0 = time.time()
        while is_alive(proc) and time.time() - t0 < timeout:
            time.sleep(0.2)
        if is_alive(proc):
            proc.kill()
    except Exception:
        pass

VAL_RE  = re.compile(r"val\s+[0-9.]+/([0-9.]+)")
TEST_RE = re.compile(r"\[TEST\]\s+[0-9.]+/([0-9.]+)")

def parse_log_best_val_and_last_test(log_path: str):
    best_val = -1.0
    last_test = -1.0
    if not os.path.exists(log_path):
        return best_val, last_test
    try:
        with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                m = VAL_RE.search(line)
                if m:
                    try:
                        acc = float(m.group(1))
                        if acc > best_val:
                            best_val = acc
                    except ValueError:
                        pass
                t = TEST_RE.search(line)
                if t:
                    try:
                        last_test = float(t.group(1))
                    except ValueError:
                        pass
    except Exception:
        pass
    return round(best_val, 2), round(last_test, 2)

def append_summary_row(summary_csv: Path, job: str, method: str, save_dir: str, log_path: str):
    best_val, last_test = parse_log_best_val_and_last_test(log_path)
    header = ["job", "method", "save_dir", "best_val_acc", "final_test_acc", "log_path"]
    newfile = not summary_csv.exists()
    with open(summary_csv, "a", newline="") as f:
        w = csv.writer(f)
        if newfile:
            w.writerow(header)
        w.writerow([job, method, save_dir, best_val, last_test, log_path])
    print(f"[{now()}] SUMMARY <- {job}: best_val={best_val}, test={last_test}")

def main():
    # ---------------------------
    # 1) Run both jobs in parallel
    # ---------------------------
    random_cmd = [
        "python3", "-u", "main.py",
        "--dataset", DATASET, "--arch", ARCH, "--method", "random",
        "--epochs", str(EPOCHS), "--batch_size", str(BS),
        "--lr", str(LR), "--wd", str(WD), "--lr_sched", SCHED,
        "--p_schedule", RANDOM_PSCHED,
        "--min_keep", "0.6",
        "--save_dir", RANDOM_DIR,
    ]
    suppressor_cmd = [
        "python3", "-u", "main.py",
        "--dataset", DATASET, "--arch", ARCH, "--method", "suppressor",
        "--epochs", str(EPOCHS), "--batch_size", str(BS),
        "--lr", str(LR), "--wd", str(WD), "--lr_sched", SCHED,
        "--p_schedule", SUPPR_PSCHED,
        "--ema_alpha", "0.9", "--min_keep", "0.6",
        "--gumbel_T", "0.7", "--mix_random", "0.2",
        "--alpha", "1e-4", "--beta", "0.75", "--win", "5",
        "--save_dir", SUPPR_DIR,
    ]

    # GPU1: random, GPU0: suppressor
    p_random = run_job(1, "random_fixed_100", random_cmd)
    p_suppr  = run_job(0, "suppressor_dr_100", suppressor_cmd)

    print(f"[{now()}] Running... PIDs -> random:{p_random.pid} | suppressor:{p_suppr.pid}")
    print(f"[{now()}] Tail logs:")
    print(f"  tail -f {LOG_DIR/'random_fixed_100.log'}")
    print(f"  tail -f {LOG_DIR/'suppressor_dr_100.log'}")

    # ---------------------------
    # 2) Start Baseline once either finishes
    # ---------------------------
    while is_alive(p_random) and is_alive(p_suppr):
        time.sleep(5)

    # Pick the free GPU
    base_gpu = 0
    if not is_alive(p_random):
        base_gpu = 1  # random done → GPU1 free
    elif not is_alive(p_suppr):
        base_gpu = 0  # suppressor done → GPU0 free

    baseline_cmd = [
        "python3", "-u", "main.py",
        "--dataset", DATASET, "--arch", ARCH, "--method", "baseline",
        "--epochs", str(EPOCHS), "--batch_size", str(BS),
        "--lr", str(LR), "--wd", str(WD), "--lr_sched", SCHED,
        "--save_dir", BASELINE_DIR,
    ]
    p_base = run_job(base_gpu, "baseline_100", baseline_cmd)
    print(f"[{now()}] Baseline launched on GPU{base_gpu}. PID -> {p_base.pid}")
    print(f"  tail -f {LOG_DIR/'baseline_100.log'}")

    # ---------------------------
    # 3) Wait for all jobs
    # ---------------------------
    try:
        wait_all([p_random, p_suppr, p_base])
    finally:
        close_logs([p_random, p_suppr, p_base])

    # ---------------------------
    # 4) Summary CSV
    # ---------------------------
    summary_csv = LOG_DIR / "summary_c100_r18_100ep.csv"
    append_summary_row(summary_csv, "random_fixed_100",  "random",     RANDOM_DIR, str(LOG_DIR / "random_fixed_100.log"))
    append_summary_row(summary_csv, "suppressor_dr_100", "suppressor", SUPPR_DIR,   str(LOG_DIR / "suppressor_dr_100.log"))
    append_summary_row(summary_csv, "baseline_100",      "baseline",   BASELINE_DIR, str(LOG_DIR / "baseline_100.log"))

    print("="*60)
    print("[DONE] All jobs finished.")
    print(f"Summary -> {summary_csv}")
    print(f"Logs    -> {LOG_DIR}/*.log")
    print("="*60)

def on_sigint(sig, frame):
    print(f"\n[{now()}] Caught signal {sig}. Exiting gracefully...")
    # The main loop closes all processes, so only print a message here
    raise SystemExit(1)

if __name__ == "__main__":
    signal.signal(signal.SIGINT, on_sigint)
    main()
