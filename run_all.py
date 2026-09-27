# run_all.py (multi-GPU parallel scheduling version)
import os
import subprocess
from itertools import product
from datetime import datetime
import time

# =========================
# Common settings
# =========================
PYTHON = "python"          # uses the venv python if a venv is active
MAIN   = "main.py"

# GPUs to use
GPUS = ["0"]

# Max concurrent processes (usually equal to the number of GPUs)
MAX_PARALLEL = len(GPUS)

# =========================
# Experiment grid
# =========================
DATASETS = ["cifar100"]
ARCHES   = ["wideresnet28x10"]
METHODS  = ["suppressor", "suppressor_topk"]

EPOCHS   = 200
BATCH    = 256
LR       = 0.1
WD       = "5e-4"
LR_SCHED = "cosine"
SEED     = 0
WORKERS  = 8
VAL_RATIO = 0.1
LIGHT_AUG = False  # only relevant for Tiny ImageNet

# =========================
# p-schedule helpers
# =========================
def sched_fixed(p: float, epochs: int) -> str:
    """Keep p fixed for all epochs"""
    return f"1-{epochs}@{p:.2f}"

def sched_stage(stages) -> str:
    """
    stages: list of (start, end, p)
    e.g. [(1,40,0.0),(41,120,0.2),(121,160,0.15),(161,200,0.10)]
    """
    return ",".join([f"{s}-{e}@{p:.2f}" for (s, e, p) in stages])

# =========================
# Schedule presets (following the Guided Dropout paper schedules)
# =========================
P_SCHEDULES = {
    "baseline":         sched_fixed(0.0, EPOCHS),
    "random":           sched_fixed(0.20, EPOCHS),  # for reference

    # Guided Dropout (DR style): 40-epoch burn-in, then 0.20 → 0.15 → 0.10
    "suppressor": sched_stage([
        (1, 40, 0.00),    # burn-in: learn strength
        (41, 100, 0.20),  # +60 ep
        (101, 150, 0.15), # +50 ep
        (151, 200, 0.10)  # +50 ep
    ]),

    # Guided Dropout (top-k style): alternating on/off
    "suppressor_topk": sched_stage([
        (1, 40, 0.00),    # burn-in
        (41, 50, 0.20),   # 10 ep on
        (51, 90, 0.00),   # 40 ep off
        (91, 100, 0.15),  # 10 ep on
        (101, 140, 0.00), # 40 ep off
        (141, 150, 0.10), # 10 ep on
        (151, 200, 0.00)  # 50 ep off
    ]),
}

# =========================
# Suppressor-family hyperparameters (stabilisation + prevent over-dropping)
# =========================
SUPPRESSOR_ARGS = dict(
    k0=1.0,
    alpha=1e-4,
    beta=0.75,
    win=5,
    ema_alpha=0.99,   # ↑ stronger EMA smoothing of scores
    gumbel_T=0.7,     # overridden to 1e-6 for topk below
    mix_random=0.1,   # overridden to 0.0 for topk below
    layer_p_pow=0.7,
    min_keep=0.90,    # ← keep at least 90% of channels per layer (actual drop ≤ 10%)
)

# =========================
# Utilities
# =========================
def make_save_dir(dataset, arch, method):
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return os.path.join("runs", f"{dataset}_{arch}_{method}_e{EPOCHS}_{ts}")

def build_cmd(dataset, arch, method):
    save_dir = make_save_dir(dataset, arch, method)

    base = [
        PYTHON, "-u", MAIN,
        "--dataset", dataset,
        "--arch", arch,
        "--method", method,
        "--epochs", str(EPOCHS),
        "--batch_size", str(BATCH),
        "--lr", str(LR),
        "--wd", str(WD),
        "--lr_sched", LR_SCHED,
        "--workers", str(WORKERS),
        "--seed", str(SEED),
        "--save_dir", save_dir,
        "--p_schedule", P_SCHEDULES[method],
    ]

    # --- Dataset-specific options ---
    if dataset in ("cifar10", "cifar100"):
        base += ["--val_ratio", str(VAL_RATIO)]
    elif dataset == "svhn":
        base += ["--val_ratio", str(VAL_RATIO)]
        if LIGHT_AUG:
            base += ["--light_aug"]
    elif dataset == "tinyimagenet":
        if LIGHT_AUG:
            base += ["--light_aug"]

    # --- Shared suppressor / suppressor_topk hyperparameters ---
    if method in ("suppressor", "suppressor_topk"):
        base += [
            "--k0", str(SUPPRESSOR_ARGS["k0"]),
            "--alpha", str(SUPPRESSOR_ARGS["alpha"]),
            "--beta", str(SUPPRESSOR_ARGS["beta"]),
            "--win", str(SUPPRESSOR_ARGS["win"]),
            "--ema_alpha", str(SUPPRESSOR_ARGS["ema_alpha"]),
            "--gumbel_T", str(SUPPRESSOR_ARGS["gumbel_T"]),
            "--mix_random", str(SUPPRESSOR_ARGS["mix_random"]),
            "--layer_p_pow", str(SUPPRESSOR_ARGS["layer_p_pow"]),
            "--min_keep", str(SUPPRESSOR_ARGS["min_keep"]),
        ]

    # --- suppressor_topk-specific overrides ---
    if method == "suppressor_topk":
        base += ["--gumbel_T", "1e-6", "--mix_random", "0.0"]

    return base

def run_cmd_on_gpu(cmd, gpu_id):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu_id
    print(f"[RUN][GPU{gpu_id}] {' '.join(cmd)}")
    proc = subprocess.Popen(cmd, env=env)
    return proc

def main():
    os.makedirs("runs", exist_ok=True)

    jobs = []
    for dataset, arch, method in product(DATASETS, ARCHES, METHODS):
        cmd = build_cmd(dataset, arch, method)
        jobs.append(cmd)

    active = []
    gpu_idx = 0

    while jobs or active:
        # Launch as many as slots allow
        while jobs and len(active) < MAX_PARALLEL:
            gpu_id = GPUS[gpu_idx % len(GPUS)]
            gpu_idx += 1
            cmd = jobs.pop(0)
            p = run_cmd_on_gpu(cmd, gpu_id)
            active.append((p, gpu_id))

        # Check running processes
        still_active = []
        for p, gid in active:
            ret = p.poll()
            if ret is None:
                still_active.append((p, gid))
            else:
                print(f"[DONE][GPU{gid}] exit_code={ret}")
        active = still_active

        if active and len(active) >= MAX_PARALLEL:
            time.sleep(1)

    print("[DONE] All experiments completed.")

if __name__ == "__main__":
    main()
