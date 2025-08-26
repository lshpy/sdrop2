# run_all.py (멀티 GPU 병렬 스케줄링 버전)
import os
import subprocess
from itertools import product
from datetime import datetime
import time

# =========================
# 공통 설정
# =========================
PYTHON = "python"          # venv 활성화되어 있으면 그 python 사용
MAIN   = "main.py"

# 사용할 GPU 리스트
GPUS = ["0"]

# 동시에 돌릴 최대 프로세스 수 (보통 GPU 수와 동일)
MAX_PARALLEL = len(GPUS)

# =========================
# 실험 그리드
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
LIGHT_AUG = False  # Tiny가 아니라면 의미 없음

# =========================
# p 스케줄 헬퍼
# =========================
def sched_fixed(p: float, epochs: int) -> str:
    """전체 에폭 동안 p 고정"""
    return f"1-{epochs}@{p:.2f}"

def sched_stage(stages) -> str:
    """
    stages: list of (start, end, p)
    예) [(1,40,0.0),(41,120,0.2),(121,160,0.15),(161,200,0.10)]
    """
    return ",".join([f"{s}-{e}@{p:.2f}" for (s, e, p) in stages])

# =========================
# 스케줄 프리셋 (Guided Dropout 논문 스케줄 적용)
# =========================
P_SCHEDULES = {
    "baseline":         sched_fixed(0.0, EPOCHS),
    "random":           sched_fixed(0.20, EPOCHS),  # 참조용

    # Guided Dropout (DR 스타일): 40ep burn-in 후 0.20 → 0.15 → 0.10
    "suppressor": sched_stage([
        (1, 40, 0.00),    # burn-in: strength 학습
        (41, 100, 0.20),  # +60 ep
        (101, 150, 0.15), # +50 ep
        (151, 200, 0.10)  # +50 ep
    ]),

    # Guided Dropout (Top-k 스타일): on/off 교대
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
# suppressor 계열 하이퍼 (안정화 + 과도드롭 방지)
# =========================
SUPPRESSOR_ARGS = dict(
    k0=1.0,
    alpha=1e-4,
    beta=0.75,
    win=5,
    ema_alpha=0.99,   # ↑ 점수 EMA 완충
    gumbel_T=0.7,     # topk는 아래에서 1e-6으로 덮어씀
    mix_random=0.1,   # topk는 아래에서 0.0으로 덮어씀
    layer_p_pow=0.7,
    min_keep=0.90,    # ← 레이어당 최소 90% 채널 유지(실제 드롭 ≤ 10%)
)

# =========================
# 유틸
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

    # --- 데이터셋별 옵션 ---
    if dataset in ("cifar10", "cifar100"):
        base += ["--val_ratio", str(VAL_RATIO)]
    elif dataset == "svhn":
        base += ["--val_ratio", str(VAL_RATIO)]
        if LIGHT_AUG:
            base += ["--light_aug"]
    elif dataset == "tinyimagenet":
        if LIGHT_AUG:
            base += ["--light_aug"]

    # --- suppressor / suppressor_topk 공통 하이퍼 ---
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

    # --- suppressor_topk 전용 덮어쓰기 ---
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
        # 시작 가능한 만큼 실행
        while jobs and len(active) < MAX_PARALLEL:
            gpu_id = GPUS[gpu_idx % len(GPUS)]
            gpu_idx += 1
            cmd = jobs.pop(0)
            p = run_cmd_on_gpu(cmd, gpu_id)
            active.append((p, gpu_id))

        # 진행 중 프로세스 확인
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
