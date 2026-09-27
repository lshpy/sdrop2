#!/usr/bin/env bash
# =====================================================================
# CIFAR-100 | ResNet-18 | 100 epochs
# - GPU1: Random (fixed p=0.2) [starts immediately]
# - GPU0: Suppressor / Guided Dropout (DR schedule) [starts immediately]
# - Baseline: starts automatically on the free GPU once either finishes
# Logs: ./logs/*.log, summary CSV: ./logs/summary_c100_r18_100ep.csv
# =====================================================================

set -euo pipefail

# ---------------------------
# Common hyperparameters
# ---------------------------
DATASET=cifar100
ARCH=resnet18
EPOCHS=100
BS=256
LR=0.1
WD=5e-4
SCHED=cosine

# Directories
mkdir -p logs

# ---------------------------
# (recommended) avoid memory fragmentation
# ---------------------------
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256,expandable_segments:True

# ---------------------------
# Job definitions
# ---------------------------
BASELINE_DIR="runs/c100_r18_baseline_100"
RANDOM_DIR="runs/c100_r18_random_fixed_100"
SUPPR_DIR="runs/c100_r18_suppressor_dr_100"

# Random: p fixed at 0.2 for 100 epochs
RANDOM_PSCHED="1-100@0.2"

# Suppressor/Guided (DR): extended to 100 epochs
# 1–40: p=0.0 | 41–70: p=0.20 | 71–90: p=0.15 | 91–100: p=0.10
SUPPR_PSCHED="1-40@0.0,41-70@0.20,71-90@0.15,91-100@0.10"

# ---------------------------
# Utilities
# ---------------------------
is_alive() { kill -0 "$1" 2>/dev/null; }

# Launch function (stdout: PID only, messages go to stderr)
run_job() {
  local gpu="$1"; shift
  local name="$1"; shift
  local log="logs/${name}.log"

  echo "[$(date '+%F %T')] LAUNCH ${name} on GPU${gpu} -> ${log}" >&2
  CUDA_VISIBLE_DEVICES="${gpu}" "$@" > "${log}" 2>&1 &
  echo $!  # PID only on stdout
}

# Result parser
parse_and_append_summary() {
  local name="$1"
  local savedir="$2"
  local log="logs/${name}.log"
  local summary="logs/summary_c100_r18_100ep.csv"

  [[ -f "${summary}" ]] || echo "job,method,save_dir,best_val_acc,final_test_acc,log_path" > "${summary}"

  local metrics
  metrics=$(awk '
  {
    if ($0 ~ /val [0-9.]+\/[0-9.]+/) {
      if (match($0, /val [0-9.]+\/([0-9.]+)/, m)) {
        acc = m[1] + 0.0
        if (acc > best) best = acc
      }
    }
    if ($0 ~ /\[TEST\] [0-9.]+\/[0-9.]+/) {
      if (match($0, /\[TEST\] [0-9.]+\/([0-9.]+)/, t)) {
        test = t[1] + 0.0
      }
    }
  }
  END {
    if (best == 0) best = -1
    if (test == 0) test = -1
    printf("%.2f,%.2f\n", best, test)
  }' "${log}" 2>/dev/null || echo "-1,-1")

  local best_val_acc="$(echo "${metrics}" | cut -d',' -f1)"
  local final_test_acc="$(echo "${metrics}" | cut -d',' -f2)"

  local method="unknown"
  [[ "${name}" == random* ]] && method="random"
  [[ "${name}" == suppressor* ]] && method="suppressor"
  [[ "${name}" == baseline* ]] && method="baseline"

  echo "${name},${method},${savedir},${best_val_acc},${final_test_acc},${log}" >> "${summary}"
  echo "[$(date '+%F %T')] SUMMARY <- ${name}: best_val=${best_val_acc}, test=${final_test_acc}" >&2
}

# ---------------------------
# 1) Run both jobs in parallel
# ---------------------------
PID_RANDOM=$(run_job 1 "random_fixed_100" \
  python3 -u main.py \
    --dataset "${DATASET}" --arch "${ARCH}" --method random \
    --epochs "${EPOCHS}" --batch_size "${BS}" --lr "${LR}" --wd "${WD}" --lr_sched "${SCHED}" \
    --p_schedule "${RANDOM_PSCHED}" \
    --min_keep 0.6 \
    --save_dir "${RANDOM_DIR}" )

PID_SUPPR=$(run_job 0 "suppressor_dr_100" \
  python3 -u main.py \
    --dataset "${DATASET}" --arch "${ARCH}" --method suppressor \
    --epochs "${EPOCHS}" --batch_size "${BS}" --lr "${LR}" --wd "${WD}" --lr_sched "${SCHED}" \
    --p_schedule "${SUPPR_PSCHED}" \
    --ema_alpha 0.9 --min_keep 0.6 --gumbel_T 0.7 --mix_random 0.2 \
    --alpha 1e-4 --beta 0.75 --win 5 \
    --save_dir "${SUPPR_DIR}" )

echo "[INFO] Running... PIDs -> random:${PID_RANDOM} | suppressor:${PID_SUPPR}" >&2
echo "[INFO] Tail logs:" >&2
echo "  tail -f logs/random_fixed_100.log" >&2
echo "  tail -f logs/suppressor_dr_100.log" >&2

# ---------------------------
# 2) Poll until either finishes, then start Baseline
# (compatible with shells without wait -n)
# ---------------------------
while is_alive "${PID_RANDOM}" && is_alive "${PID_SUPPR}"; do
  sleep 5
done

# Pick the free GPU
BASE_GPU=0
if ! is_alive "${PID_RANDOM}"; then
  BASE_GPU=1  # GPU1 is free if random finished
elif ! is_alive "${PID_SUPPR}"; then
  BASE_GPU=0  # GPU0 is free if suppressor finished
fi

PID_BASELINE=$(run_job "${BASE_GPU}" "baseline_100" \
  python3 -u main.py \
    --dataset "${DATASET}" --arch "${ARCH}" --method baseline \
    --epochs "${EPOCHS}" --batch_size "${BS}" --lr "${LR}" --wd "${WD}" --lr_sched "${SCHED}" \
    --save_dir "${BASELINE_DIR}" )

echo "[INFO] Baseline launched on GPU${BASE_GPU}. PID -> ${PID_BASELINE}" >&2
echo "  tail -f logs/baseline_100.log" >&2

# ---------------------------
# 3) Wait for all jobs (continue regardless of success/failure)
# ---------------------------
wait "${PID_RANDOM}" 2>/dev/null || true
wait "${PID_SUPPR}" 2>/dev/null || true
wait "${PID_BASELINE}" 2>/dev/null || true

# ---------------------------
# 4) Build the summary CSV
# ---------------------------
parse_and_append_summary "random_fixed_100"   "${RANDOM_DIR}"
parse_and_append_summary "suppressor_dr_100"  "${SUPPR_DIR}"
parse_and_append_summary "baseline_100"       "${BASELINE_DIR}"

echo "=============================================================" >&2
echo "[DONE] All jobs finished." >&2
echo "Summary -> logs/summary_c100_r18_100ep.csv" >&2
cat logs/summary_c100_r18_100ep.csv
echo "Logs     -> logs/*.log" >&2
echo "=============================================================" >&2
