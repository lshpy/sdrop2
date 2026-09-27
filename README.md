> **Archived early prototype.** Kept for history only. The maintained Suppressive Dropout (SDrop) code is at https://github.com/lshpy/sdrop.

# SDrop iteration 2

Second iteration of Suppressive Dropout (SDrop): channel dropout guided by an analytic, LRN-style suppressor score, with epoch-wise dropout-rate (p) schedules, compared against no dropout and random dropout.

## What it does

- `main.py`: argument parsing and pipeline. Datasets `cifar10`, `cifar100`, `svhn`, `tinyimagenet`; architectures `resnet18`, `wideresnet28x10`; methods `baseline`, `random`, `suppressor`, `suppressor_topk`. Suppressor hyperparameters: `--k0 --alpha --beta --win --ema_alpha --gumbel_T --mix_random`; p schedule via `--p_schedule "start-end@p,..."`, plus `--layer_p_pow` and `--min_keep`.
- `train.py`: SGD (momentum 0.9) with cosine LR, optional AMP, injects the scheduled p into the model each epoch; the guard mechanism is kept but disabled ("option A").
- `run_all.py`: multi-GPU scheduler over a grid (as committed: CIFAR-100, WRN-28-10, `suppressor` and `suppressor_topk`, 200 epochs) with schedule presets following the Guided Dropout paper (DR-style and top-k on/off).
- `run_c100_r18_100ep.py` / `run_c100_r18_100ep.sh`: CIFAR-100 / ResNet-18 / 100 epochs on two GPUs: random (fixed p=0.2) and suppressor (DR schedule) in parallel, then baseline on whichever GPU frees first; logs to `./logs/`, summary CSV `./logs/summary_c100_r18_100ep.csv`.
- `code.ipynb`: intended project layout, example command lines, and the `modules/data_loaders.py` source (CIFAR / SVHN / Tiny ImageNet loaders).

Note: `main.py` / `train.py` import `utils/`, `modules/` and `models/` packages (seed, logger, data loaders, schedule, guards, suppressor, ResNet-18 / WRN-28-10) that are not committed here, apart from the data-loader code inside `code.ipynb`, so the scripts do not run as-is.

## How to run (with the missing packages in place)

```bash
pip install -r requirements.txt

python3 -u main.py --dataset cifar100 --arch resnet18 --method suppressor \
  --epochs 100 --batch_size 256 --lr 0.1 --wd 5e-4 --lr_sched cosine \
  --p_schedule "1-40@0.0,41-70@0.20,71-90@0.15,91-100@0.10" \
  --ema_alpha 0.9 --min_keep 0.6 --gumbel_T 0.7 --mix_random 0.2 \
  --alpha 1e-4 --beta 0.75 --win 5 \
  --save_dir runs/c100_r18_suppressor_dr

python run_c100_r18_100ep.py      # or: bash run_c100_r18_100ep.sh
python run_all.py
```

## Status

Early prototype; no results are included in this repository.

More projects: https://github.com/lshpy
