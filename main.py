# main.py
import os
import argparse
import torch

from utils.seed import set_seed
from train import train

# ✅ 단일 로더 스위치로 사용 (네가 만든 helpers에 맞춰서 import)
from modules.data_loaders import (
    get_cifar_loaders,           # (dataset, data_dir, batch, workers, val_ratio, seed)
    get_svhn_loaders,            # (data_dir, batch_size, workers, val_ratio, seed, use_extra_svhn, augment)
    get_tiny_imagenet_loaders    # (data_dir, batch_size, workers, augment, size)
)

def parse_args():
    ap = argparse.ArgumentParser()

    # -----------------------------
    # 데이터 / 일반 하이퍼
    # -----------------------------
    ap.add_argument('--dataset', type=str, default='cifar10',
                    choices=['cifar10', 'cifar100', 'svhn', 'tinyimagenet'])
    ap.add_argument('--data_dir', type=str, default='./data')
    ap.add_argument('--save_dir', type=str, default='./runs')
    ap.add_argument('--epochs', type=int, default=120)
    ap.add_argument('--batch_size', type=int, default=256)
    ap.add_argument('--lr', type=float, default=0.1)
    ap.add_argument('--wd', type=float, default=5e-4)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--val_ratio', type=float, default=0.1,
                    help='SVHN/CIFAR에서만 사용. Tiny ImageNet은 자체 val 사용')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--amp', action='store_true')

    # -----------------------------
    # 방법 선택
    # -----------------------------
    ap.add_argument('--method', type=str, default='baseline',
                    choices=['baseline', 'random', 'suppressor', 'suppressor_topk'])

    # -----------------------------
    # 스케줄/공통 옵션
    # -----------------------------
    ap.add_argument('--p_schedule', type=str,
                    default='1-10@0.0,11-30@0.05,31-80@0.10,81-100@0.05,101-120@0.0')
    ap.add_argument('--layer_p_pow', type=float, default=0.7)
    ap.add_argument('--min_keep', type=float, default=0.6)

    # -----------------------------
    # suppressor 전용 하이퍼
    # -----------------------------
    ap.add_argument('--k0', type=float, default=1.0)
    ap.add_argument('--alpha', type=float, default=1e-4)
    ap.add_argument('--beta', type=float, default=0.75)
    ap.add_argument('--win', type=int, default=5)
    ap.add_argument('--ema_alpha', type=float, default=0.9)
    ap.add_argument('--gumbel_T', type=float, default=0.7,
                    help='Gumbel temperature (작을수록 결정론에 가까움)')
    ap.add_argument('--mix_random', type=float, default=0.2,
                    help='결정론 억제에 소량의 랜덤 억제를 혼합')

    # -----------------------------
    # 모델/스케줄러
    # -----------------------------
    ap.add_argument('--arch', type=str, default='resnet18',
                    choices=['resnet18', 'wideresnet28x10'])
    ap.add_argument('--lr_sched', type=str, default='cosine',
                    choices=['cosine', 'none'])

    # -----------------------------
    # 데이터셋별 추가 옵션
    # -----------------------------
    ap.add_argument('--use_extra_svhn', action='store_true')
    ap.add_argument('--light_aug', action='store_true')
    ap.add_argument('--tiny_size', type=int, default=64)

    # -----------------------------
    # 🔒 p 고정 락(LOCK) 플래그 (run_all.py에서 넘겨줌)
    # -----------------------------
    ap.add_argument('--force_fixed_random_p', action='store_true')
    ap.add_argument('--fixed_random_p', type=float, default=0.2)
    ap.add_argument('--force_fixed_topk_p', action='store_true')
    ap.add_argument('--fixed_topk_p', type=float, default=0.2)

    return ap.parse_args()


def build_model(args, num_classes):
    if args.arch == 'resnet18':
        from models.resnet18 import build_resnet18
        model = build_resnet18(
            method=args.method,
            num_classes=num_classes,
            k0=args.k0, alpha=args.alpha, beta=args.beta, win=args.win,
            ema_alpha=args.ema_alpha, min_keep=args.min_keep,
            gumbel_T=args.gumbel_T, mix_random=args.mix_random,
            depth_weight_pow=args.layer_p_pow
        )
    elif args.arch == 'wideresnet28x10':
        from models.wideresnet28x10 import build_wideresnet28x10
        model = build_wideresnet28x10(
            method=args.method,
            num_classes=num_classes,
            k0=args.k0, alpha=args.alpha, beta=args.beta, win=args.win,
            ema_alpha=args.ema_alpha, min_keep=args.min_keep,
            gumbel_T=args.gumbel_T, mix_random=args.mix_random,
            depth_weight_pow=args.layer_p_pow
        )
    else:
        raise NotImplementedError(f'Unsupported arch: {args.arch}')
    return model


def route_loaders(args):
    name = args.dataset.lower()
    if name in ('cifar10', 'cifar100'):
        return get_cifar_loaders(
            name, args.data_dir, args.batch_size,
            args.workers, args.val_ratio, args.seed
        )
    elif name == 'svhn':
        return get_svhn_loaders(
            data_dir=args.data_dir,
            batch_size=args.batch_size,
            workers=args.workers,
            val_ratio=args.val_ratio,
            seed=args.seed,
            use_extra_svhn=args.use_extra_svhn,
            augment=not args.light_aug
        )
    elif name == 'tinyimagenet':
        return get_tiny_imagenet_loaders(
            data_dir=args.data_dir,
            batch_size=args.batch_size,
            workers=args.workers,
            augment=not args.light_aug,
            size=args.tiny_size
        )
    else:
        raise ValueError(f'Unknown dataset: {args.dataset}')


def main():
    args = parse_args()

    # suppressor_topk 의도된 기본값 강제
    if args.method == 'suppressor_topk':
        args.gumbel_T = 1e-6
        args.mix_random = 0.0

    # 재현성 & 출력 폴더
    set_seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)

    # 디바이스
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda':
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    # 데이터
    loaders = route_loaders(args)
    _, _, _, num_classes = loaders

    # 모델
    model = build_model(args, num_classes).to(device)

    # 로그
    print(f"[CONFIG] dataset={args.dataset} | arch={args.arch} | method={args.method}")
    print(f"[CONFIG] epochs={args.epochs} | batch_size={args.batch_size} | lr={args.lr} | wd={args.wd}")
    print(f"[CONFIG] p_schedule='{args.p_schedule}' | layer_p_pow={args.layer_p_pow} | min_keep={args.min_keep}")
    if args.method.startswith('suppressor'):
        print(f"[CONFIG] suppressor: k0={args.k0}, alpha={args.alpha}, beta={args.beta}, "
              f"win={args.win}, ema_alpha={args.ema_alpha}, gumbel_T={args.gumbel_T}, "
              f"mix_random={args.mix_random}")
    if args.method == 'random' and args.force_fixed_random_p:
        print(f"[CONFIG] 🔒 random p fixed at {args.fixed_random_p}")
    if args.method == 'suppressor_topk' and args.force_fixed_topk_p:
        print(f"[CONFIG] 🔒 suppressor_topk p fixed at {args.fixed_topk_p}")

    # 학습
    train(model, loaders, args, device)


if __name__ == '__main__':
    main()
