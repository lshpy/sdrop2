# train.py
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import GradScaler, autocast  # PyTorch 2.x
from utils.logger import CSVLogger
from modules.schedule import (
    parse_p_schedule,
    p_at_epoch,
    seg_id_at_epoch,
)
from modules.guards import Guards


def _inject_dropout_p(model, p_global: float, depth_weight_pow: float):
    """
    모델 전역으로 드롭아웃 p 주입.
    - 모델이 set_p를 제공하면 (권장) 그 경로 사용
    - 없으면 모듈 순회하며 set_p / p 속성으로 주입
    """
    if hasattr(model, "set_p"):
        model.set_p(p_global, depth_weight_pow=depth_weight_pow)
        return

    for m in model.modules():
        if hasattr(m, "set_p") and callable(getattr(m, "set_p")):
            try:
                m.set_p(p_global)
            except Exception:
                pass
        elif hasattr(m, "p"):
            try:
                m.p = float(p_global)
            except Exception:
                pass


def train(model, loaders, args, device):
    train_loader, val_loader, test_loader, num_classes = loaders

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(
        model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.wd
    )
    scheduler = (
        optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
        if args.lr_sched == "cosine"
        else None
    )
    scaler = GradScaler("cuda", enabled=args.amp)

    # ---- p 스케줄/가드 초기화 ----
    spans = parse_p_schedule(args.p_schedule)  # [(start,end,p)] 1-based inclusive

    # ✅ 옵션 A: Guards 트리거 완전 무력화 (p 스케일링/개입 없음)
    guards = Guards(
        valloss_window=0,     # 창 길이 0 → val 기반 트리거 없음
        valloss_drop=1e9,     # 비현실적으로 크게 → 트리거 불가
        grad_threshold=1e9,   # 비현실적으로 크게 → 트리거 불가
        grad_scale=1.0,       # 혹시 몰라서 스케일 자체도 1.0
    )

    os.makedirs(args.save_dir, exist_ok=True)
    logger = CSVLogger(
        args.save_dir,
        filename="train_log.csv",
        header=["epoch", "lr", "p", "train_loss", "train_acc", "val_loss", "val_acc"],
    )

    best = 0.0
    p_override = None  # guards가 제안한 p (같은 구간 내에서만 유효)
    prev_seg_id = None

    # =====================
    #        TRAIN
    # =====================
    for epoch in range(1, args.epochs + 1):  # ✅ 1-based 루프
        # --- 현재 구간 식별 및 경계 전환 처리 ---
        cur_seg_id = seg_id_at_epoch(spans, epoch)
        if prev_seg_id is None or cur_seg_id != prev_seg_id:
            # 구간이 바뀌면 override 초기화 → 스케줄 p가 우선 적용되게 함
            p_override = None
        prev_seg_id = cur_seg_id

        # --- 스케줄 p 계산 ---
        p_sched = p_at_epoch(spans, epoch)

        # --- p 결정 (옵션 A: guard가 비활성이라 override가 있어도 값은 동일) ---
        p = p_sched if p_override is None else p_override

        # 모델에 p 주입 (에폭 시작 시점)
        _inject_dropout_p(model, p, depth_weight_pow=args.layer_p_pow)

        # 전환 경계에서 디버그 출력(필요시 증감)
        if epoch in (30, 31, 80, 81, 160, 161):
            print(
                f"[DEBUG] epoch={epoch} seg={cur_seg_id} "
                f"p_sched={p_sched:.3f} "
                f"p_override={'None' if p_override is None else f'{p_override:.3f}'} "
                f"-> p={p:.3f}"
            )

        # ===== 실제 학습 =====
        model.train()
        tot, correct = 0, 0
        loss_sum = 0.0
        grad_norm_sum = 0.0
        num_steps = 0

        for imgs, labels in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with autocast("cuda", enabled=args.amp):
                logits = model(imgs)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()

            # suppressor 계열: backward 훅 이후 점수/EMA 업데이트
            if hasattr(model, "post_backward"):
                model.post_backward()

            # grad norm (옵션)
            # 안전 계산: grad가 None인 파라미터 제외
            total_norm_terms = []
            for p_ in model.parameters():
                if p_.grad is not None:
                    total_norm_terms.append(p_.grad.detach().data.norm(2))
            if total_norm_terms:
                total_norm = torch.norm(torch.stack(total_norm_terms), 2).item()
                grad_norm_sum += total_norm
                num_steps += 1

            scaler.step(optimizer)
            scaler.update()

            bs = labels.size(0)
            loss_sum += loss.item() * bs
            pred = logits.argmax(1)
            correct += (pred == labels).sum().item()
            tot += bs

        train_loss = loss_sum / tot
        train_acc = correct / tot
        avg_grad_norm = grad_norm_sum / max(num_steps, 1)

        # =====================
        #        VALID
        # =====================
        val_loss, val_acc = 0.0, 0.0
        if val_loader is not None:
            model.eval()
            v_tot, v_correct, v_loss_sum = 0, 0, 0.0
            with torch.no_grad(), autocast("cuda", enabled=args.amp):
                for imgs, labels in val_loader:
                    imgs = imgs.to(device, non_blocking=True)
                    labels = labels.to(device, non_blocking=True)
                    logits = model(imgs)
                    loss = criterion(logits, labels)
                    v_loss_sum += loss.item() * labels.size(0)
                    v_correct += (logits.argmax(1) == labels).sum().item()
                    v_tot += labels.size(0)
            val_loss = v_loss_sum / v_tot
            val_acc = v_correct / v_tot

        # ===== Guards (옵션 A: 트리거 비활성 → p 변화 없음) =====
        # 구조상 호출은 유지하되, 설정상 아무 변화가 없으므로 p_override==p 유지
        if val_loader is not None:
            p_next = guards.on_val(val_loss, p)
        else:
            p_next = p
        p_next = guards.on_grad(avg_grad_norm, p_next)

        # 다음 epoch에 적용 (같은 구간이면 유지, 새 구간이면 루프 시작에서 리셋됨)
        p_override = p_next

        # 스케줄러 step (epoch 단위)
        if scheduler is not None:
            scheduler.step()

        # 로깅/체크포인트
        logger.writerow(
            epoch=epoch,
            lr=optimizer.param_groups[0]["lr"],
            p=p,
            train_loss=train_loss,
            train_acc=train_acc,
            val_loss=val_loss,
            val_acc=val_acc,
        )

        if val_loader is not None and val_acc > best:
            best = val_acc
            torch.save({"model": model.state_dict()}, f"{args.save_dir}/best.pth")

        print(
            f"[{epoch}/{args.epochs}] p={p:.3f} | "
            f"train {train_loss:.3f}/{train_acc*100:.2f} | "
            f"val {val_loss:.3f}/{val_acc*100:.2f}"
        )

    # =====================
    #         TEST
    # =====================
    best_path = f"{args.save_dir}/best.pth"
    if not os.path.isfile(best_path):
        torch.save({"model": model.state_dict()}, best_path)

    ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    tot, correct, loss_sum = 0, 0, 0.0
    with torch.no_grad(), autocast("cuda", enabled=args.amp):
        for imgs, labels in test_loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(imgs)
            loss = criterion(logits, labels)
            loss_sum += loss.item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            tot += labels.size(0)

    test_loss = loss_sum / tot
    test_acc = correct / tot
    print(f"[TEST] {test_loss:.3f}/{test_acc*100:.2f}")
    return best, test_acc
