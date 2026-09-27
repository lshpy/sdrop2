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
    Inject dropout p globally into the model.
    - If the model provides set_p (recommended), use that
    - Otherwise walk the modules and inject via set_p / the p attribute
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

    # ---- Initialise p schedule / guards ----
    spans = parse_p_schedule(args.p_schedule)  # [(start,end,p)] 1-based inclusive

    # ✅ Option A: fully disable Guards triggers (no p scaling / intervention)
    guards = Guards(
        valloss_window=0,     # window 0 → no val-based trigger
        valloss_drop=1e9,     # unrealistically large → never triggers
        grad_threshold=1e9,   # unrealistically large → never triggers
        grad_scale=1.0,       # scale itself also 1.0, just in case
    )

    os.makedirs(args.save_dir, exist_ok=True)
    logger = CSVLogger(
        args.save_dir,
        filename="train_log.csv",
        header=["epoch", "lr", "p", "train_loss", "train_acc", "val_loss", "val_acc"],
    )

    best = 0.0
    p_override = None  # p proposed by guards (valid only within the same segment)
    prev_seg_id = None

    # =====================
    #        TRAIN
    # =====================
    for epoch in range(1, args.epochs + 1):  # ✅ 1-based loop
        # --- Identify current segment and handle boundary transitions ---
        cur_seg_id = seg_id_at_epoch(spans, epoch)
        if prev_seg_id is None or cur_seg_id != prev_seg_id:
            # Reset override when the segment changes so the scheduled p takes priority
            p_override = None
        prev_seg_id = cur_seg_id

        # --- Compute scheduled p ---
        p_sched = p_at_epoch(spans, epoch)

        # --- Decide p (option A: guards inactive, so override yields the same value) ---
        p = p_sched if p_override is None else p_override

        # Inject p into the model (at epoch start)
        _inject_dropout_p(model, p, depth_weight_pow=args.layer_p_pow)

        # Debug output at transition boundaries (adjust as needed)
        if epoch in (30, 31, 80, 81, 160, 161):
            print(
                f"[DEBUG] epoch={epoch} seg={cur_seg_id} "
                f"p_sched={p_sched:.3f} "
                f"p_override={'None' if p_override is None else f'{p_override:.3f}'} "
                f"-> p={p:.3f}"
            )

        # ===== Actual training =====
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

            # Suppressor family: update scores/EMA after the backward hook
            if hasattr(model, "post_backward"):
                model.post_backward()

            # grad norm (optional)
            # Safe computation: skip parameters whose grad is None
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

        # ===== Guards (option A: triggers disabled → p unchanged) =====
        # The call is kept structurally, but with these settings nothing changes, so p_override==p
        if val_loader is not None:
            p_next = guards.on_val(val_loss, p)
        else:
            p_next = p
        p_next = guards.on_grad(avg_grad_norm, p_next)

        # Applied next epoch (kept within the same segment, reset at loop start for a new segment)
        p_override = p_next

        # Scheduler step (per epoch)
        if scheduler is not None:
            scheduler.step()

        # Logging / checkpoints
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
