"""Train 3D Brain Tumor Segmentation models on CUDA with FP16 AMP, Gradient Accumulation,
Cosine Annealing LR with Warmup, and per-epoch Validation tracking.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config
from dataset import BrainTumor3DDataset
from losses_metrics import RegionDiceFocalLoss, compute_batch_region_dice
from models import build_model, count_parameters


def set_seed(seed: int = config.SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_lr(epoch: int, total_epochs: int, base_lr: float, min_lr: float, warmup_epochs: int) -> float:
    """Linear warmup followed by cosine annealing decay."""
    if epoch < warmup_epochs:
        return base_lr * float(epoch + 1) / float(max(1, warmup_epochs))
    progress = float(epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def run_validation(
    model: torch.nn.Module,
    val_loader: DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    val_losses: List[float] = []
    region_dices: List[np.ndarray] = []

    with torch.no_grad():
        for batch in val_loader:
            x = batch["image"].to(device, non_blocking=True)
            y = batch["target"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(x)
                loss = criterion(logits, y)
            val_losses.append(float(loss.item()))
            region_dices.append(compute_batch_region_dice(logits, y, thresh=0.5))

    mean_regs = np.mean(np.stack(region_dices, axis=0), axis=0)
    return {
        "val_loss": float(np.mean(val_losses)),
        "val_wt_dice": float(mean_regs[0]),
        "val_tc_dice": float(mean_regs[1]),
        "val_et_dice": float(mean_regs[2]),
        "val_mean_dice": float(np.mean(mean_regs)),
    }


def seed_worker(worker_id: int) -> None:
    """Ensure each Windows DataLoader worker gets an independent NumPy RNG seed."""
    worker_info = torch.utils.data.get_worker_info()
    if worker_info is not None and hasattr(worker_info.dataset, "rng"):
        worker_info.dataset.rng = np.random.default_rng(torch.initial_seed() % (2**32))


def train_model(args: argparse.Namespace) -> None:
    set_seed(config.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config.CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)

    train_ds = BrainTumor3DDataset("train", augment=True, seed=config.SEED)
    val_ds = BrainTumor3DDataset("val", augment=False, seed=config.SEED)

    nw = args.num_workers
    g = torch.Generator()
    g.manual_seed(config.SEED)
    train_loader = DataLoader(
        train_ds,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=nw,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(nw > 0),
        worker_init_fn=seed_worker if nw > 0 else None,
        generator=g,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=nw,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(nw > 0),
    )

    model = build_model(args.model).to(device)
    n_params = count_parameters(model)
    criterion = RegionDiceFocalLoss(gamma=2.0, smooth=1.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=config.WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_path = config.CHECKPOINTS_DIR / f"{args.model}_best.pt"
    last_path = config.CHECKPOINTS_DIR / f"{args.model}_last.pt"
    hist_path = config.METRICS_DIR / f"{args.model}_history.csv"
    summary_path = config.METRICS_DIR / f"{args.model}_train_summary.json"

    start_epoch = 0
    best_val_dice = -1.0
    best_epoch = -1
    no_improve = 0
    history: List[Dict] = []

    if args.resume and last_path.exists():
        ckpt = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_dice = float(ckpt.get("best_val_dice", -1.0))
        best_epoch = int(ckpt.get("best_epoch", -1))
        if hist_path.exists():
            history = pd.read_csv(hist_path).to_dict(orient="records")
        print(f"Resumed {args.model} from epoch {start_epoch}, best_val_dice={best_val_dice:.4f}")

    print(
        f"=== Training {args.model} | Device={device} | Params={n_params:,} | "
        f"Epochs={args.epochs} | Train={len(train_ds)} Val={len(val_ds)} ==="
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    t_start = time.time()
    for epoch in range(start_epoch, args.epochs):
        ep_t0 = time.time()
        lr_now = get_lr(epoch, args.epochs, args.lr, config.MIN_LR, config.WARMUP_EPOCHS)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        model.train()
        optimizer.zero_grad(set_to_none=True)
        train_losses: List[float] = []
        n_steps = len(train_loader)

        for step_idx, batch in enumerate(train_loader):
            x = batch["image"].to(device, non_blocking=True)
            y = batch["target"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(x)
                raw_loss = criterion(logits, y)
                scaled_loss = raw_loss / float(args.grad_accum)

            if not torch.isfinite(raw_loss):
                optimizer.zero_grad(set_to_none=True)
                continue

            scaler.scale(scaled_loss).backward()
            train_losses.append(float(raw_loss.item()))

            if ((step_idx + 1) % args.grad_accum == 0) or (step_idx + 1 == n_steps):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.MAX_GRAD_NORM)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

        val_metrics = run_validation(model, val_loader, criterion, device)
        ep_sec = time.time() - ep_t0
        tr_loss = float(np.mean(train_losses))

        row = {
            "epoch": epoch + 1,
            "lr": lr_now,
            "train_loss": round(tr_loss, 5),
            "val_loss": round(val_metrics["val_loss"], 5),
            "val_wt_dice": round(val_metrics["val_wt_dice"], 5),
            "val_tc_dice": round(val_metrics["val_tc_dice"], 5),
            "val_et_dice": round(val_metrics["val_et_dice"], 5),
            "val_mean_dice": round(val_metrics["val_mean_dice"], 5),
            "epoch_sec": round(ep_sec, 2),
        }
        history.append(row)
        pd.DataFrame(history).to_csv(hist_path, index=False)

        improved = val_metrics["val_mean_dice"] > best_val_dice
        if improved:
            best_val_dice = val_metrics["val_mean_dice"]
            best_epoch = epoch + 1
            no_improve = 0
            torch.save(
                {
                    "model_name": args.model,
                    "epoch": epoch + 1,
                    "best_val_dice": best_val_dice,
                    "val_metrics": val_metrics,
                    "target_shape": list(config.TARGET_SHAPE),
                    "model_state_dict": model.state_dict(),
                },
                best_path,
            )
        else:
            no_improve += 1

        torch.save(
            {
                "model_name": args.model,
                "epoch": epoch,
                "best_val_dice": best_val_dice,
                "best_epoch": best_epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
            },
            last_path,
        )

        marker = " *BEST*" if improved else ""
        print(
            f"Ep {epoch + 1:02d}/{args.epochs} | lr={lr_now:.2e} | "
            f"tr_loss={tr_loss:.4f} | val_loss={val_metrics['val_loss']:.4f} | "
            f"WT={val_metrics['val_wt_dice']:.4f} TC={val_metrics['val_tc_dice']:.4f} "
            f"ET={val_metrics['val_et_dice']:.4f} Mean={val_metrics['val_mean_dice']:.4f} | "
            f"{ep_sec:.1f}s{marker}"
        )

        if (epoch + 1) >= args.min_epochs and no_improve >= args.patience:
            print(f"Early stopping at epoch {epoch + 1} (no improvement for {args.patience} epochs).")
            break

    total_sec = sum(float(r["epoch_sec"]) for r in history) if history else (time.time() - t_start)
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024**2), 2) if device.type == "cuda" else 0.0
    )
    summary = {
        "model_name": args.model,
        "display_name": config.MODEL_DISPLAY_NAMES.get(args.model, args.model),
        "params": int(n_params),
        "epochs_completed": len(history),
        "best_epoch": int(best_epoch),
        "best_val_mean_dice": round(float(best_val_dice), 5),
        "train_time_sec": round(total_sec, 2),
        "peak_vram_mb": peak_vram_mb,
        "target_shape": list(config.TARGET_SHAPE),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Finished {args.model} in {total_sec / 60:.2f} min | Best Val Dice={best_val_dice:.4f} @ Ep {best_epoch}")

    del model, optimizer, scaler, train_loader, val_loader
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, choices=config.MODEL_NAMES)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=config.BASE_LR)
    parser.add_argument("--grad-accum", type=int, default=config.GRAD_ACCUM_STEPS)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--min-epochs", type=int, default=30)
    parser.add_argument("--num-workers", type=int, default=config.NUM_WORKERS)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    train_model(args)


if __name__ == "__main__":
    main()
