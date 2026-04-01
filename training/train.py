"""
training/train.py
─────────────────────────────────────────────────────────────────────────────
Full training loop for the PPE detector.

Features:
  • Transfer learning with differential LRs (backbone vs head)
  • Warmup + StepLR scheduler
  • Per-epoch validation mAP (COCO metric)
  • TensorBoard logging
  • Best-model checkpointing
  • Mixed-precision training (torch.cuda.amp) when GPU is available

Run:
    python training/train.py
    python training/train.py --epochs 30 --batch_size 2 --backbone resnet50
"""

import sys
import os
import time
import math
import argparse
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.cuda.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter

from config import (
    WEIGHTS_DIR, PROCESSED_DIR,
    NUM_EPOCHS, BATCH_SIZE, LR, MOMENTUM, WEIGHT_DECAY,
    LR_STEP_SIZE, LR_GAMMA, NUM_WORKERS, BACKBONE, DETECTOR,
    CHECKPOINT,
)
from data.ppe_dataset   import build_dataloaders
from models.ppe_model   import build_model, get_param_groups, save_checkpoint, load_checkpoint
from training.evaluate  import evaluate

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ─── Warmup Scheduler ─────────────────────────────────────────────────────────

def warmup_lr_scheduler(optimizer, warmup_iters: int, warmup_factor: float = 1.0 / 1000):
    """Linear warmup: LR ramps from warmup_factor*base_lr to base_lr."""
    def f(x):
        if x >= warmup_iters:
            return 1.0
        alpha = float(x) / warmup_iters
        return warmup_factor * (1 - alpha) + alpha
    return torch.optim.lr_scheduler.LambdaLR(optimizer, f)


# ─── Single Training Epoch ────────────────────────────────────────────────────

def train_one_epoch(model, optimizer, data_loader, device,
                    epoch: int, scaler, warmup_scheduler=None,
                    writer: SummaryWriter = None):
    model.train()
    metric_logger = MetricLogger()
    header = f"Epoch [{epoch:02d}]"

    total_loss = 0.0
    for step, (images, targets) in enumerate(data_loader):
        images  = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        with autocast(enabled=(device.type == "cuda")):
            loss_dict = model(images, targets)
            losses    = sum(loss for loss in loss_dict.values())

        # Check for NaN/Inf
        loss_value = losses.item()
        if not math.isfinite(loss_value):
            log.warning(f"  Loss is {loss_value} at step {step}. Skipping.")
            continue

        optimizer.zero_grad()
        scaler.scale(losses).backward()
        # Gradient clipping prevents exploding gradients
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        scaler.step(optimizer)
        scaler.update()

        if warmup_scheduler is not None:
            warmup_scheduler.step()

        total_loss += loss_value
        metric_logger.update(loss=loss_value, **{k: v.item() for k, v in loss_dict.items()})

        if step % 20 == 0:
            lr_now = optimizer.param_groups[-1]["lr"]
            log.info(f"  {header}  step {step:4d}/{len(data_loader)}  "
                     f"loss={loss_value:.4f}  lr={lr_now:.6f}")

    avg_loss = total_loss / max(len(data_loader), 1)
    if writer:
        writer.add_scalar("Loss/train", avg_loss, epoch)
        for loss_name, loss_meter in metric_logger.meters.items():
            writer.add_scalar(f"Loss/{loss_name}", loss_meter.avg, epoch)

    log.info(f"  {header}  ✔  avg_loss={avg_loss:.4f}")
    return avg_loss


# ─── Main Training Function ───────────────────────────────────────────────────

def train(args):
    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Device: {device}")

    # -- Data ----------------------------------------------------------------
    log.info("Loading datasets ...")
    train_loader, val_loader, _ = build_dataloaders(
        root_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    # -- Model ---------------------------------------------------------------
    log.info(f"Building model: {args.detector} + {args.backbone} ...")
    model = build_model(backbone=args.backbone, detector=args.detector)
    model.to(device)

    # ── Optimizer (differential LRs) ────────────────────────────────────────
    param_groups = get_param_groups(model, backbone_lr=args.lr * 0.1, head_lr=args.lr)
    optimizer    = torch.optim.SGD(
        param_groups,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )

    # ── Schedulers ──────────────────────────────────────────────────────────
    lr_scheduler  = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=args.lr_step, gamma=args.lr_gamma
    )
    warmup_iters  = min(1000, len(train_loader) - 1)
    warmup_sched  = warmup_lr_scheduler(optimizer, warmup_iters)

    # ── Resume from checkpoint ───────────────────────────────────────────────
    start_epoch = 0
    best_map    = 0.0
    if args.checkpoint:
        start_epoch, best_map = load_checkpoint(
            model, args.checkpoint, optimizer, device
        )

    # ── Mixed precision scaler ───────────────────────────────────────────────
    scaler = GradScaler(enabled=(device.type == "cuda"))

    # ── TensorBoard ─────────────────────────────────────────────────────────
    writer = SummaryWriter(log_dir=os.path.join(WEIGHTS_DIR, "tb_logs"))

    # -- Training Loop --------------------------------------------------------
    log.info(f"Starting training for {args.epochs} epochs ...\n")
    for epoch in range(start_epoch + 1, args.epochs + 1):
        t0 = time.time()

        # Train
        ws = warmup_sched if epoch == 1 else None
        train_loss = train_one_epoch(
            model, optimizer, train_loader, device,
            epoch, scaler, warmup_scheduler=ws, writer=writer,
        )

        lr_scheduler.step()

        # Validate every N epochs
        if epoch % args.eval_freq == 0 or epoch == args.epochs:
            log.info("  Running validation ...")
            val_map = evaluate(model, val_loader, device)
            log.info(f"  Epoch [{epoch:02d}]  val_mAP={val_map:.4f}")
            if writer:
                writer.add_scalar("mAP/val", val_map, epoch)

            # Save best
            if val_map > best_map:
                best_map = val_map
                save_checkpoint(
                    model, optimizer, epoch, best_map,
                    os.path.join(WEIGHTS_DIR, "best.pth"),
                )

        # Save periodic checkpoint
        save_checkpoint(
            model, optimizer, epoch, best_map,
            os.path.join(WEIGHTS_DIR, "last.pth"),
        )

        elapsed = time.time() - t0
        log.info(f"  Epoch [{epoch:02d}] done in {elapsed:.1f}s\n")

    writer.close()
    log.info(f"\n[DONE]  Training complete. Best mAP: {best_map:.4f}")
    log.info(f"   Best weights -> {WEIGHTS_DIR}/best.pth")


# ─── Metric Logger Utility ────────────────────────────────────────────────────

class SmoothedValue:
    def __init__(self, window=20):
        from collections import deque
        self.deque = deque(maxlen=window)
        self.total = 0.0
        self.count = 0

    def update(self, val):
        self.deque.append(val)
        self.total += val
        self.count += 1

    @property
    def avg(self):
        return sum(self.deque) / max(len(self.deque), 1)


class MetricLogger:
    def __init__(self):
        self.meters = {}

    def update(self, **kwargs):
        for k, v in kwargs.items():
            if k not in self.meters:
                self.meters[k] = SmoothedValue()
            self.meters[k].update(v)


# ─── CLI ──────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="Train PPE detector")
    parser.add_argument("--epochs",      type=int,   default=NUM_EPOCHS)
    parser.add_argument("--batch_size",  type=int,   default=BATCH_SIZE)
    parser.add_argument("--lr",          type=float, default=LR)
    parser.add_argument("--momentum",    type=float, default=MOMENTUM)
    parser.add_argument("--weight_decay",type=float, default=WEIGHT_DECAY)
    parser.add_argument("--lr_step",     type=int,   default=LR_STEP_SIZE)
    parser.add_argument("--lr_gamma",    type=float, default=LR_GAMMA)
    parser.add_argument("--backbone",    type=str,   default=BACKBONE,
                        choices=["resnet50", "mobilenet_v3_large"])
    parser.add_argument("--detector",    type=str,   default=DETECTOR,
                        choices=["faster_rcnn", "retinanet"])
    parser.add_argument("--num_workers", type=int,   default=NUM_WORKERS)
    parser.add_argument("--data_dir",    type=str,   default=PROCESSED_DIR)
    parser.add_argument("--checkpoint",  type=str,   default=CHECKPOINT)
    parser.add_argument("--eval_freq",   type=int,   default=2,
                        help="Run validation every N epochs")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
