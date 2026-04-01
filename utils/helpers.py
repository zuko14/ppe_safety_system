"""
utils/helpers.py
─────────────────────────────────────────────────────────────────────────────
Miscellaneous helper utilities.
"""

import os
import sys
import json
import random
import logging
from pathlib import Path
from collections import Counter

import numpy as np
import matplotlib
matplotlib.use("Agg")   # non-interactive backend for servers
import matplotlib.pyplot as plt
import matplotlib.patches as patches

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import CLASSES, PROCESSED_DIR


log = logging.getLogger(__name__)


# ─── Reproducibility ──────────────────────────────────────────────────────────

def set_seed(seed: int = 42):
    """Fix all random seeds for reproducibility."""
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    log.info(f"Random seed set to {seed}")


# ─── Dataset Statistics ───────────────────────────────────────────────────────

def dataset_stats(processed_dir: str = PROCESSED_DIR) -> dict:
    """
    Print and return statistics about the processed dataset:
      - total images per split
      - class distribution
      - average objects per image
    """
    stats = {}
    for split in ("train", "val", "test"):
        ann_path = Path(processed_dir) / split / "annotations.json"
        if not ann_path.exists():
            continue
        with open(ann_path) as f:
            coco = json.load(f)
        n_images = len(coco["images"])
        label_counts = Counter(a["category_id"] for a in coco["annotations"])
        stats[split] = {
            "images":       n_images,
            "annotations":  len(coco["annotations"]),
            "per_image":    len(coco["annotations"]) / max(n_images, 1),
            "class_counts": {
                CLASSES[cat_id]: count
                for cat_id, count in sorted(label_counts.items())
            },
        }
    print("\n📊  Dataset Statistics")
    print("─" * 55)
    for split, s in stats.items():
        print(f"\n  [{split}]  {s['images']} images  |  {s['annotations']} annotations  "
              f"|  {s['per_image']:.1f} obj/img")
        for cls_name, count in s["class_counts"].items():
            bar = "█" * (count // max(max(s["class_counts"].values()) // 20, 1))
            print(f"    {cls_name:<18} {count:>5}  {bar}")
    return stats


# ─── Augmentation Preview ─────────────────────────────────────────────────────

def preview_augmentation(processed_dir: str = PROCESSED_DIR,
                          n: int = 4,
                          save_path: str = "augmentation_preview.png"):
    """
    Display N training samples with their augmented versions side-by-side
    and save as a PNG.
    """
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from data.ppe_dataset import PPEDataset, get_train_transforms, get_val_transforms

    orig_ds = PPEDataset("train", processed_dir, transforms=get_val_transforms())
    aug_ds  = PPEDataset("train", processed_dir, transforms=get_train_transforms())

    fig, axes = plt.subplots(2, n, figsize=(n * 4, 8))
    for i in range(n):
        idx = random.randint(0, len(orig_ds) - 1)
        for row, ds, label in [(0, orig_ds, "Original"), (1, aug_ds, "Augmented")]:
            img_tensor, target = ds[idx]
            # Denormalise
            img = img_tensor.permute(1, 2, 0).numpy()
            mean = np.array([0.485, 0.456, 0.406])
            std  = np.array([0.229, 0.224, 0.225])
            img  = np.clip(img * std + mean, 0, 1)

            axes[row][i].imshow(img)
            axes[row][i].set_title(f"{label} #{idx}", fontsize=9)
            axes[row][i].axis("off")

            # Draw boxes
            for box, lbl in zip(target["boxes"].numpy(),
                                 target["labels"].numpy()):
                x1, y1, x2, y2 = box
                rect = patches.Rectangle(
                    (x1, y1), x2 - x1, y2 - y1,
                    linewidth=1.5, edgecolor="lime", facecolor="none"
                )
                axes[row][i].add_patch(rect)
                cls_name = CLASSES[lbl] if lbl < len(CLASSES) else "?"
                axes[row][i].text(x1, y1 - 2, cls_name,
                                  fontsize=7, color="lime")

    plt.suptitle("PPE Dataset — Augmentation Preview", fontsize=13)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    log.info(f"Augmentation preview saved → {save_path}")
    return save_path


# ─── Training Curve Plotter ───────────────────────────────────────────────────

def plot_training_curves(log_dir: str,
                          save_path: str = "training_curves.png"):
    """
    Parse TensorBoard event files and plot loss / mAP curves.
    Requires: pip install tensorboard
    """
    try:
        from tensorboard.backend.event_processing.event_accumulator import (
            EventAccumulator,
        )
    except ImportError:
        log.warning("tensorboard not installed. Skipping plot.")
        return

    ea = EventAccumulator(log_dir)
    ea.Reload()

    tags = ea.Tags().get("scalars", [])
    if not tags:
        log.warning(f"No scalar tags found in {log_dir}")
        return

    fig, axes = plt.subplots(1, len(tags), figsize=(6 * len(tags), 4))
    if len(tags) == 1:
        axes = [axes]

    for ax, tag in zip(axes, tags):
        events = ea.Scalars(tag)
        steps  = [e.step  for e in events]
        values = [e.value for e in events]
        ax.plot(steps, values, linewidth=2)
        ax.set_title(tag, fontsize=11)
        ax.set_xlabel("Epoch")
        ax.grid(True, alpha=0.3)

    plt.suptitle("Training Curves", fontsize=13)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    log.info(f"Training curves saved → {save_path}")
    return save_path


# ─── CLI ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("Running dataset statistics …")
    dataset_stats()
