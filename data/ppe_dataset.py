"""
data/ppe_dataset.py
─────────────────────────────────────────────────────────────────────────────
PyTorch Dataset for PPE detection.

Reads the COCO-JSON files produced by prepare_dataset.py and returns
(image_tensor, target_dict) pairs compatible with torchvision detection models.

Each target_dict contains:
    boxes   — FloatTensor[N, 4]  in [x1,y1,x2,y2] format
    labels  — Int64Tensor[N]
    image_id— Int64Tensor[1]
    area    — FloatTensor[N]
    iscrowd — Uint8Tensor[N]
"""

import os
import json
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as TF
from PIL import Image
import numpy as np

import albumentations as A
from albumentations.pytorch import ToTensorV2

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import (
    PROCESSED_DIR, CLASSES, NUM_CLASSES,
    IMG_MIN_SIZE, IMG_MAX_SIZE,
    AUG_HORIZONTAL_FLIP, AUG_BRIGHTNESS, AUG_CONTRAST, AUG_SATURATION,
)


# ─── Albumentations Transform Pipelines ──────────────────────────────────────

def get_train_transforms():
    return A.Compose([
        A.HorizontalFlip(p=AUG_HORIZONTAL_FLIP),
        A.ColorJitter(
            brightness=AUG_BRIGHTNESS,
            contrast=AUG_CONTRAST,
            saturation=AUG_SATURATION,
            p=0.5,
        ),
        A.GaussNoise(p=0.2),
        A.MotionBlur(blur_limit=3, p=0.1),
        A.RandomBrightnessContrast(p=0.3),
        # Normalize to ImageNet mean/std  (torchvision models expect this)
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ], bbox_params=A.BboxParams(
        format="pascal_voc",   # [x1,y1,x2,y2]
        label_fields=["class_labels"],
        min_visibility=0.3,
    ))


def get_val_transforms():
    return A.Compose([
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ], bbox_params=A.BboxParams(
        format="pascal_voc",
        label_fields=["class_labels"],
    ))


# ─── Dataset Class ────────────────────────────────────────────────────────────

class PPEDataset(Dataset):
    """
    Loads images and bounding-box annotations from a COCO-JSON file.

    Args:
        split      : "train" | "val" | "test"
        root_dir   : base directory containing {split}/images/ and
                     {split}/annotations.json
        transforms : albumentations Compose pipeline (None = no augmentation)
    """

    def __init__(self, split: str = "train",
                 root_dir: str = PROCESSED_DIR,
                 transforms=None):
        self.split      = split
        self.root_dir   = Path(root_dir)
        self.img_dir    = self.root_dir / split / "images"
        self.transforms = transforms

        ann_path = self.root_dir / split / "annotations.json"
        if not ann_path.exists():
            raise FileNotFoundError(
                f"Annotation file not found: {ann_path}\n"
                f"Run: python data/prepare_dataset.py first."
            )

        with open(ann_path) as f:
            coco = json.load(f)

        # Build lookup: image_id → image info
        self.images = {img["id"]: img for img in coco["images"]}

        # Build lookup: image_id → list of annotations
        self.ann_map: dict[int, list] = {img_id: [] for img_id in self.images}
        for ann in coco["annotations"]:
            self.ann_map[ann["image_id"]].append(ann)

        self.image_ids = sorted(self.images.keys())
        print(f"  PPEDataset [{split}]: {len(self.image_ids)} images loaded.")

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        img_id   = self.image_ids[idx]
        img_info = self.images[img_id]
        anns     = self.ann_map[img_id]

        # ── Load image ──────────────────────────────────────────────────────
        img_path = self.img_dir / img_info["file_name"]
        image    = np.array(Image.open(img_path).convert("RGB"))

        # ── Extract boxes & labels ──────────────────────────────────────────
        boxes, labels = [], []
        for ann in anns:
            x, y, w, h = ann["bbox"]          # COCO: x,y,w,h
            x2, y2 = x + w, y + h
            # Clamp to image boundaries
            x  = max(0.0, float(x))
            y  = max(0.0, float(y))
            x2 = min(float(img_info["width"]),  float(x2))
            y2 = min(float(img_info["height"]), float(y2))
            if x2 <= x or y2 <= y:
                continue
            boxes.append([x, y, x2, y2])
            labels.append(ann["category_id"])

        # ── Augmentation / Transforms ───────────────────────────────────────
        if self.transforms and boxes:
            transformed = self.transforms(
                image=image,
                bboxes=boxes,
                class_labels=labels,
            )
            image  = transformed["image"]          # Tensor[3,H,W]
            boxes  = list(transformed["bboxes"])
            labels = list(transformed["class_labels"])
        else:
            # Minimal: just convert to tensor + normalize
            image = TF.to_tensor(Image.fromarray(image))

        # ── Build target dict ───────────────────────────────────────────────
        if boxes:
            boxes_t  = torch.as_tensor(boxes,  dtype=torch.float32)
            labels_t = torch.as_tensor(labels, dtype=torch.int64)
        else:
            boxes_t  = torch.zeros((0, 4), dtype=torch.float32)
            labels_t = torch.zeros(0,       dtype=torch.int64)

        area   = (boxes_t[:, 3] - boxes_t[:, 1]) * (boxes_t[:, 2] - boxes_t[:, 0])
        target = {
            "boxes":    boxes_t,
            "labels":   labels_t,
            "image_id": torch.tensor([img_id], dtype=torch.int64),
            "area":     area,
            "iscrowd":  torch.zeros(len(labels_t), dtype=torch.uint8),
        }
        return image, target


# ─── Collate Function ─────────────────────────────────────────────────────────
# torchvision detection models expect a list of (image, target) pairs — not a
# stacked batch tensor — because images may have different spatial sizes.

def collate_fn(batch):
    return tuple(zip(*batch))


# ─── DataLoader Factory ───────────────────────────────────────────────────────

def build_dataloaders(root_dir: str = PROCESSED_DIR,
                      batch_size: int = 4,
                      num_workers: int = 2):
    """Return (train_loader, val_loader, test_loader)."""
    train_ds = PPEDataset("train", root_dir, transforms=get_train_transforms())
    val_ds   = PPEDataset("val",   root_dir, transforms=get_val_transforms())
    test_ds  = PPEDataset("test",  root_dir, transforms=get_val_transforms())

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, collate_fn=collate_fn,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=1, shuffle=False,
        num_workers=num_workers, collate_fn=collate_fn,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds, batch_size=1, shuffle=False,
        num_workers=num_workers, collate_fn=collate_fn,
        pin_memory=True,
    )
    return train_loader, val_loader, test_loader


# ─── Quick sanity-check ───────────────────────────────────────────────────────
if __name__ == "__main__":
    ds = PPEDataset("train", transforms=get_train_transforms())
    img, tgt = ds[0]
    print("Image shape :", img.shape)
    print("Boxes       :", tgt["boxes"])
    print("Labels      :", tgt["labels"])
