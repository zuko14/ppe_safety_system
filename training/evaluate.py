"""
training/evaluate.py
─────────────────────────────────────────────────────────────────────────────
COCO-style mAP evaluation using torchvision's built-in metric tools.

  evaluate(model, data_loader, device)  →  float  (mAP @ IoU 0.50:0.95)

Also usable standalone:
    python training/evaluate.py --weights weights/best.pth --split val
"""

import sys
import json
import tempfile
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from tqdm import tqdm

from config import WEIGHTS_DIR, PROCESSED_DIR, CONFIDENCE_THRESHOLD, CLASSES
from models.ppe_model  import build_model, load_checkpoint
from data.ppe_dataset  import build_dataloaders


# ─── Core Evaluation Function ─────────────────────────────────────────────────

@torch.no_grad()
def evaluate(model: torch.nn.Module,
             data_loader,
             device: torch.device,
             conf_thresh: float = CONFIDENCE_THRESHOLD) -> float:
    """
    Run model on data_loader and compute COCO mAP.

    Returns:
        mAP @ IoU 0.50:0.95  (float)
    """
    try:
        from pycocotools.coco     import COCO
        from pycocotools.cocoeval import COCOeval
    except ImportError:
        print("  [WARN]  pycocotools not installed. mAP evaluation skipped.")
        print("          Run: pip install pycocotools")
        return 0.0

    model.eval()
    model.to(device)

    coco_gt_dict  = {"images": [], "annotations": [], "categories": []}
    coco_dt_list  = []

    # Categories (skip __background__)
    for idx, name in enumerate(CLASSES):
        if name == "__background__":
            continue
        coco_gt_dict["categories"].append({"id": idx, "name": name})

    ann_id = 1
    for images, targets in tqdm(data_loader, desc="  Evaluating", leave=False):
        images  = [img.to(device) for img in images]
        outputs = model(images)

        for target, output in zip(targets, outputs):
            img_id = int(target["image_id"].item())

            # ── Ground truth ────────────────────────────────────────────────
            coco_gt_dict["images"].append({"id": img_id})
            for box, label, area, crowd in zip(
                target["boxes"], target["labels"],
                target["area"],  target["iscrowd"]
            ):
                x1, y1, x2, y2 = box.tolist()
                coco_gt_dict["annotations"].append({
                    "id":           ann_id,
                    "image_id":     img_id,
                    "category_id":  int(label),
                    "bbox":         [x1, y1, x2 - x1, y2 - y1],
                    "area":         float(area),
                    "iscrowd":      int(crowd),
                })
                ann_id += 1

            # ── Predictions ─────────────────────────────────────────────────
            boxes   = output["boxes"].cpu()
            scores  = output["scores"].cpu()
            labels  = output["labels"].cpu()
            keep    = scores >= conf_thresh
            for box, score, label in zip(boxes[keep], scores[keep], labels[keep]):
                x1, y1, x2, y2 = box.tolist()
                coco_dt_list.append({
                    "image_id":    img_id,
                    "category_id": int(label),
                    "bbox":        [x1, y1, x2 - x1, y2 - y1],
                    "score":       float(score),
                })

    if not coco_dt_list:
        print("  [WARN]  No detections above threshold. mAP = 0.0")
        return 0.0

    # ── Write temp JSON files and run COCOeval ───────────────────────────────
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(coco_gt_dict, f)
        gt_path = f.name
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(coco_dt_list, f)
        dt_path = f.name

    import os
    coco_gt = COCO(gt_path)
    coco_dt = coco_gt.loadRes(dt_path)
    coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    os.unlink(gt_path)
    os.unlink(dt_path)

    # stats[0] = mAP @ 0.50:0.95 (primary COCO metric)
    # stats[1] = mAP @ 0.50      (VOC-style)
    map_score = float(coco_eval.stats[0])
    return map_score


# ─── Per-Class Precision/Recall Report ────────────────────────────────────────

@torch.no_grad()
def per_class_report(model: torch.nn.Module,
                     data_loader,
                     device: torch.device,
                     conf_thresh: float = CONFIDENCE_THRESHOLD,
                     iou_thresh:  float = 0.50) -> dict:
    """
    Compute per-class TP / FP / FN and print a summary table.
    Simple IoU-based matching (not COCO-style AP).
    """
    from collections import defaultdict

    model.eval()
    model.to(device)

    stats = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})

    for images, targets in tqdm(data_loader, desc="  Per-class eval", leave=False):
        images  = [img.to(device) for img in images]
        outputs = model(images)

        for target, output in zip(targets, outputs):
            gt_boxes  = target["boxes"].cpu()
            gt_labels = target["labels"].cpu()

            pd_boxes  = output["boxes"].cpu()
            pd_scores = output["scores"].cpu()
            pd_labels = output["labels"].cpu()
            keep      = pd_scores >= conf_thresh
            pd_boxes, pd_labels = pd_boxes[keep], pd_labels[keep]

            gt_matched = torch.zeros(len(gt_boxes), dtype=torch.bool)

            for pb, pl in zip(pd_boxes, pd_labels):
                class_name = CLASSES[int(pl)] if int(pl) < len(CLASSES) else "unknown"
                matched = False
                for gi, (gb, gl) in enumerate(zip(gt_boxes, gt_labels)):
                    if gl != pl or gt_matched[gi]:
                        continue
                    iou = _box_iou(pb, gb)
                    if iou >= iou_thresh:
                        stats[class_name]["tp"] += 1
                        gt_matched[gi] = True
                        matched = True
                        break
                if not matched:
                    stats[class_name]["fp"] += 1

            for gi, gl in enumerate(gt_labels):
                if not gt_matched[gi]:
                    class_name = CLASSES[int(gl)] if int(gl) < len(CLASSES) else "unknown"
                    stats[class_name]["fn"] += 1

    # -- Print table ----------------------------------------------------------
    print(f"\n{'Class':<20} {'TP':>6} {'FP':>6} {'FN':>6} {'Precision':>10} {'Recall':>10}")
    print("-" * 65)
    for cls_name, s in sorted(stats.items()):
        tp, fp, fn = s["tp"], s["fp"], s["fn"]
        prec   = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        print(f"{cls_name:<20} {tp:>6} {fp:>6} {fn:>6} {prec:>10.3f} {recall:>10.3f}")
    print()
    return dict(stats)


def _box_iou(a, b):
    """IoU between two boxes [x1,y1,x2,y2]."""
    ax1, ay1, ax2, ay2 = a.tolist()
    bx1, by1, bx2, by2 = b.tolist()
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union  = area_a + area_b - inter
    return inter / max(union, 1e-6)


# ─── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate PPE detector")
    parser.add_argument("--weights", default=f"{WEIGHTS_DIR}/best.pth")
    parser.add_argument("--split",   default="val",
                        choices=["val", "test"])
    parser.add_argument("--data_dir",default=PROCESSED_DIR)
    parser.add_argument("--batch",   type=int, default=1)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, val_loader, test_loader = build_dataloaders(args.data_dir, args.batch)
    loader = val_loader if args.split == "val" else test_loader

    model = build_model()
    load_checkpoint(model, args.weights, device=device)
    model.to(device)

    mAP = evaluate(model, loader, device)
    print(f"\n[METRICS]  mAP @ 0.50:0.95 = {mAP:.4f}")
    per_class_report(model, loader, device)
