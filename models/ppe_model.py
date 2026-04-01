"""
models/ppe_model.py
─────────────────────────────────────────────────────────────────────────────
PPE Detector built on torchvision's Faster R-CNN with a ResNet-50 / FPN backbone.

Why Faster R-CNN?
  • Two-stage detector → better accuracy for small objects (goggles, helmets)
  • torchvision provides a production-quality COCO pre-trained implementation
  • Transfer learning: only the classification head is replaced; the feature
    extractor is fine-tuned from ImageNet weights
  • Reasonable real-time performance (~15-25 fps on a modern GPU)

Architecture overview:
  Input Image
      ↓
  ResNet-50 (backbone) + Feature Pyramid Network (FPN)
      ↓
  Region Proposal Network (RPN)  ← proposes candidate boxes
      ↓
  RoI Align  ← crops & resizes each proposed region
      ↓
  Box head (fc layers) → classification + box regression
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn
from torchvision.models.detection import (
    fasterrcnn_resnet50_fpn,
    fasterrcnn_resnet50_fpn_v2,
    retinanet_resnet50_fpn_v2,
    FasterRCNN,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.retinanet import RetinaNetClassificationHead
from torchvision.models import (
    MobileNet_V3_Large_Weights,
    mobilenet_v3_large,
)
from torchvision.models.detection.backbone_utils import BackboneWithFPN
from torchvision.ops.feature_pyramid_network import LastLevelMaxPool
import torchvision

from config import NUM_CLASSES, BACKBONE, DETECTOR, PRETRAINED


# ─── Model Factory ────────────────────────────────────────────────────────────

def build_model(num_classes: int = NUM_CLASSES,
                backbone: str  = BACKBONE,
                detector: str  = DETECTOR,
                pretrained: bool = PRETRAINED) -> nn.Module:
    """
    Build and return a detection model with a custom classification head.

    Args:
        num_classes : total classes INCLUDING background (index 0)
        backbone    : "resnet50" | "resnet101" | "mobilenet_v3_large"
        detector    : "faster_rcnn" | "retinanet"
        pretrained  : if True, load ImageNet weights for the backbone

    Returns:
        model (nn.Module) ready for training or inference
    """
    if detector == "faster_rcnn":
        model = _build_faster_rcnn(num_classes, backbone, pretrained)
    elif detector == "retinanet":
        model = _build_retinanet(num_classes, pretrained)
    else:
        raise ValueError(f"Unknown detector: {detector}. Choose 'faster_rcnn' or 'retinanet'.")

    return model


def _build_faster_rcnn(num_classes: int,
                        backbone: str,
                        pretrained: bool) -> nn.Module:
    """Faster R-CNN with swappable backbone."""
    if backbone in ("resnet50", "resnet50_v2"):
        # Load COCO pre-trained Faster R-CNN v2 (better accuracy)
        weights = "COCO_V1" if pretrained else None
        model   = fasterrcnn_resnet50_fpn_v2(weights=weights)

    elif backbone == "mobilenet_v3_large":
        # Lighter backbone — faster but less accurate
        from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn
        weights = "COCO_V1" if pretrained else None
        model   = fasterrcnn_mobilenet_v3_large_fpn(weights=weights)

    else:
        raise ValueError(f"Unsupported backbone: {backbone}")

    # ── Replace the box predictor head with our custom class count ──────────
    # torchvision's head expects exactly the right num_classes
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    return model


def _build_retinanet(num_classes: int, pretrained: bool) -> nn.Module:
    """Single-stage RetinaNet — faster inference but lower small-object accuracy."""
    weights = "COCO_V1" if pretrained else None
    model   = retinanet_resnet50_fpn_v2(weights=weights)

    # Replace classification head
    num_anchors = model.head.classification_head.num_anchors
    model.head.classification_head = RetinaNetClassificationHead(
        in_channels=256,
        num_anchors=num_anchors,
        num_classes=num_classes,  # background is implicit in RetinaNet
        norm_layer=nn.BatchNorm2d,
    )
    return model


# ─── Parameter Groups for Differential Learning Rates ─────────────────────────

def get_param_groups(model: nn.Module,
                     backbone_lr: float = 1e-4,
                     head_lr: float = 5e-3) -> list:
    """
    Use a lower LR for the pre-trained backbone and a higher LR for the
    newly initialised detection head — a standard transfer learning trick.
    """
    backbone_params, head_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "backbone" in name:
            backbone_params.append(param)
        else:
            head_params.append(param)
    return [
        {"params": backbone_params, "lr": backbone_lr},
        {"params": head_params,     "lr": head_lr},
    ]


# ─── Model Info ───────────────────────────────────────────────────────────────

def model_summary(model: nn.Module):
    total  = sum(p.numel() for p in model.parameters())
    train  = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total params     : {total:,}")
    print(f"  Trainable params : {train:,}")
    print(f"  Frozen params    : {total - train:,}")


# ─── Save / Load ──────────────────────────────────────────────────────────────

def save_checkpoint(model: nn.Module, optimizer, epoch: int,
                    best_map: float, path: str):
    """Save model weights + optimizer state + metadata."""
    torch.save({
        "epoch":    epoch,
        "best_map": best_map,
        "model":    model.state_dict(),
        "optimizer": optimizer.state_dict(),
    }, path)
    print(f"  [SAVED]  Checkpoint saved -> {path}")


def load_checkpoint(model: nn.Module, path: str,
                    optimizer=None, device="cpu"):
    """Load a checkpoint; optionally restore optimizer state."""
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model"])
    if optimizer and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    print(f"  [OK]  Loaded checkpoint from '{path}'  "
          f"(epoch {ckpt.get('epoch', '?')}, mAP {ckpt.get('best_map', 0):.4f})")
    return ckpt.get("epoch", 0), ckpt.get("best_map", 0.0)


# ─── Quick test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    model = build_model()
    model.eval()
    model_summary(model)

    # Dummy forward pass
    dummy = [torch.rand(3, 600, 800)]
    with torch.no_grad():
        out = model(dummy)
    print("\nSample output keys:", list(out[0].keys()))
    print("Boxes shape        :", out[0]["boxes"].shape)
    print("Scores shape       :", out[0]["scores"].shape)
    print("Labels shape       :", out[0]["labels"].shape)
