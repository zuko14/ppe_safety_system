"""
config.py — Central configuration for PPE Safety Compliance System
All hyper-parameters, paths, and constants live here.
"""

import os

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
DATA_DIR      = os.path.join(BASE_DIR, "data")
DATASET_DIR   = os.path.join(DATA_DIR, "dataset")          # raw images + annotations
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")        # train / val / test splits
WEIGHTS_DIR   = os.path.join(BASE_DIR, "weights")          # saved model checkpoints
RUNS_DIR      = os.path.join(BASE_DIR, "runs", "detect")   # inference output frames

# ─── Dataset ──────────────────────────────────────────────────────────────────
# Supported datasets: "SHWD" | "pictor" | "custom"
DATASET_NAME  = "SHWD"

# Class definitions  (index 0 is always background for Faster R-CNN)
CLASSES = [
    "__background__",   # 0  – required by torchvision detection models
    "person",           # 1
    "helmet",           # 2
    "safety_vest",      # 3
    "goggles",          # 4
    "no_helmet",        # 5  – violation label (person without helmet)
    "no_vest",          # 6  – violation label
]
NUM_CLASSES   = len(CLASSES)
CLASS_TO_IDX  = {c: i for i, c in enumerate(CLASSES)}

# ─── Model ────────────────────────────────────────────────────────────────────
# Backbone choices:  "resnet50" | "resnet101" | "mobilenet_v3_large"
BACKBONE      = "resnet50"
# Detector type: "faster_rcnn" | "retinanet"  (Faster R-CNN recommended)
DETECTOR      = "faster_rcnn"
PRETRAINED    = True          # start from ImageNet weights
CHECKPOINT    = None          # path to a .pth file to resume from, e.g. "weights/best.pth"

# ─── Training ─────────────────────────────────────────────────────────────────
DEVICE        = "cuda"        # "cuda" or "cpu"  (auto-selected in train.py)
BATCH_SIZE    = 4             # reduce to 2 if GPU VRAM < 6 GB
NUM_WORKERS   = 2
NUM_EPOCHS    = 20
LR            = 0.005
MOMENTUM      = 0.9
WEIGHT_DECAY  = 5e-4
LR_STEP_SIZE  = 5             # StepLR: drop LR every N epochs
LR_GAMMA      = 0.1

# Input resolution fed to the network
IMG_MIN_SIZE  = 600
IMG_MAX_SIZE  = 1000

# Dataset split ratios
TRAIN_RATIO   = 0.70
VAL_RATIO     = 0.15
TEST_RATIO    = 0.15

# ─── Inference / Real-Time ────────────────────────────────────────────────────
CONFIDENCE_THRESHOLD = 0.75   # discard detections below this score
NMS_IOU_THRESHOLD    = 0.45   # Non-Maximum Suppression IoU threshold
VIDEO_SOURCE         = 0      # 0 = webcam; or path to a video file e.g. "demo.mp4"
DISPLAY_WIDTH        = 1280
DISPLAY_HEIGHT       = 720
ALERT_FLASH_FRAMES   = 10     # number of frames a red alert box flashes

# ─── Augmentation ─────────────────────────────────────────────────────────────
AUG_HORIZONTAL_FLIP  = 0.5
AUG_BRIGHTNESS       = 0.2
AUG_CONTRAST         = 0.2
AUG_SATURATION       = 0.2

# ─── Safety Logic ─────────────────────────────────────────────────────────────
# IoU overlap required between a "person" box and a PPE box to count as "wearing"
PPE_OVERLAP_THRESHOLD = 0.30
# Which classes count as protection for which violation
PROTECTION_MAP = {
    "no_helmet":  ["helmet"],
    "no_vest":    ["safety_vest"],
}

# ─── Colours (BGR for OpenCV) ─────────────────────────────────────────────────
COLOUR_COMPLIANT  = (0,   200,  0)    # green
COLOUR_VIOLATION  = (0,   0,   255)   # red
COLOUR_PERSON     = (255, 165,   0)   # orange
COLOUR_HELMET     = (255, 255,   0)   # cyan-ish
COLOUR_VEST       = (0,   255, 255)   # yellow
COLOUR_TEXT_BG    = (20,  20,   20)
FONT_SCALE        = 0.55
FONT_THICKNESS    = 1
