# 🦺 PPE Safety Compliance System

**Real-time detection of hard hats, safety vests, and goggles using PyTorch + OpenCV.**

---

## 📁 Project Structure

```
ppe_safety_system/
│
├── config.py                   ← All hyper-parameters & constants (edit here first)
├── main.py                     ← Master CLI entry point
├── requirements.txt
│
├── data/
│   ├── prepare_dataset.py      ← Download, parse, split the dataset
│   └── ppe_dataset.py          ← PyTorch Dataset + DataLoader
│
├── models/
│   └── ppe_model.py            ← Faster R-CNN model definition & checkpointing
│
├── training/
│   ├── train.py                ← Full training loop (mixed precision, TensorBoard)
│   └── evaluate.py             ← COCO mAP + per-class precision/recall
│
├── detection/
│   ├── realtime.py             ← OpenCV real-time pipeline (async inference)
│   └── safety_logic.py         ← Violation detection engine (pure Python)
│
├── utils/
│   ├── visualization.py        ← All OpenCV drawing helpers
│   └── helpers.py              ← Dataset stats, augmentation preview, plots
│
└── weights/                    ← Saved model checkpoints (.pth files)
```

---

## 🏗️ Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                    FASTER R-CNN PIPELINE                          │
│                                                                  │
│  Input Frame (BGR)                                               │
│       │                                                          │
│       ▼  preprocess_frame()                                       │
│  Normalised Tensor [3, H, W]                                     │
│       │                                                          │
│       ▼                                                          │
│  ┌─────────────────┐    ┌──────────────────────────────────┐    │
│  │ ResNet-50 + FPN  │    │  Feature Pyramid Network (FPN)   │    │
│  │  (backbone)      │───▶│  P2, P3, P4, P5, P6 feature maps │    │
│  └─────────────────┘    └──────────────────────────────────┘    │
│                                    │                             │
│                          ┌─────────▼──────────┐                 │
│                          │  Region Proposal    │                 │
│                          │  Network (RPN)      │                 │
│                          │  ~2000 proposals    │                 │
│                          └─────────┬──────────┘                 │
│                                    │  NMS → top-K proposals      │
│                          ┌─────────▼──────────┐                 │
│                          │   RoI Align         │                 │
│                          │   (crop + resize)   │                 │
│                          └─────────┬──────────┘                 │
│                                    │                             │
│                    ┌───────────────┼───────────────┐            │
│                    ▼               ▼               ▼            │
│             Classification    Box Regression   Scores           │
│             (7 classes)       (x,y,w,h delta)  (Softmax)        │
│                                                                  │
│  Output: boxes, labels, scores per detected object               │
└──────────────────────────────────────────────────────────────────┘

             ▼  safety_logic.analyse_frame()

┌──────────────────────────────────────────────────────────────────┐
│                    SAFETY COMPLIANCE ENGINE                       │
│                                                                  │
│  For each "person" detection:                                    │
│    ┌─────────────────────────────────────────────────┐          │
│    │  Person BBox                                     │          │
│    │  ┌─────────┐ ←── helmet overlaps? → has_helmet  │          │
│    │  │ 🪖      │                                    │          │
│    │  │         │ ←── vest overlaps?   → has_vest    │          │
│    │  │ 🦺      │                                    │          │
│    │  └─────────┘                                    │          │
│    └─────────────────────────────────────────────────┘          │
│                                                                  │
│  is_compliant = has_helmet  (extend rules in config.py)          │
│  violations   = ["NO HELMET", "NO VEST"]                         │
└──────────────────────────────────────────────────────────────────┘

             ▼  visualization.annotate_frame()

┌─────────────────────────────────────────────────┐
│  OpenCV Display                                   │
│  ┌──────────────────────────────┐ ┌──────────┐   │
│  │                              │ │ FPS: 24  │   │
│  │  [GREEN]  Worker 1 ✅        │ │ Workers:2│   │
│  │                              │ │ OK:   1  │   │
│  │  [RED flash] Worker 2        │ │ ⚠️  :   1│   │
│  │  ⚠️  NO HELMET | NO VEST    │ │ Rate: 50%│   │
│  │                              │ └──────────┘   │
│  └──────────────────────────────┘                │
│  ══════ ⚠️  SAFETY ALERT: NO HELMET ═══════════ │
└─────────────────────────────────────────────────┘
```

---

## ⚡ Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2a. Use a real dataset (recommended for a mini project)

**Option A — SHWD (Sichuan Hard-Hat Workers Dataset)**
1. Download from: https://github.com/njvisionpower/Safety-Helmet-Wearing-Dataset
2. Extract to `data/dataset/`  (should contain `.jpg` images + `.xml` annotations)
3. Run:
```bash
python main.py prepare --dataset SHWD --data_dir data/dataset
```

**Option B — Pictor PPE Dataset (Kaggle)**
1. Download from: https://www.kaggle.com/datasets/snehilsanyal/construction-site-safety-image-dataset-roboflow
2. Extract to `data/dataset/`
3. Run:
```bash
python main.py prepare --dataset custom --data_dir data/dataset
```

### 2b. Smoke-test with synthetic data (no download needed)

```bash
python data/prepare_dataset.py --dataset demo --demo_n 200
```

### 3. Train

```bash
# Full training (GPU recommended)
python main.py train

# Faster, lighter backbone
python main.py train --backbone mobilenet_v3_large --epochs 15

# Custom settings
python training/train.py --epochs 30 --batch_size 2 --lr 0.003
```

Training saves:
- `weights/best.pth`  — best validation mAP
- `weights/last.pth`  — latest epoch
- `weights/tb_logs/`  — TensorBoard events

### 4. Monitor training

```bash
tensorboard --logdir weights/tb_logs
# Open http://localhost:6006
```

### 5. Evaluate

```bash
python main.py evaluate --weights weights/best.pth --split test
```

### 6. Real-time detection

```bash
# Webcam (default)
python main.py detect

# Video file
python detection/realtime.py --source demo_video.mp4

# With specific weights + confidence threshold
python detection/realtime.py --source 0 --weights weights/best.pth --conf 0.6
```

**Keyboard shortcuts during detection:**
| Key | Action |
|-----|--------|
| `q` | Quit |
| `s` | Save screenshot to `runs/detect/` |

---

## ⚙️ Configuration

All parameters are in `config.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `BACKBONE` | `"resnet50"` | `"resnet50"` or `"mobilenet_v3_large"` |
| `BATCH_SIZE` | `4` | Reduce to `2` if GPU < 6 GB |
| `NUM_EPOCHS` | `20` | Training epochs |
| `LR` | `0.005` | Base learning rate |
| `CONFIDENCE_THRESHOLD` | `0.55` | Min score to show a detection |
| `PPE_OVERLAP_THRESHOLD` | `0.30` | IoU to assign PPE to a person |
| `VIDEO_SOURCE` | `0` | Webcam index or video path |

---

## 🏷️ Class Labels

| Index | Name | Description |
|-------|------|-------------|
| 0 | `__background__` | Required by Faster R-CNN |
| 1 | `person` | Worker detected |
| 2 | `helmet` | Hard hat / safety helmet |
| 3 | `safety_vest` | High-visibility vest |
| 4 | `goggles` | Safety goggles |
| 5 | `no_helmet` | Person without helmet (SHWD label) |
| 6 | `no_vest` | Person without vest |

---

## 📈 Expected Results (on SHWD dataset)

| Metric | Approx. Value |
|--------|---------------|
| mAP @ 0.50 | ~0.82 |
| mAP @ 0.50:0.95 | ~0.55 |
| Helmet recall | ~0.88 |
| Training time (GPU) | ~45 min / 20 epochs |
| Inference speed | ~18 FPS (RTX 3060) |

---

## 🛠️ Tech Stack

| Component | Library | Role |
|-----------|---------|------|
| Object detection model | `torchvision` Faster R-CNN | CNN "brain" |
| Deep learning framework | `PyTorch` | Tensors, autograd, training |
| Video I/O & display | `OpenCV` | "Eyes" — frame capture & drawing |
| Data augmentation | `albumentations` | Augment training images |
| Metrics | `pycocotools` | COCO mAP evaluation |
| Logging | `TensorBoard` | Loss and mAP curves |

---

## 📝 Mini Project Report Notes

- **Transfer Learning**: We fine-tune a ResNet-50 backbone pre-trained on ImageNet. Only the detection head is randomly initialised; the backbone uses a 10× lower learning rate.
- **Data Augmentation**: Horizontal flip, colour jitter, Gaussian noise, motion blur — implemented with Albumentations with bounding-box-aware transforms.
- **Mixed Precision Training**: `torch.cuda.amp` halves GPU memory usage and speeds up training by ~30%.
- **Async Inference**: The real-time pipeline uses a background thread for model inference so the display loop is never blocked.
- **Safety Logic**: IoU-based assignment of PPE to persons, with overlap-fraction as a fallback for small items fully contained within person boxes.
