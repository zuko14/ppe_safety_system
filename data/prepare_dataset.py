"""
data/prepare_dataset.py
─────────────────────────────────────────────────────────────────────────────
Prepares the dataset for training.

Supports two modes:
  1. SHWD (Sichuan Hard-Hat Workers Dataset) — Pascal VOC XML annotations
  2. Pictor-v3 PPE Dataset                  — COCO-style JSON annotations
  3. Custom dataset                          — point DATA_DIR at your own folder

Run:
    python data/prepare_dataset.py --dataset SHWD --data_dir data/dataset

After running you will find:
    data/processed/
        train/  images/ + annotations.json
        val/    images/ + annotations.json
        test/   images/ + annotations.json
"""

import os
import sys
import json
import shutil
import random
import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

# allow imports from project root
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import (
    CLASSES, CLASS_TO_IDX,
    DATASET_DIR, PROCESSED_DIR,
    TRAIN_RATIO, VAL_RATIO,
)

random.seed(42)


# ─── VOC XML Parser ───────────────────────────────────────────────────────────
def parse_voc_xml(xml_path: str) -> dict:
    """
    Parse a Pascal-VOC-style XML annotation file.
    Returns a dict:
        {
          "filename": str,
          "width": int, "height": int,
          "boxes": [[x1,y1,x2,y2], ...],
          "labels": [int, ...]
        }
    Unknown class names are skipped.
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    filename = root.findtext("filename", default="")
    size = root.find("size")
    width  = int(size.findtext("width",  default="0"))
    height = int(size.findtext("height", default="0"))

    boxes, labels = [], []
    for obj in root.findall("object"):
        name = obj.findtext("name", default="").strip().lower()
        # Normalise common naming variations
        name = _normalise_label(name)
        if name not in CLASS_TO_IDX or name == "__background__":
            continue
        bndbox = obj.find("bndbox")
        x1 = float(bndbox.findtext("xmin"))
        y1 = float(bndbox.findtext("ymin"))
        x2 = float(bndbox.findtext("xmax"))
        y2 = float(bndbox.findtext("ymax"))
        boxes.append([x1, y1, x2, y2])
        labels.append(CLASS_TO_IDX[name])

    return dict(filename=filename, width=width, height=height,
                boxes=boxes, labels=labels)


def _normalise_label(raw: str) -> str:
    """Map raw annotation strings to our canonical class names."""
    mapping = {
        "helmet":        "helmet",
        "hard hat":      "helmet",
        "hardhat":       "helmet",
        "hard_hat":      "helmet",
        "hat":           "helmet",
        "person":        "person",
        "worker":        "person",
        "people":        "person",
        "head":          "person",
        "safety vest":   "safety_vest",
        "safety_vest":   "safety_vest",
        "vest":          "safety_vest",
        "googles":       "goggles",
        "goggles":       "goggles",
        "no helmet":     "no_helmet",
        "no_helmet":     "no_helmet",
        "no hard hat":   "no_helmet",
        "no vest":       "no_vest",
        "no_vest":       "no_vest",
    }
    return mapping.get(raw, raw)


# ─── Dataset Scanner ──────────────────────────────────────────────────────────
def collect_samples(root_dir: str) -> list:
    """
    Walk *root_dir* and collect all (image_path, xml_path) pairs.
    Images and XMLs are matched by stem (filename without extension).
    """
    root_dir = Path(root_dir)
    img_exts = {".jpg", ".jpeg", ".png", ".bmp"}

    # Build stem → xml map
    xml_map = {p.stem: p for p in root_dir.rglob("*.xml")}

    samples = []
    for img_path in root_dir.rglob("*"):
        if img_path.suffix.lower() not in img_exts:
            continue
        xml_path = xml_map.get(img_path.stem)
        if xml_path is None:
            continue
        annotation = parse_voc_xml(str(xml_path))
        if not annotation["boxes"]:      # skip images with no valid objects
            continue
        samples.append({"image": str(img_path), "annotation": annotation})

    print(f"  Found {len(samples)} valid annotated images in '{root_dir}'")
    return samples


# ─── Split & Export ───────────────────────────────────────────────────────────
def split_and_export(samples: list, out_dir: str):
    """
    Split samples into train / val / test and write COCO-compatible JSON files
    alongside copies of the images.
    """
    random.shuffle(samples)
    n = len(samples)
    n_train = int(n * TRAIN_RATIO)
    n_val   = int(n * VAL_RATIO)

    splits = {
        "train": samples[:n_train],
        "val":   samples[n_train : n_train + n_val],
        "test":  samples[n_train + n_val :],
    }

    out_dir = Path(out_dir)
    for split_name, split_samples in splits.items():
        split_img_dir = out_dir / split_name / "images"
        split_img_dir.mkdir(parents=True, exist_ok=True)

        coco = {
            "images": [], "annotations": [], "categories": []
        }
        # categories (skip __background__ index 0)
        for idx, cls_name in enumerate(CLASSES):
            if cls_name == "__background__":
                continue
            coco["categories"].append({"id": idx, "name": cls_name})

        ann_id = 1
        for img_id, sample in enumerate(split_samples, start=1):
            src = Path(sample["image"])
            dst = split_img_dir / src.name
            shutil.copy2(src, dst)

            ann = sample["annotation"]
            coco["images"].append({
                "id": img_id,
                "file_name": src.name,
                "width": ann["width"],
                "height": ann["height"],
            })
            for box, label in zip(ann["boxes"], ann["labels"]):
                x1, y1, x2, y2 = box
                w, h = x2 - x1, y2 - y1
                coco["annotations"].append({
                    "id":           ann_id,
                    "image_id":     img_id,
                    "category_id":  label,
                    "bbox":         [x1, y1, w, h],   # COCO format: [x, y, w, h]
                    "area":         w * h,
                    "iscrowd":      0,
                })
                ann_id += 1

        ann_path = out_dir / split_name / "annotations.json"
        with open(ann_path, "w") as f:
            json.dump(coco, f, indent=2)

        print(f"  [{split_name:5s}]  {len(split_samples):4d} images  ->  {out_dir / split_name}")

    print(f"\n[OK]  Dataset prepared successfully in '{out_dir}'")


# ─── Demo / Synthetic Dataset Generator ──────────────────────────────────────
def create_demo_dataset(out_dir: str, n: int = 20):
    """
    Creates a tiny SYNTHETIC dataset (coloured rectangles) so the full
    pipeline can be tested end-to-end without downloading real data.
    Use only for smoke-testing the code; real results require real images.
    """
    import numpy as np
    try:
        import cv2
    except ImportError:
        print("OpenCV not installed. Run: pip install opencv-python")
        return

    print(f"\n[INFO]  Generating {n} synthetic demo images in '{out_dir}' ...")
    img_dir = Path(out_dir) / "images"
    xml_dir = Path(out_dir) / "annotations"
    img_dir.mkdir(parents=True, exist_ok=True)
    xml_dir.mkdir(parents=True, exist_ok=True)

    cls_names = ["person", "helmet", "safety_vest"]
    colours   = [(200,100,50), (50,200,100), (50,100,200)]

    for i in range(n):
        h, w = 480, 640
        img = np.ones((h, w, 3), dtype=np.uint8) * 220

        objects = []
        for cls_name, col in zip(cls_names, colours):
            x1 = random.randint(10, w // 2)
            y1 = random.randint(10, h // 2)
            x2 = x1 + random.randint(60, 120)
            y2 = y1 + random.randint(60, 120)
            x2, y2 = min(x2, w - 1), min(y2, h - 1)
            cv2.rectangle(img, (x1, y1), (x2, y2), col, -1)
            objects.append((cls_name, x1, y1, x2, y2))

        img_name = f"synthetic_{i:04d}.jpg"
        cv2.imwrite(str(img_dir / img_name), img)

        # Write VOC XML
        root = ET.Element("annotation")
        ET.SubElement(root, "filename").text = img_name
        sz = ET.SubElement(root, "size")
        ET.SubElement(sz, "width").text  = str(w)
        ET.SubElement(sz, "height").text = str(h)
        ET.SubElement(sz, "depth").text  = "3"
        for cls_name, x1, y1, x2, y2 in objects:
            obj = ET.SubElement(root, "object")
            ET.SubElement(obj, "name").text = cls_name
            bb = ET.SubElement(obj, "bndbox")
            ET.SubElement(bb, "xmin").text = str(x1)
            ET.SubElement(bb, "ymin").text = str(y1)
            ET.SubElement(bb, "xmax").text = str(x2)
            ET.SubElement(bb, "ymax").text = str(y2)
        tree = ET.ElementTree(root)
        tree.write(str(xml_dir / f"synthetic_{i:04d}.xml"))

    print(f"[OK]  Synthetic dataset created at '{out_dir}'")
    return str(out_dir)


# ─── CLI Entry Point ──────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Prepare PPE dataset")
    parser.add_argument("--dataset",  default="SHWD",
                        choices=["SHWD", "pictor", "custom", "demo"],
                        help="Dataset type to prepare")
    parser.add_argument("--data_dir", default=DATASET_DIR,
                        help="Directory containing raw images and XML annotations")
    parser.add_argument("--out_dir",  default=PROCESSED_DIR,
                        help="Output directory for processed train/val/test splits")
    parser.add_argument("--demo_n",   type=int, default=200,
                        help="Number of synthetic images for --dataset demo")
    args = parser.parse_args()

    if args.dataset == "demo":
        demo_dir = os.path.join(args.data_dir, "synthetic")
        create_demo_dataset(demo_dir, n=args.demo_n)
        samples = collect_samples(demo_dir)
    else:
        print(f"\n[INFO]  Scanning '{args.data_dir}' for {args.dataset} annotations ...")
        samples = collect_samples(args.data_dir)
        if not samples:
            print("\n⚠️   No samples found.  Tips:")
            print("    * Make sure images and .xml files share the same stem name.")
            print("    * Run with --dataset demo to generate synthetic data.")
            return

    split_and_export(samples, args.out_dir)


if __name__ == "__main__":
    main()
