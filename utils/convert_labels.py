import os
import cv2
from pathlib import Path
from xml.dom.minidom import parseString
from xml.etree.ElementTree import Element, SubElement, tostring

# --- Configuration -----------------------------------------------------------
CLASS_MAPPING = {
    "0": "helmet",       # Hardhat
    "1": "mask",         # Mask
    "2": "no_helmet",    # NO-Hardhat
    "3": "no_mask",      # NO-Mask
    "4": "no_vest",      # NO-Safety Vest
    "5": "person",       # Person
    "6": "cone",         # Safety Cone
    "7": "safety_vest",  # Safety Vest
    "8": "machinery",    # machinery
    "9": "vehicle"       # vehicle
}

def yolo_to_voc(yolo_coords, img_w, img_h):
    """Convert normalized x_center, y_center, w, h to absolute xmin, ymin, xmax, ymax."""
    x_c, y_c, w, h = yolo_coords
    xmin = int((x_c - w / 2) * img_w)
    xmax = int((x_c + w / 2) * img_w)
    ymin = int((y_c - h / 2) * img_h)
    ymax = int((y_c + h / 2) * img_h)
    
    # Clip to image boundaries
    xmin = max(0, min(xmin, img_w - 1))
    xmax = max(0, min(xmax, img_w - 1))
    ymin = max(0, min(ymin, img_h - 1))
    ymax = max(0, min(ymax, img_h - 1))
    
    return xmin, ymin, xmax, ymax

def create_voc_xml(image_path, annotations, out_path):
    """Generate a Pascal VOC XML file from a list of annotations."""
    folder = os.path.basename(os.path.dirname(image_path))
    filename = os.path.basename(image_path)
    
    img = cv2.imread(str(image_path))
    if img is None:
        print(f"  [ERR]  Cannot read image: {image_path}")
        return
    h, w, c = img.shape

    root = Element("annotation")
    SubElement(root, "folder").text = folder
    SubElement(root, "filename").text = filename
    SubElement(root, "path").text = str(image_path)

    source = SubElement(root, "source")
    SubElement(source, "database").text = "Unknown"

    size = SubElement(root, "size")
    SubElement(size, "width").text = str(w)
    SubElement(size, "height").text = str(h)
    SubElement(size, "depth").text = str(c)

    SubElement(root, "segmented").text = "0"

    for ann in annotations:
        obj = SubElement(root, "object")
        SubElement(obj, "name").text = ann["name"]
        SubElement(obj, "pose").text = "Unspecified"
        SubElement(obj, "truncated").text = "0"
        SubElement(obj, "difficult").text = "0"
        
        bndbox = SubElement(obj, "bndbox")
        SubElement(bndbox, "xmin").text = str(ann["xmin"])
        SubElement(bndbox, "ymin").text = str(ann["ymin"])
        SubElement(bndbox, "xmax").text = str(ann["xmax"])
        SubElement(bndbox, "ymax").text = str(ann["ymax"])

    # Pretty print
    xml_str = tostring(root)
    dom = parseString(xml_str)
    with open(out_path, "w") as f:
        f.write(dom.toprettyxml())

def convert_dataset_split(split_root, out_root):
    """Convert a single split (train/valid/test)."""
    img_dir = split_root / "images"
    lbl_dir = split_root / "labels"
    
    if not img_dir.exists() or not lbl_dir.exists():
        print(f"  [SKIP] {split_root} (missing images/labels)")
        return

    os.makedirs(out_root, exist_ok=True)
    
    print(f"  [INFO] Converting {split_root.name} split ...")
    
    for lbl_path in lbl_dir.glob("*.txt"):
        img_path = next(img_dir.glob(f"{lbl_path.stem}.*"), None)
        if not img_path:
            continue
            
        annotations = []
        with open(lbl_path, "r") as f:
            lines = f.readlines()
            
        # Get dimensions for conversion
        img = cv2.imread(str(img_path))
        if img is None: continue
        ih, iw, _ = img.shape
            
        for line in lines:
            parts = line.strip().split()
            if len(parts) < 5: continue
            
            cls_id = parts[0]
            if cls_id not in CLASS_MAPPING: continue
            
            coords = [float(p) for p in parts[1:5]]
            xmin, ymin, xmax, ymax = yolo_to_voc(coords, iw, ih)
            
            annotations.append({
                "name": CLASS_MAPPING[cls_id],
                "xmin": xmin, "ymin": ymin, "xmax": xmax, "ymax": ymax
            })
        
        if annotations:
            xml_name = f"{lbl_path.stem}.xml"
            create_voc_xml(img_path, annotations, out_root / xml_name)
            # Copy image to out root as well (consolidating)
            cv2.imwrite(str(out_root / f"{lbl_path.stem}{img_path.suffix}"), img)

def main():
    root = Path("data/dataset/css-data")
    out  = Path("data/dataset/real_ppe")
    
    for split in ["train", "valid", "test"]:
        convert_dataset_split(root / split, out)
        
    print("\n[DONE] Conversion complete. Data saved to 'data/dataset/real_ppe'")

if __name__ == "__main__":
    main()
