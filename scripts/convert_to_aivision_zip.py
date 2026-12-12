r"""
Convert a dataset from another platform into a zip that AI Vision can import.

Supports two common formats (it finds out by itself which one you have):
  1. YOLO  : images + .txt label files (one line per box: class x_center y_center w h,
             all values between 0 and 1) + classes.txt or data.yaml with the class names
  2. COCO  : images + one .json file with "images", "annotations", "categories"

How to run (PowerShell):
    python scripts\convert_to_aivision_zip.py  <input folder or .zip>  <output.zip>

Then in AI Vision use "Import Dataset (.zip)" or "Import big zip (path)".
Only boxes are converted (not polygons).
"""
import json
import os
import sys
import tempfile
import zipfile

from PIL import Image

IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def find_images(folder):
    """Return {file name without extension: full path} for every image."""
    found = {}
    for root, _dirs, files in os.walk(folder):
        for name in files:
            if name.lower().endswith(IMAGE_EXT):
                found[os.path.splitext(name)[0]] = os.path.join(root, name)
    return found


def read_class_names(folder):
    """Class names from classes.txt, obj.names or data.yaml (YOLO)."""
    for root, _dirs, files in os.walk(folder):
        for name in files:
            path = os.path.join(root, name)
            if name in ("classes.txt", "obj.names", "labels.txt"):
                with open(path, encoding="utf-8") as f:
                    return [line.strip() for line in f if line.strip()]
            if name in ("data.yaml", "dataset.yaml"):
                import yaml
                with open(path, encoding="utf-8") as f:
                    names = yaml.safe_load(f).get("names", [])
                if isinstance(names, dict):          # {0: 'a', 1: 'b'}
                    names = [names[k] for k in sorted(names)]
                return list(names)
    return []


def convert_yolo(folder):
    classes = read_class_names(folder)
    images = find_images(folder)
    # every label file, found once: {name without .txt: full path}
    labels = {}
    for root, _dirs, files in os.walk(folder):
        for name in files:
            if name.endswith(".txt") and name not in ("classes.txt", "labels.txt"):
                labels[name[:-4]] = os.path.join(root, name)
    entries = []
    for stem, img_path in images.items():
        label_path = labels.get(stem)   # label file has the same name as the image
        anns = []
        if label_path:
            with open(label_path, encoding="utf-8") as f:
                for line in f:
                    parts = line.split()
                    if len(parts) < 5:
                        continue
                    cls_id = int(float(parts[0]))
                    while cls_id >= len(classes):    # no names given: use class_0, class_1 ...
                        classes.append(f"class_{len(classes)}")
                    xc, yc, w, h = [float(v) for v in parts[1:5]]
                    anns.append({"class_name": classes[cls_id], "bbox": [xc, yc, w, h],
                                 "annotation_type": "bbox", "points": None,
                                 "state": None, "source": "manual"})
        entries.append((img_path, anns))
    return classes, entries


def convert_coco(json_path, folder):
    with open(json_path, encoding="utf-8") as f:
        coco = json.load(f)
    cat_name = {c["id"]: c["name"] for c in coco["categories"]}
    classes = list(cat_name.values())
    images = find_images(folder)
    by_image = {}
    for a in coco["annotations"]:
        by_image.setdefault(a["image_id"], []).append(a)
    entries = []
    for im in coco["images"]:
        stem = os.path.splitext(os.path.basename(im["file_name"]))[0]
        if stem not in images:
            print("  image not found, skipped:", im["file_name"])
            continue
        w, h = im["width"], im["height"]
        anns = []
        for a in by_image.get(im["id"], []):
            x, y, bw, bh = a["bbox"]                  # COCO: top-left x, y, width, height in pixels
            anns.append({"class_name": cat_name[a["category_id"]],
                         "bbox": [(x + bw / 2) / w, (y + bh / 2) / h, bw / w, bh / h],
                         "annotation_type": "bbox", "points": None,
                         "state": None, "source": "manual"})
        entries.append((images[stem], anns))
    return classes, entries


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)
    source, out_zip = sys.argv[1], sys.argv[2]

    tmp = None
    if source.lower().endswith(".zip"):
        tmp = tempfile.mkdtemp()
        print("Unzipping input...")
        with zipfile.ZipFile(source) as z:
            z.extractall(tmp)
        source = tmp

    json_files = [os.path.join(r, n) for r, _d, fs in os.walk(source)
                  for n in fs if n.lower().endswith(".json")]
    coco_json = None
    for jf in json_files:
        try:
            with open(jf, encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and "annotations" in data and "images" in data:
                coco_json = jf
                break
        except Exception:
            pass

    if coco_json:
        print("Format found: COCO")
        classes, entries = convert_coco(coco_json, source)
    else:
        print("Format found: YOLO")
        classes, entries = convert_yolo(source)

    manifest = {"project_name": "converted", "project_type": "detection",
                "classes": classes, "images": []}
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_STORED) as zf:
        for n, (img_path, anns) in enumerate(entries):
            ext = os.path.splitext(img_path)[1].lower()
            stored = f"{n:06d}{ext}"
            with Image.open(img_path) as im:
                width, height = im.size
            zf.write(img_path, f"images/{stored}")
            manifest["images"].append({
                "filename": os.path.basename(img_path), "stored_filename": stored,
                "width": width, "height": height,
                "status": "annotated" if anns else "pending", "annotations": anns})
            if (n + 1) % 200 == 0:
                print(f"  {n + 1}/{len(entries)} images")
        zf.writestr("manifest.json", json.dumps(manifest, indent=2))

    boxes = sum(len(e["annotations"]) for e in manifest["images"])
    print(f"Done: {len(entries)} images, {boxes} boxes, classes: {classes}")
    print("Output:", out_zip)


if __name__ == "__main__":
    main()
