"""Read a dataset zip and describe it as an AI Vision manifest.

1. A zip made by this app's Download Dataset has manifest.json: used as it is.
2. Otherwise the zip is read as a YOLO dataset (images + .txt label files + class
   names in data.yaml / classes.txt) or a COCO dataset (one .json with
   images / annotations / categories). Only boxes are imported.

Each image entry may carry "arc_path": where the picture sits inside the zip.
"""
import io
import json
import os
import posixpath

from PIL import Image as PILImage

IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
NOT_LABELS = {"classes.txt", "labels.txt", "obj.names", "readme.txt", "notes.txt"}


def _image_size(zf, arc):
    try:
        with zf.open(arc) as f:
            with PILImage.open(io.BytesIO(f.read(2 * 1024 * 1024))) as im:   # header is enough
                return im.size
    except Exception:
        try:
            with zf.open(arc) as f, PILImage.open(f) as im:
                return im.size
        except Exception:
            return 0, 0


def _class_names(zf, names):
    for n in names:
        base = posixpath.basename(n).lower()
        if base in ("data.yaml", "dataset.yaml"):
            try:
                import yaml
                found = (yaml.safe_load(zf.read(n)) or {}).get("names", [])
                if isinstance(found, dict):
                    found = [found[k] for k in sorted(found)]
                if found:
                    return [str(c) for c in found]
            except Exception:
                pass
    for n in names:
        if posixpath.basename(n).lower() in ("classes.txt", "obj.names", "labels.txt"):
            lines = zf.read(n).decode("utf-8", "ignore").splitlines()
            return [x.strip() for x in lines if x.strip()]
    return []


def _label_path(img_path, label_set, label_by_stem):
    stem = posixpath.splitext(img_path)[0]
    parts = stem.split("/")
    # train/images/a.jpg -> train/labels/a.txt   and   images/train/a.jpg -> labels/train/a.txt
    for i, p in enumerate(parts):
        if p.lower() == "images":
            cand = "/".join(parts[:i] + ["labels"] + parts[i + 1:]) + ".txt"
            if cand in label_set:
                return cand
    if stem + ".txt" in label_set:
        return stem + ".txt"
    return label_by_stem.get(posixpath.basename(stem))     # only set when the name is unique


def _from_yolo(zf, names):
    images = [n for n in names if n.lower().endswith(IMAGE_EXT) and not n.endswith("/")]
    if not images:
        raise ValueError("no manifest.json and no pictures found in the zip")
    labels = [n for n in names if n.lower().endswith(".txt") and posixpath.basename(n).lower() not in NOT_LABELS]
    label_set = set(labels)
    by_stem, dup = {}, set()
    for n in labels:
        s = posixpath.splitext(posixpath.basename(n))[0]
        if s in by_stem:
            dup.add(s)
        by_stem[s] = n
    for s in dup:
        by_stem.pop(s, None)

    classes = _class_names(zf, names)
    entries, with_labels = [], 0
    for img in images:
        anns = []
        lp = _label_path(img, label_set, by_stem)
        if lp:
            with_labels += 1
            for line in zf.read(lp).decode("utf-8", "ignore").splitlines():
                p = line.split()
                if len(p) < 5:
                    continue
                try:
                    cid = int(float(p[0]))
                    vals = [float(v) for v in p[1:]]
                except ValueError:
                    continue
                if len(p) > 5 and len(vals) % 2 == 0:            # polygon line: use its outer box
                    xs, ys = vals[0::2], vals[1::2]
                    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
                    box = [(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0]
                else:
                    box = vals[:4]
                while cid >= len(classes):
                    classes.append(f"class_{len(classes)}")
                anns.append({"class_name": classes[cid], "bbox": box, "annotation_type": "bbox",
                             "points": None, "state": None, "source": "manual"})
        w, h = _image_size(zf, img)
        entries.append({"filename": posixpath.basename(img), "stored_filename": posixpath.basename(img),
                        "arc_path": img, "width": w, "height": h,
                        "status": "annotated" if anns else "pending", "annotations": anns})
    if with_labels == 0:
        raise ValueError("no manifest.json, and no YOLO label (.txt) files next to the pictures")
    return {"project_name": "imported", "project_type": "detection", "classes": classes, "images": entries}


def _from_coco(zf, names, json_name):
    coco = json.loads(zf.read(json_name))
    cat = {c["id"]: str(c["name"]) for c in coco.get("categories", [])}
    by_base = {}
    for n in names:
        if n.lower().endswith(IMAGE_EXT):
            by_base.setdefault(posixpath.basename(n), n)
    per_image = {}
    for a in coco.get("annotations", []):
        per_image.setdefault(a["image_id"], []).append(a)
    entries = []
    for im in coco.get("images", []):
        arc = by_base.get(posixpath.basename(im["file_name"]))
        if not arc:
            continue
        w, h = im.get("width") or 0, im.get("height") or 0
        if not (w and h):
            w, h = _image_size(zf, arc)
        anns = []
        for a in per_image.get(im["id"], []):
            x, y, bw, bh = a["bbox"]                      # COCO: top-left x, y, width, height in pixels
            if not (w and h):
                continue
            anns.append({"class_name": cat.get(a["category_id"], str(a["category_id"])),
                         "bbox": [(x + bw / 2) / w, (y + bh / 2) / h, bw / w, bh / h],
                         "annotation_type": "bbox", "points": None, "state": None, "source": "manual"})
        entries.append({"filename": posixpath.basename(arc), "stored_filename": posixpath.basename(arc),
                        "arc_path": arc, "width": w, "height": h,
                        "status": "annotated" if anns else "pending", "annotations": anns})
    return {"project_name": "imported", "project_type": "detection",
            "classes": list(cat.values()), "images": entries}


def manifest_from_zip(zf):
    """Return the manifest dict for any supported zip. Raises ValueError with a readable reason."""
    names = zf.namelist()
    if "manifest.json" in names:
        return json.loads(zf.read("manifest.json"))
    for n in names:
        if n.lower().endswith(".json"):
            try:
                data = json.loads(zf.read(n))
            except Exception:
                continue
            if isinstance(data, dict) and "annotations" in data and "images" in data:
                return _from_coco(zf, names, n)
    return _from_yolo(zf, names)
