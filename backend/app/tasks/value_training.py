"""
Whole-value classifier — the "new way" for closed-vocabulary plates.

For plates that can only say one of a few known values (badge plates
reading "4" / "6" / "10" / "11", trim-level tags, part codes), reading
character-by-character is solving a HARDER problem than the task needs:
a CTC reader must get every character right at every timestep, so one
glare frame invents or drops a digit ("4"->"44", "66"->"6"). This task
instead trains a small CNN to classify the WHOLE line crop directly
into one of the values that actually appear in the project's labels —
"which of these known values is it?" — which is dramatically more
robust with few labeled photos, because the model only has to separate
a handful of whole-image classes instead of localizing every stroke.

Reuses the CRNN's exact line-crop + normalization pipeline (de-skew,
pad, _normalize_line) so training and inference see identical geometry,
and augments each real crop many times (glare, blur, shift, contrast)
to multiply scarce real data.

Not a replacement for the CRNN on open text (the engine-block VIN can
say anything — that stays CRNN); this is the right tool when the value
set is closed.
"""
from .celery_app import celery_app
from .training import _fetch_training_data, _group_annotations, _safe_float
from .tesseract_training import _anns_to_chars, _group_chars_into_lines, drop_ignored_classes
from .crnn_training import (
    IMG_H, IMG_W, LINE_PAD_W_FRAC, LINE_PAD_H_PX,
    _normalize_line, _augment_line, _estimate_text_angle, _color_aware_gray,
)
from ..config import settings

import json
import random
import shutil
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import redis as redis_lib


_REGION_CLASS_NAMES = {"plate", "badge", "region", "serial", "serial_region"}


class _StopRequested(Exception):
    """The user pressed Stop while photos were still being prepared."""


def _stop_requested(task_id) -> bool:
    """True once if the Stop button set the stop flag for this task (flag is cleared)."""
    try:
        r = redis_lib.from_url(settings.redis_url, socket_connect_timeout=1)
        if r.get(f"stop_training:{task_id}"):
            r.delete(f"stop_training:{task_id}")
            return True
    except Exception:
        pass
    return False


def _plate_region_bbox(anns, iw, ih, region_names=None):
    """Pixel (x1,y1,x2,y2) of this image's "plate"/region annotation (a
    multi-character label like "plate" or "badge"), or None. A box drawn
    once around the whole badge, unlike per-character boxes, doesn't move
    when detection misses or hallucinates one character -- exactly the
    stability a WHOLE-IMAGE classifier needs, since a crop built from
    character-box extents changes width whenever a box is missed or a
    stray glare/reflection box fires, and a classifier will happily learn
    "wider crop" as a proxy for "more digits" and get fooled by it."""
    for ann in anns:
        name = str(ann.get("class_name", "")).strip().lower()
        if name in (region_names or _REGION_CLASS_NAMES) and ann.get("bbox"):
            xc, yc, w, h = ann["bbox"]
            x1, y1 = (xc - w / 2) * iw, (yc - h / 2) * ih
            x2, y2 = (xc + w / 2) * iw, (yc + h / 2) * ih
            if x2 - x1 >= 4 and y2 - y1 >= 4:
                return x1, y1, x2, y2
    return None


def _word_inside_region(anns, region, iw, ih, region_names=None):
    """Whole-word label for a detector region, e.g. region = "fuel cap" box
    and an annotation named "petrol" (or "diesel") drawn inside it.
    Returns the word (upper case) or None. Single-character labels are
    skipped (those are letters, read by the character engines)."""
    rx1, ry1, rx2, ry2 = region
    names = region_names or _REGION_CLASS_NAMES
    for ann in anns:
        label = str(ann.get("class_name", "")).strip()
        if len(label) <= 1 or label.lower() in names or not ann.get("bbox"):
            continue
        xc, yc, w, h = ann["bbox"]
        cx, cy = xc * iw, yc * ih
        if rx1 <= cx <= rx2 and ry1 <= cy <= ry2:
            return label.upper()
    return None


def _word_box_and_points(anns, region, iw, ih, region_names=None):
    """Same search as _word_inside_region, but returns the word's own box as pixel
    (x1, y1, x2, y2) and, when the word was drawn as a polygon, its points in pixels
    ([[x, y], ...], else None). So training can crop just the word (like the character
    reader crops one character), and can level it using the polygon. None when there is
    no such annotation."""
    rx1, ry1, rx2, ry2 = region
    names = region_names or _REGION_CLASS_NAMES
    for ann in anns:
        label = str(ann.get("class_name", "")).strip()
        if len(label) <= 1 or label.lower() in names or not ann.get("bbox"):
            continue
        xc, yc, w, h = ann["bbox"]
        cx, cy = xc * iw, yc * ih
        if rx1 <= cx <= rx2 and ry1 <= cy <= ry2:
            box = (int((xc - w / 2) * iw), int((yc - h / 2) * ih),
                   int((xc + w / 2) * iw), int((yc + h / 2) * ih))
            pts = ann.get("points")
            is_poly = ann.get("annotation_type") in ("polygon", "segment") and pts and len(pts) >= 3
            return box, ([[float(p[0]) * iw, float(p[1]) * ih] for p in pts] if is_poly else None)
    return None


def _word_box_inside_region(anns, region, iw, ih, region_names=None):
    """The word's box in pixels (x1, y1, x2, y2), or None."""
    found = _word_box_and_points(anns, region, iw, ih, region_names)
    return found[0] if found else None


def _direct_value_bbox(anns, region_names=None):
    """A single box drawn around the WHOLE badge and labeled with the
    value itself ("10", "11", "4", "6" -- not a single character) --
    the simpler alternative to per-character boxes + a region box.
    _anns_to_chars silently drops any annotation whose label isn't
    exactly one character (it assumes multi-char labels are region boxes
    like "plate"), so without this, an image annotated only this way
    contributes ZERO training crops -- not an error, just silently
    skipped. Returns (bbox, text) for the first such annotation found, or
    None. Region-class names (plate/badge/region/...) are excluded even
    though they're also multi-character, since those mark an AREA, not a
    value to classify."""
    for ann in anns:
        if not ann.get("bbox"):
            continue
        label = str(ann["class_name"]).strip().upper()
        if len(label) <= 1 or label.lower() in (region_names or _REGION_CLASS_NAMES):
            continue
        return ann["bbox"], label
    return None


def _dedupe_char_boxes(chars, iou_thresh: float = 0.5):
    """Collapse duplicate annotations of the SAME physical character --
    two overlapping boxes with the same label, from double-drawing one
    box or from manual + auto-annotate both adding a box for it -- into
    one. Without this, a clean "4"/"6"/"10"/"11" badge whose digit(s)
    each got annotated twice trains the value classifier on a doubled
    label ("4"->"44", "10"->"1100"): every character really is there
    twice in the annotation data, this isn't a stray-box problem, it's a
    duplicate-box problem, and region-filtering alone can't fix it since
    both copies sit inside the region too."""
    def iou(a, b):
        ax1, ay1, ax2, ay2 = a[1], a[2], a[3], a[4]
        bx1, by1, bx2, by2 = b[1], b[2], b[3], b[4]
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        iw_, ih_ = max(0, ix2 - ix1), max(0, iy2 - iy1)
        inter = iw_ * ih_
        if inter <= 0:
            return 0.0
        union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
        return inter / union if union > 0 else 0.0

    kept = []
    for c in chars:
        if not any(iou(c, k) >= iou_thresh for k in kept):
            kept.append(c)
    return kept


def _line_crops_for_project(img_rows, anns_by_image, progress=None, focus_color=None,
                            region_names=None, plain_gray=False, word_box_crops=False, tilt_out=None,
                            level_word=False, est_out=None, info_out=None):
    """Cut every annotated text line. Prefers the image's whole "plate"
    region box (stable width, immune to per-character detection noise)
    over the character-box-extent crop; falls back to the extent crop
    only when no region box was annotated for that image.
    Returns list of (normalized uint8 image, value string, image_id).

    focus_color: see _color_aware_gray -- narrows the color-contrast
    boost to one hue, for badges on reflective surfaces where glare
    fringing in other colors would otherwise get treated as text too."""
    crops = []
    total = len(img_rows)
    for idx, img_row in enumerate(img_rows):
        real_path = Path(".") / img_row["filepath"].lstrip("/")
        if not real_path.exists():
            real_path = settings.upload_dir.parent / Path(img_row["filepath"].lstrip("/"))
        img = cv2.imread(str(real_path))
        if img is None:
            continue
        ih, iw = img.shape[:2]
        # plain_gray=True matches the Android app, which uses a plain grayscale
        # conversion (no colour boost) before reading the crop.
        gray_full = (cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if plain_gray
                     else _color_aware_gray(img, focus_color=focus_color))
        anns = anns_by_image.get(img_row["id"], [])

        # Detector region + a word label inside it (fuel cap -> PETROL / DIESEL):
        # train on the crop of the detector region, the same crop used when reading.
        region_box = _plate_region_bbox(anns, iw, ih, region_names)
        word = _word_inside_region(anns, region_box, iw, ih, region_names) if region_box else None
        if word:
            rx1, ry1, rx2, ry2 = region_box
            # word_box_crops: train on the word's own box (plus a small margin),
            # not the whole region, so the model sees only "PETROL" / "DIESEL".
            found = _word_box_and_points(anns, region_box, iw, ih, region_names) if word_box_crops else None
            wb, word_points = found if found else (None, None)
            polygon_is_box = bool(wb and word_points and _polygon_is_plain_box(word_points, wb))
            if polygon_is_box:
                word_points = None            # still the straight box: no tilt information in it
            if wb:
                mx, my = int((wb[2] - wb[0]) * 0.1), int((wb[3] - wb[1]) * 0.1)
                rx1, ry1, rx2, ry2 = wb[0] - mx, wb[1] - my, wb[2] + mx, wb[3] + my
            x1, y1 = max(0, int(rx1)), max(0, int(ry1))
            x2, y2 = min(iw, int(rx2)), min(ih, int(ry2))
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            raw_crop = gray_full[y1:y2, x1:x2]
            img_id = img_row["id"]
            leveled = None
            if tilt_out is not None and wb:
                estimate = _estimate_word_tilt(raw_crop)
                poly_angle = _polygon_angle(word_points) if word_points else None
                tilt_out[img_id] = poly_angle if poly_angle is not None else estimate
                if est_out is not None and poly_angle is not None:
                    est_out[img_id] = estimate
                why = {}
                if level_word and poly_angle is not None:
                    leveled = _level_word_crop(gray_full, wb, poly_angle, why=why)
                auto = False
                if level_word and leveled is None:
                    # No usable polygon (plain box, or a polygon that is still the straight box):
                    # level the word with the tilt estimated from the picture, exactly like the
                    # reader does later, so training and reading see the same kind of crop.
                    leveled, _auto_tilt, _turned = _level_by_estimate(gray_full, wb)
                    auto = leveled is not None
                if info_out is not None:
                    if auto:
                        key = "leveled_auto"          # levelled with the picture estimate
                    elif leveled is not None:
                        key = "leveled"
                    elif polygon_is_box:
                        key = "polygon_is_box"        # converted to a polygon but the corners were not moved
                    elif not word_points:
                        key = "no_polygon"            # drawn as a plain box
                    elif poly_angle is None:
                        key = "polygon_no_direction"  # polygon almost square: no long side
                    else:
                        key = why.get("reason", "other")   # too_steep / odd_shape
                    info_out[key] = info_out.get(key, 0) + 1
            if leveled is not None:
                # the word turned level, tight; plus an upside-down copy (the phone can be
                # held either way round, and both are still readable)
                crops.append((_normalize_line(leveled), word, img_id))
                crops.append((_normalize_line(cv2.rotate(leveled, cv2.ROTATE_180)), word, img_id + "#180"))
            else:
                crops.append((_normalize_line(raw_crop), word, img_id))
            if progress and ((idx + 1) % 5 == 0 or idx + 1 == total):
                progress(idx + 1, total, len(crops))
            continue

        direct = _direct_value_bbox(anns, region_names)
        if direct is not None:
            (xc, yc, w, h), text = direct
            x1, y1 = max(0, int((xc - w / 2) * iw)), max(0, int((yc - h / 2) * ih))
            x2, y2 = min(iw, int((xc + w / 2) * iw)), min(ih, int((yc + h / 2) * ih))
            if x2 - x1 >= 4 and y2 - y1 >= 4:
                crops.append((_normalize_line(gray_full[y1:y2, x1:x2]), text, img_row["id"]))
            if progress and ((idx + 1) % 5 == 0 or idx + 1 == total):
                progress(idx + 1, total, len(crops))
            continue

        chars = _dedupe_char_boxes(_anns_to_chars(anns, iw, ih, region_names))
        if not chars:
            continue

        region = _plate_region_bbox(anns, iw, ih, region_names)
        if region is not None:
            rx1, ry1, rx2, ry2 = region
            # Only characters whose center actually falls INSIDE this
            # region box belong to its value -- `chars` is every
            # character annotation in the WHOLE photo, so a photo with
            # any stray/extra box elsewhere in frame (a second partially
            # -visible badge, a leftover annotation, digits on another
            # part of the car) would otherwise get concatenated into
            # this crop's label too, silently mislabeling a clean "10"
            # photo as "110" or worse -- corrupting the class the model
            # is trained on, not just the crop's pixels.
            in_region = [
                c for c in chars
                if rx1 <= (c[1] + c[3]) / 2 <= rx2 and ry1 <= (c[2] + c[4]) / 2 <= ry2
            ]
            text = "".join(str(c[0]).strip().upper()
                           for c in sorted(in_region, key=lambda c: c[1]))
            if text:
                x1, y1 = max(0, int(rx1)), max(0, int(ry1))
                x2, y2 = min(iw, int(rx2)), min(ih, int(ry2))
                crops.append((_normalize_line(gray_full[y1:y2, x1:x2]), text, img_row["id"]))
            if progress and ((idx + 1) % 5 == 0 or idx + 1 == total):
                progress(idx + 1, total, len(crops))
            continue

        line_src = gray_full
        angle = _estimate_text_angle([(c[1], c[2], c[3] - c[1], c[4] - c[2]) for c in chars])
        if abs(angle) > 2.0:
            centers = np.array(
                [[(c[1] + c[3]) / 2, (c[2] + c[4]) / 2] for c in chars], dtype=np.float32)
            cx, cy = float(centers[:, 0].mean()), float(centers[:, 1].mean())
            M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
            line_src = cv2.warpAffine(gray_full, M, (iw, ih),
                                      flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            ones = np.ones((centers.shape[0], 1), dtype=np.float32)
            rotated = (M @ np.hstack([centers, ones]).T).T
            chars = [
                (c[0], ncx - (c[3] - c[1]) / 2, ncy - (c[4] - c[2]) / 2,
                 ncx + (c[3] - c[1]) / 2, ncy + (c[4] - c[2]) / 2, c[5])
                for c, (ncx, ncy) in zip(chars, rotated)
            ]

        med_w = float(np.median([c[3] - c[1] for c in chars]))
        pad_x = med_w * LINE_PAD_W_FRAC
        for line in _group_chars_into_lines(chars):
            text = "".join(str(c[0]).strip().upper() for c in line)
            if not text:
                continue
            x1 = max(0, int(min(c[1] for c in line) - pad_x))
            y1 = max(0, int(min(c[2] for c in line) - LINE_PAD_H_PX))
            x2 = min(iw, int(max(c[3] for c in line) + pad_x))
            y2 = min(ih, int(max(c[4] for c in line) + LINE_PAD_H_PX))
            if x2 - x1 < 4 or y2 - y1 < 4:
                continue
            crops.append((_normalize_line(line_src[y1:y2, x1:x2]), text, img_row["id"]))

        if progress and ((idx + 1) % 5 == 0 or idx + 1 == total):
            progress(idx + 1, total, len(crops))
    return crops


def _jitter_geometry(img_u8: np.ndarray, rng: random.Random, max_angle: float = 6.0) -> np.ndarray:
    """Small random rotation/scale/translation of a real crop.

    A closed-vocabulary classifier trained on only a handful of real
    photos per value has nothing to learn from except those exact
    pixels -- without geometric variety it just as easily keys off the
    badge's fixed position/size/tilt in the frame (or the background
    behind it) as off the digit shape itself, and that spurious cue
    disappears on any new photo. `_augment_line` alone only varies
    brightness/contrast/blur/noise/horizontal shift, never the crop's
    scale or rotation, so this fills that gap."""
    h, w = img_u8.shape
    angle = rng.uniform(-max_angle, max_angle)
    scale = rng.uniform(0.85, 1.15)
    tx = rng.uniform(-0.05, 0.05) * w
    ty = rng.uniform(-0.08, 0.08) * h
    bg = int(np.median(np.concatenate([img_u8[:, 0], img_u8[:, -1], img_u8[0, :], img_u8[-1, :]])))
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    M[0, 2] += tx
    M[1, 2] += ty
    return cv2.warpAffine(img_u8, M, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=bg)


# ── Tilt check and leak-free validation (whole-word reader) ─────────────────
TILT_BIN = 10        # degrees per band in the tilt report
TILT_LIMIT = 40      # tilts beyond +-40 share the two outer bands


def _estimate_word_tilt(gray_crop: np.ndarray):
    """Tilt of the text in a word crop, in degrees (0 = level, positive = clockwise on the
    screen), or None when it cannot be told.

    Method (row-projection search): the text pixels are found with Otsu. Then every angle from
    -90 to +89 degrees is tried: the text pixels are projected onto rows as if the word were
    turned by that angle, and the angle where the pixels pile up in the fewest rows (the
    sharpest text lines) wins. This is steadier than the old "main direction of the pixels"
    method, which was often far off when glare or a dark edge was in the crop.
    The same steps are used by the phone app (LineNormalizer.estimateWordTilt)."""
    if gray_crop is None or gray_crop.size == 0:
        return None
    g = cv2.GaussianBlur(gray_crop, (3, 3), 0)
    _t, bw = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if cv2.countNonZero(bw) > bw.size / 2:
        bw = 255 - bw                        # the text is the smaller part
    ys, xs = np.nonzero(bw)
    if len(xs) < 30:
        return None
    if len(xs) > 3000:                       # keep it fast: 3000 evenly spread text pixels are enough
        pick = np.linspace(0, len(xs) - 1, 3000).astype(int)
        xs, ys = xs[pick], ys[pick]
    x = xs.astype(np.float64) - xs.mean()
    y = ys.astype(np.float64) - ys.mean()
    span = max(float(xs.max() - xs.min()), float(ys.max() - ys.min()), 1.0)
    bin_size = span / 60.0
    scores = []
    for a in range(-90, 90):
        th = np.radians(a)
        row = -np.sin(th) * x + np.cos(th) * y          # which text line a pixel falls on after turning by a
        idx = np.floor((row + 2 * span) / bin_size).astype(np.int64)
        counts = np.bincount(idx)
        scores.append(float(np.sum(counts.astype(np.float64) ** 2)))
    scores = np.array(scores)
    best = int(np.argmax(scores))
    if scores[best] < 1.15 * float(np.mean(scores)):    # no clear text lines (round blob, empty crop)
        return None
    return float(best - 90)


def _level_by_estimate(gray, box):
    """Levels a word using the tilt ESTIMATED from the picture (no polygon needed).
    box = the word's axis-aligned box (x1, y1, x2, y2) in pixels. A nearly vertical word
    (tilt over 35) is turned 90 degrees first, then levelled, like the phone app does.
    Returns (levelled crop or None, tilt, turned_first)."""
    h, w = gray.shape[:2]
    x1, y1 = max(0, int(round(box[0]))), max(0, int(round(box[1])))
    x2, y2 = min(w, int(round(box[2]))), min(h, int(round(box[3])))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None, None, False
    plain = gray[y1:y2, x1:x2]
    tilt = _estimate_word_tilt(plain)
    levelled = _level_word_crop(gray, (x1, y1, x2, y2), tilt)
    if levelled is None and tilt is not None and abs(tilt) > 35:
        side = cv2.rotate(plain, cv2.ROTATE_90_CLOCKWISE)
        tilt2 = _estimate_word_tilt(side)
        levelled2 = _level_word_crop(side, (0, 0, side.shape[1], side.shape[0]), tilt2)
        if levelled2 is not None:
            return levelled2, tilt2, True
    return levelled, tilt, False


def _polygon_is_plain_box(points_px, box):
    """True when a "polygon" is only the straight rectangle of its box: 4 points sitting on the
    4 corners of the box. That is what "convert to polygon" makes from a box, until someone
    drags the corners onto the tilted word. Such a polygon says nothing about the tilt (it
    would read as 0 degrees), so it must not be trusted as an angle."""
    if len(points_px) != 4:
        return False
    x1, y1, x2, y2 = box
    tol = max(2.0, 0.03 * min(x2 - x1, y2 - y1))
    corners = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
    hit = set()
    for px, py in points_px:
        near = [i for i, (cx, cy) in enumerate(corners) if abs(px - cx) <= tol and abs(py - cy) <= tol]
        if not near:
            return False
        hit.add(near[0])
    return len(hit) == 4


def _polygon_angle(points_px):
    """Tilt of a word polygon, in degrees (same sign as _estimate_word_tilt: positive =
    clockwise on the screen): the direction of the long side of the smallest rotated
    rectangle around the points. None for a polygon that is almost square (no direction)."""
    pts = np.asarray(points_px, dtype=np.float32)
    if len(pts) < 3:
        return None
    rect = cv2.minAreaRect(pts)
    (w, h) = rect[1]
    if min(w, h) < 2 or max(w, h) / min(w, h) < 1.3:
        return None
    box = cv2.boxPoints(rect)
    e0, e1 = box[1] - box[0], box[2] - box[1]
    edge = e0 if np.hypot(*e0) >= np.hypot(*e1) else e1
    angle = float(np.degrees(np.arctan2(edge[1], edge[0])))
    if angle > 90:
        angle -= 180
    if angle <= -90:
        angle += 180
    return angle


def _level_word_crop(gray, box, angle, margin=0.1, why=None):
    """Cuts the word out of the picture and turns it level. box = the word's axis-aligned
    box (x1, y1, x2, y2) in pixels, angle = its tilt in degrees. The word's own length and
    height are worked out from the box and the angle, so the crop is tight (plus `margin`
    on every side) and has no background corners. Training uses the polygon's angle,
    reading uses the angle estimated from the picture; BOTH use this same function.
    Returns None when it cannot be done (no angle, too steep, odd shape): the caller then
    uses the plain box crop."""
    def fail(reason):
        if why is not None:
            why["reason"] = reason           # tells the caller (and the training report) why
        return None

    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    if angle is None:
        return fail("no_angle")
    if w < 4 or h < 4:
        return fail("odd_shape")
    if abs(angle) > 35:
        # the box formula below cannot work this steep (at 45 degrees the box is as wide as it is
        # tall): measure the word from its text pixels instead. Over 60 the caller turns it 90 first.
        if abs(angle) <= 60:
            return _level_word_crop_text(gray, box, angle, margin, why)
        return fail("too_steep")
    theta = np.radians(abs(angle))
    c, s = float(np.cos(theta)), float(np.sin(theta))
    den = c * c - s * s
    if den < 0.3:
        return _level_word_crop_text(gray, box, angle, margin, why)
    length = (w * c - h * s) / den
    height = (h * c - w * s) / den
    if length < 4 or height < 2 or height > length * 1.05:
        return fail("odd_shape")
    out_w, out_h = int(round(length * (1 + 2 * margin))), int(round(height * (1 + 2 * margin)))
    if out_w < 4 or out_h < 4:
        return fail("odd_shape")
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    m = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)     # positive angle turns the picture counter-clockwise
    m[0, 2] += out_w / 2.0 - cx
    m[1, 2] += out_h / 2.0 - cy
    return cv2.warpAffine(gray, m, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _level_word_crop_text(gray, box, angle, margin=0.1, why=None):
    """Levels a STEEP word (35..60 degrees) when the box formula of `_level_word_crop` cannot be used.
    The word's length and height are measured from its text pixels (Otsu, smaller part) along and
    across the tilt; the crop is centred on those pixels. Same output as `_level_word_crop`: a tight,
    level word plus `margin` on every side. Port: LineNormalizer._levelWordCropByText (phone app)."""
    def fail(reason):
        if why is not None:
            why["reason"] = reason
        return None

    h_img, w_img = gray.shape[:2]
    x1, y1 = max(0, int(round(box[0]))), max(0, int(round(box[1])))
    x2, y2 = min(w_img, int(round(box[2]))), min(h_img, int(round(box[3])))
    w, h = x2 - x1, y2 - y1
    if w < 4 or h < 4:
        return fail("odd_shape")
    plain = gray[y1:y2, x1:x2]
    g = cv2.GaussianBlur(plain, (3, 3), 0)
    _t, bw = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if cv2.countNonZero(bw) > bw.size / 2:
        bw = 255 - bw
    ys, xs = np.nonzero(bw)
    if len(xs) < 30:
        return fail("odd_shape")
    th = np.radians(angle)
    c, s = float(np.cos(th)), float(np.sin(th))
    cx0, cy0 = w / 2.0, h / 2.0
    dx, dy = xs - cx0, ys - cy0
    u = dx * c + dy * s                    # along the text
    v = -dx * s + dy * c                   # across the text
    u1, u2 = np.percentile(u, [1, 99])
    v1, v2 = np.percentile(v, [1, 99])
    length, height = float(u2 - u1), float(v2 - v1)
    if length < 4 or height < 2 or height > length * 1.05:
        return fail("odd_shape")
    uc, vc = (u1 + u2) / 2.0, (v1 + v2) / 2.0
    cx, cy = x1 + cx0 + uc * c - vc * s, y1 + cy0 + uc * s + vc * c
    out_w, out_h = int(round(length * (1 + 2 * margin))), int(round(height * (1 + 2 * margin)))
    if out_w < 4 or out_h < 4:
        return fail("odd_shape")
    m = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    m[0, 2] += out_w / 2.0 - cx
    m[1, 2] += out_h / 2.0 - cy
    return cv2.warpAffine(gray, m, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _tilt_band(tilt):
    """Band number of a tilt in degrees (0 = the most negative band), None if unknown."""
    if tilt is None:
        return None
    t = max(-TILT_LIMIT, min(TILT_LIMIT - 0.001, tilt))
    return int((t + TILT_LIMIT) // TILT_BIN)


def _tilt_band_labels():
    n = (2 * TILT_LIMIT) // TILT_BIN
    return [f"{-TILT_LIMIT + i * TILT_BIN}..{-TILT_LIMIT + (i + 1) * TILT_BIN}" for i in range(n)]


def _tilt_report(by_value, tilt_of, est_of=None, error_ref=None):
    """How the tilt is spread inside each word. by_value: word -> [(image, image_id)].
    If one word sits in other bands than the other, the model can learn the tilt instead
    of the letters -- the warning says so."""
    n_bands = (2 * TILT_LIMIT) // TILT_BIN
    counts = {v: [0] * n_bands for v in by_value}
    unknown = {v: 0 for v in by_value}
    tilts = {v: [] for v in by_value}
    for v, items in by_value.items():
        for _im, img_id in items:
            if "#" in img_id:
                continue                         # an upside-down copy of a photo already counted
            t = tilt_of.get(img_id)
            band = _tilt_band(t)
            if band is None:
                unknown[v] += 1
            else:
                counts[v][band] += 1
                tilts[v].append(t)
    mean = {v: (round(sum(ts) / len(ts), 1) if ts else None) for v, ts in tilts.items()}
    # how much the tilt spreads of two words share (1.0 = same spread, 0 = never the same band)
    def share(a, b):
        sa, sb = sum(a), sum(b)
        if not sa or not sb:
            return 0.0
        return sum(min(x / sa, y / sb) for x, y in zip(a, b))
    names = list(by_value)
    overlap = min((share(counts[a], counts[b]) for i, a in enumerate(names) for b in names[i + 1:]), default=1.0)
    means = [m for m in mean.values() if m is not None]
    gap = (max(means) - min(means)) if len(means) >= 2 else 0.0
    warning = None
    if overlap < 0.7 or gap > 8:
        warning = (f"The tilt differs between the words (shared {overlap * 100:.0f}%, average tilt differs by {gap:.1f} degrees). "
                   "The model may be learning the tilt instead of the letters. Tick 'Balance the tilt' and add photos at the missing tilts.")
    # How far the picture-based estimate is from the polygon angle (tells if the phone can
    # level the word by estimating the tilt itself).
    ref = error_ref if error_ref is not None else tilt_of      # the polygon angles, before any levelling
    errors = [abs(est_of[k] - ref[k]) for k in (est_of or {})
              if est_of[k] is not None and ref.get(k) is not None]
    est_error = round(sum(errors) / len(errors), 1) if errors else None
    est_median = round(sorted(errors)[len(errors) // 2], 1) if errors else None
    def within(limit):
        return round(100 * sum(1 for e in errors if e <= limit) / len(errors)) if errors else None
    return {"bands": _tilt_band_labels(), "counts": counts, "unknown": unknown, "mean": mean,
            "overlap": round(overlap, 3), "gap_degrees": round(gap, 1), "warning": warning,
            "estimate_error_degrees": est_error, "estimate_checked": len(errors),
            "estimate_median_degrees": est_median,
            "estimate_within_5_pct": within(5), "estimate_within_10_pct": within(10),
            "estimate_within_20_pct": within(20),
            "tilt_from": ("tilt LEFT after levelling: 0 for a word levelled with its polygon, else the tilt of the photo"
                          if error_ref is not None else
                          "polygon angle where the word is a polygon, else estimated from the picture")}


def _tilt_copies(base_copies: int, value: str, band, counts: dict) -> int:
    """How many augmented copies one real crop gets so that every tilt band has the same
    number of samples from every word. A band where a word has no photo at all is the
    shortcut zone, so there the copies are cut instead of repeating one-sided data."""
    if band is None:
        return base_copies
    mine = counts[value][band]
    per_word = [c[band] for c in counts.values()]
    if mine == 0:
        return base_copies
    if min(per_word) == 0:
        return max(1, base_copies // 4)
    return int(min(base_copies * 4, max(1, round(base_copies * max(per_word) / mine))))


def _safe_tilt_bands(tilt_report, min_photos=5, min_ratio=0.4):
    """Tilt bands where EVERY word (Petrol and Diesel) has enough training photos AND the words
    are about equally common (the smaller count is at least min_ratio of the bigger).
    Only there the model has learned the letters, not the tilt. Taken from the tilt table
    that training saves in value_meta.json, so old models work too (no retraining)."""
    counts = (tilt_report or {}).get("counts") or {}
    if len(counts) < 2:
        return []
    n_bands = (2 * TILT_LIMIT) // TILT_BIN
    safe = []
    for b in range(n_bands):
        in_band = [c[b] for c in counts.values()]
        enough = all(c[b] >= max(min_photos, 0.1 * max(c)) for c in counts.values())
        balanced = min(in_band) >= min_ratio * max(in_band)       # e.g. 585 vs 92 is NOT balanced
        if enough and balanced:
            safe.append(b)
    return safe


def _safe_target_angle(tilt, safe_bands):
    """If the tilt is already in a safe band (or unknown) returns None = leave it.
    Otherwise returns the middle angle of the nearest safe band = where to turn the word to."""
    if tilt is None or not safe_bands or _tilt_band(tilt) in safe_bands:
        return None
    centers = [-TILT_LIMIT + (b + 0.5) * TILT_BIN for b in safe_bands]
    return min(centers, key=lambda c: abs(c - tilt))


def _tilt_level_crop(level_crop, target_angle):
    """Takes a LEVEL word crop and tilts it to target_angle (same sign as the tilt
    estimate: positive = clockwise on the screen)."""
    h, w = level_crop.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), -target_angle, 1.0)
    return cv2.warpAffine(level_crop, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _split_val_blocks(items, name_of, val_ratio, rng, block=10):
    """Leak-free split of ONE word's photos. items: [(image, image_id)].
    Photos taken one after another are almost identical, so a random split puts copies
    of the same picture on both sides and the score is 100% while a new cap fails.
    Here the photos are sorted by file name (the camera app puts the time in it) and cut
    into blocks of `block` neighbours. Whole blocks go to one of three parts:
      train - what the model learns from
      val   - checked after every epoch (decides when to stop, so it is "seen" a little)
      test  - NEVER used for training or for stopping: the honest final score
    With too few photos for blocks it falls back to the old random split (val only, no test).
    Returns (val, test, train, kind)."""
    n = len(items)
    n_val = max(1, int(round(n * val_ratio))) if n >= 2 else 0
    if n >= block * 5 and val_ratio > 0:
        # an upside-down copy ("<id>#180") sorts right after its own photo
        ordered = sorted(items, key=lambda it: str(name_of.get(it[1].split("#")[0], "")) + ("~" if "#" in it[1] else ""))
        every = max(2, int(round(1 / val_ratio)))
        val, test, train = [], [], []
        for i, it in enumerate(ordered):
            b = i // block
            if b % 10 == 9:                       # about 10% of the blocks: the final test
                test.append(it)
            elif b % every == every // 2:         # about val_ratio of the blocks
                val.append(it)
            else:
                train.append(it)
        if val and test and train:
            return val, test, train, "blocks"
    shuffled = list(items)
    rng.shuffle(shuffled)
    return shuffled[:n_val], [], shuffled[n_val:] or shuffled[:1], "random"


_VALUE_FONTS = [
    cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX,
    cv2.FONT_HERSHEY_COMPLEX, cv2.FONT_HERSHEY_TRIPLEX,
    cv2.FONT_HERSHEY_PLAIN,
]


def _render_synthetic_value(text: str, rng: random.Random) -> np.ndarray:
    """Render one of the project's own known values as printed/embossed
    text on a synthetic background, into the same IMG_H x IMG_W canvas
    real crops use.

    Real badge photos for a closed value set (a handful of cars, each
    photographed once or twice) are scarce enough that the classifier
    can memorize backgrounds instead of digit shapes -- this generator
    gives it many independent looks at the ACTUAL characters in varied
    fonts/sizes/contrast/background so it has something forcing it to
    key off the glyph. It never invents new values; text always comes
    from the project's own labeled classes, so it can't teach the model
    a class it doesn't have."""
    bg = rng.randint(60, 200)
    canvas = np.full((IMG_H * 2, IMG_W * 2), bg, dtype=np.uint8)
    noise = np.random.default_rng(rng.randrange(1 << 30)).normal(
        0, rng.uniform(2, 10), canvas.shape)
    canvas = np.clip(canvas.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    font = rng.choice(_VALUE_FONTS)
    thickness = rng.randint(1, 3)
    delta = rng.randint(50, 120) * (1 if rng.random() < 0.5 else -1)
    color = int(np.clip(bg + delta, 0, 255))
    fscale = rng.uniform(1.6, 2.6)
    (tw, th), _ = cv2.getTextSize(text, font, fscale, thickness)
    org = (max(4, (IMG_W * 2 - tw) // 2 + rng.randint(-15, 15)),
           (IMG_H * 2 + th) // 2 + rng.randint(-10, 10))
    cv2.putText(canvas, text, org, font, fscale, color, thickness, cv2.LINE_AA)

    g = cv2.resize(canvas, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
    return _jitter_geometry(_normalize_line(g), rng)


def _build_value_cnn(tf, n_classes: int):
    """Small CNN over the CRNN's 32x256 line canvas -> value class."""
    layers = tf.keras.layers
    return tf.keras.Sequential([
        layers.Input(shape=(IMG_H, IMG_W, 1)),
        layers.Conv2D(32, 3, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, 3, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(128, 3, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(128, 3, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.4),
        layers.Dense(n_classes, activation="softmax"),
    ])


@celery_app.task(name="app.tasks.value_training.train_value_model", bind=True)
def train_value_model(
    self,
    project_id: str,
    epochs: int = 40,
    augment_copies: int = 40,
    hard_image_ids: list = None,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    val_ratio: float = 0.2,
    synthetic_per_class: int = 150,
    focus_color: str = None,
    region_classes: list = None,
    ignore_classes: list = None,
    plain_gray: bool = False,
    word_box_crops: bool = False,
    balance_tilt: bool = False,
    level_word: bool = False,
):
    """Train the whole-value classifier and export ocr_value.tflite +
    value_labels.txt. Classes = the distinct line texts actually labeled
    in this project (e.g. "4", "6", "10", "11").

    focus_color (e.g. "red"): set this when badges sit on a reflective
    surface whose glare carries its own color fringing, which the
    default hue-agnostic color boost would otherwise mistake for text.
    Saved into value_meta.json so inference (ocr.py::_predict_with_value)
    picks up the same setting automatically -- nothing to pass per call."""
    import tensorflow as tf
    from ..connectors.statedb_connector import StateDBConnector

    db = StateDBConnector()
    rng = random.Random(42)

    try:
        _r = redis_lib.from_url(settings.redis_url, socket_connect_timeout=1)
        _r.delete(f"stop_training:{self.request.id}")
    except Exception:
        pass

    with db.get_session() as conn:
        proj, _, img_rows, ann_rows = _fetch_training_data(
            db, conn, project_id, status_filter="annotated")
    if proj is None:
        return {"error": "Project not found"}
    if not img_rows:
        return {"error": "No annotated images found"}
    anns_by_image = drop_ignored_classes(_group_annotations(ann_rows), ignore_classes)

    def progress(cur, total, n):
        try:
            self.update_state(state="STARTED", meta={
                "phase": "building_lines", "engine": "value",
                "current": cur, "total": total, "line_crops": n})
        except Exception:
            pass
        # Stop button: used to be ignored until the first epoch ended
        if _stop_requested(self.request.id):
            raise _StopRequested()

    region_names = {str(c).strip().lower() for c in region_classes} if region_classes else None
    try:
        tilt_of, est_of, level_info = {}, {}, {}
        crops = _line_crops_for_project(img_rows, anns_by_image, progress, focus_color=focus_color,
                                        region_names=region_names, plain_gray=plain_gray,
                                        word_box_crops=word_box_crops,
                                        tilt_out=tilt_of if word_box_crops else None,
                                        level_word=bool(level_word and word_box_crops),
                                        est_out=est_of, info_out=level_info)
    except _StopRequested:
        return {"error": "Training stopped by you (while cutting the photos)."}
    by_value = defaultdict(list)
    for im, text, img_id in crops:
        by_value[text].append((im, img_id))
    if len(by_value) < 2:
        return {"error": "Need at least 2 distinct labeled values (line texts). "
                         f"Found: {sorted(by_value.keys())}"}

    classes = sorted(by_value.keys())
    cls_index = {c: i for i, c in enumerate(classes)}
    raw_counts = {c: sum(1 for _im, iid in v if '#' not in iid) for c, v in by_value.items()}   # real photos only
    name_of = {r["id"]: r["filename"] for r in img_rows}       # camera file names carry the time

    # How the tilt is spread inside each word (only when training on the word box)
    used_level = bool(level_word and level_info.get('leveled'))
    # With "Level the word" some photos are turned level (no tilt left) and the rest (no polygon,
    # too steep, odd shape) keep their tilt. Balancing must look at the tilt LEFT in each crop:
    # 0 for a levelled word, the photo's own tilt for the others. A levelled photo has an
    # upside-down copy with the id "<id>#180"; that is how they are told apart.
    leveled_ids = {i.split('#')[0] for v in by_value for _im, i in by_value[v] if i.endswith('#180')}
    left_tilt = {k: (0.0 if k in leveled_ids else t) for k, t in tilt_of.items()} if used_level else tilt_of
    tilt_info = (_tilt_report(by_value, left_tilt, est_of, error_ref=tilt_of if used_level else None)
                 if (word_box_crops and tilt_of) else None)
    use_balance = bool(balance_tilt and tilt_info)
    hard_ids = set(hard_image_ids or [])

    try:
        self.update_state(state="STARTED", meta={
            "phase": "augmenting", "engine": "value", "line_crops": len(crops)})
    except Exception:
        pass

    # Split per class FIRST (so no augmented copy of a val photo leaks into
    # train), then oversample the train side with independent augment draws.
    x_tr, y_tr, x_va, y_va = [], [], [], []
    x_te, y_te = [], []
    n_aug_seen = 0
    val_split_kinds = set()
    for value, items in by_value.items():
        val_items, test_items, train_items, split_kind = _split_val_blocks(items, name_of, val_ratio, rng)
        val_split_kinds.add(split_kind)
        for im, _ in val_items:
            x_va.append(im.astype(np.float32) / 255.0)
            y_va.append(cls_index[value])
        for im, _ in test_items:
            x_te.append(im.astype(np.float32) / 255.0)
            y_te.append(cls_index[value])
        for im, img_id in train_items:
            n_aug_seen += 1
            if n_aug_seen % 20 == 0 and _stop_requested(self.request.id):
                return {"error": "Training stopped by you (while making training copies)."}
            copies = augment_copies * (3 if img_id in hard_ids else 1)
            if use_balance:
                # equal samples per tilt band for every word (see _tilt_copies)
                copies = _tilt_copies(copies, value, _tilt_band(left_tilt.get(img_id.split('#')[0])), tilt_info["counts"])
            x_tr.append(im.astype(np.float32) / 255.0)
            y_tr.append(cls_index[value])
            for _ in range(copies):
                # Geometry jitter (rotate/scale/translate) BEFORE the
                # existing brightness/blur/glare/shift augmentation --
                # without it, every copy of a real photo shares the exact
                # same badge position/size/tilt, so the model can pass
                # training by keying on frame geometry alone instead of
                # the digit shape, then fails on any new photo where the
                # badge sits slightly differently in frame.
                # word crops: the word can be tilted a lot on a phone, so allow up to 25 degrees;
                # a levelled word only needs a small tilt (the phone's own tilt estimate is a few degrees off)
                jittered = _jitter_geometry(im, rng, max_angle=(8.0 if used_level else 25.0) if word_box_crops else 6.0)
                x_tr.append(_augment_line(jittered, rng).astype(np.float32) / 255.0)
                y_tr.append(cls_index[value])

    # Synthetic rendered digits for each of the project's OWN known
    # values -- real photos per value are often just a handful of cars,
    # which is not enough variety for the CNN to learn "what a 4 looks
    # like" instead of "what THIS car's badge photo looks like". This
    # never introduces a class the project doesn't have (see
    # _render_synthetic_value), so it only ever reinforces the real
    # labels with cheap extra variety.
    made_synthetic = 0
    if synthetic_per_class > 0:
        for value in classes:
            for _ in range(synthetic_per_class):
                im = _render_synthetic_value(value, rng)
                x_tr.append(im.astype(np.float32) / 255.0)
                y_tr.append(cls_index[value])
                made_synthetic += 1

    x_train = np.stack(x_tr)[..., None]
    y_train = np.array(y_tr, dtype=np.int64)
    if x_va:
        x_val = np.stack(x_va)[..., None]
        y_val = np.array(y_va, dtype=np.int64)
    else:
        x_val, y_val = x_train, y_train
    perm = np.random.default_rng(42).permutation(len(x_train))
    x_train, y_train = x_train[perm], y_train[perm]

    model = _build_value_cnn(tf, len(classes))
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    epoch_hist, epoch_times = [], []
    celery_task = self

    class Progress(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            logs = logs or {}
            try:
                _r = redis_lib.from_url(settings.redis_url, socket_connect_timeout=1)
                if _r.get(f"stop_training:{celery_task.request.id}"):
                    _r.delete(f"stop_training:{celery_task.request.id}")
                    self.model.stop_training = True
            except Exception:
                pass
            epoch_times.append(time.time())
            eta = None
            if len(epoch_times) >= 2:
                avg = (epoch_times[-1] - epoch_times[0]) / (len(epoch_times) - 1)
                eta = round(avg * (epochs - (epoch + 1)))
            epoch_hist.append({
                "epoch": epoch + 1, "loss": _safe_float(logs.get("loss")),
                "accuracy": _safe_float(logs.get("accuracy")),
                "val_loss": _safe_float(logs.get("val_loss")),
                "val_accuracy": _safe_float(logs.get("val_accuracy"))})
            try:
                celery_task.update_state(state="STARTED", meta={
                    "phase": "training", "engine": "value",
                    "epoch": epoch + 1, "total_epochs": epochs,
                    "eta_seconds": eta, "history": epoch_hist})
            except Exception:
                pass

    self.update_state(state="STARTED", meta={
        "phase": "training", "engine": "value", "epoch": 0,
        "total_epochs": epochs, "classes": classes,
        "split": {"train": int(len(x_train)), "val": int(len(x_val))}})

    model.fit(x_train, y_train, validation_data=(x_val, y_val),
              epochs=epochs, batch_size=batch_size, verbose=0,
              callbacks=[Progress(),
                         tf.keras.callbacks.ReduceLROnPlateau(
                             monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5),
                         tf.keras.callbacks.EarlyStopping(
                             monitor="val_accuracy", patience=10,
                             restore_best_weights=True)])

    # Evaluate: per-value accuracy + confusions
    probs = model.predict(x_val, batch_size=batch_size, verbose=0)
    preds = probs.argmax(axis=1)
    per_class, confusions = {}, defaultdict(int)
    for t, p in zip(y_val, preds):
        st = per_class.setdefault(classes[t], {"total": 0, "correct": 0})
        st["total"] += 1
        if t == p:
            st["correct"] += 1
        else:
            confusions[f"{classes[t]}->{classes[p]}"] += 1
    per_class_acc = {c: round(s["correct"] / s["total"], 4) for c, s in per_class.items()}
    val_accuracy = float((preds == y_val).mean())

    # The final test: photos the model never trained on and never stopped on.
    test_accuracy, per_class_test_acc, test_confusions = None, {}, defaultdict(int)
    if x_te:
        x_test = np.stack(x_te)[..., None]
        y_test = np.array(y_te, dtype=np.int64)
        t_preds = model.predict(x_test, batch_size=batch_size, verbose=0).argmax(axis=1)
        t_class = {}
        for t, p in zip(y_test, t_preds):
            st = t_class.setdefault(classes[t], {"total": 0, "correct": 0})
            st["total"] += 1
            if t == p:
                st["correct"] += 1
            else:
                test_confusions[f"{classes[t]}->{classes[p]}"] += 1
        per_class_test_acc = {c: round(v["correct"] / v["total"], 4) for c, v in t_class.items()}
        test_accuracy = round(float((t_preds == y_test).mean()), 4)

    # Real photos are the only ground truth for what THIS project's badges
    # actually look like; synthetic/augmented copies only multiply what's
    # already there. A class with very few real photos is still likely to
    # generalize poorly no matter how much augmentation runs on top of it,
    # so surface that plainly instead of a silent low accuracy number.
    low_data_classes = sorted(c for c, n in raw_counts.items() if n < 3)

    out_dir = settings.model_dir / project_id / "ocr_value"
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save(str(out_dir / "ocr_value.keras"))
    (out_dir / "value_labels.txt").write_text("\n".join(classes) + "\n")

    tflite_path = out_dir / "ocr_value.tflite"
    export_dir = out_dir / "_saved_model_tmp"
    try:
        model.export(str(export_dir))
        converter = tf.lite.TFLiteConverter.from_saved_model(str(export_dir))
    except Exception:
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_path.write_bytes(converter.convert())
    shutil.rmtree(export_dir, ignore_errors=True)

    meta = {
        "engine": "value",
        "input": f"grayscale {IMG_H}x{IMG_W}, /255 (CRNN line canvas)",
        "classes": classes, "raw_counts": raw_counts,
        "val_accuracy": round(val_accuracy, 4),
        "per_class_accuracy": per_class_acc,
        "test_accuracy": test_accuracy,
        "test_photos": int(len(x_te)),
        "per_class_test_accuracy": per_class_test_acc,
        "test_confusions": [{"pair": p, "count": c} for p, c in
                            sorted(test_confusions.items(), key=lambda kv: -kv[1])[:10]],
        "top_confusions": [{"pair": p, "count": c} for p, c in
                           sorted(confusions.items(), key=lambda kv: -kv[1])[:10]],
        "augment_copies": augment_copies,
        "synthetic_per_class": synthetic_per_class,
        "synthetic_lines_made": made_synthetic,
        "epochs_run": len(epoch_hist),
        "low_data_classes": low_data_classes,
        "focus_color": focus_color,
        "plain_gray": plain_gray,
        "word_box_crops": word_box_crops,
        "balance_tilt": use_balance,
        "level_word": used_level,
        "level_info": level_info,
        "tilt_report": tilt_info,
        "val_split": "blocks of neighbouring photos" if "blocks" in val_split_kinds else "random",
        # which YOLO classes were the detector region / ignored (used when reading)
        "region_classes": region_classes,
        "ignore_classes": ignore_classes,
    }
    (out_dir / "value_meta.json").write_text(json.dumps(meta, indent=2))

    # Training history: one short line per training, kept in value_runs.json. value_meta.json
    # is overwritten by every training, so without this file the earlier results are lost.
    try:
        runs_path = out_dir / "value_runs.json"
        try:
            runs = json.loads(runs_path.read_text())
        except Exception:
            runs = []
        trained_at = time.strftime("%Y-%m-%d %H:%M:%S")
        meta["trained_at"] = trained_at
        (out_dir / "value_meta.json").write_text(json.dumps(meta, indent=2))
        runs.append({
            "run": len(runs) + 1,
            "trained_at": trained_at,
            "classes": classes,
            "raw_counts": raw_counts,
            "val_accuracy": meta["val_accuracy"],
            "test_accuracy": meta["test_accuracy"],
            "test_photos": meta["test_photos"],
            "per_class_test_accuracy": meta["per_class_test_accuracy"],
            "test_confusions": meta["test_confusions"],
            "epochs_run": meta["epochs_run"],
            "options": {"word_box_crops": word_box_crops, "level_word": used_level,
                        "balance_tilt": use_balance, "plain_gray": plain_gray},
            "tilt_overlap": (tilt_info or {}).get("overlap"),
        })
        runs_path.write_text(json.dumps(runs, indent=2))
    except Exception as e:      # the history must never break a finished training
        print(f"[value_training] could not write the training history: {e}")

    return {
        "status": "success", "engine": "value",
        "model_path": str(tflite_path), "classes": classes,
        "val_accuracy": round(val_accuracy, 4),
        "per_class_accuracy": per_class_acc,
        "test_accuracy": test_accuracy, "test_photos": int(len(x_te)),
        "per_class_test_accuracy": per_class_test_acc,
        "test_confusions": meta["test_confusions"],
        "top_confusions": meta["top_confusions"],
        "raw_counts": raw_counts, "history": epoch_hist,
        "split": {"train": int(len(x_train)), "val": int(len(x_val))},
        "val_split": meta["val_split"],
        "tilt_report": tilt_info, "balance_tilt": use_balance,
        "level_word": used_level, "level_info": level_info,
        "tflite_size_kb": round(tflite_path.stat().st_size / 1024, 1),
        "low_data_classes": low_data_classes,
        "warning": (
            f"Classes with fewer than 3 real photos: {low_data_classes}. "
            "Label more photos for these values -- synthetic/augmented "
            "copies help but can't replace real examples of this "
            "project's actual badges."
        ) if low_data_classes else None,
    }
