import asyncio
import threading
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse, FileResponse
from starlette.background import BackgroundTask
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func, delete as sql_delete
from ..database import get_db
from ..models.project import Project
from ..models.image import Image
from ..models.annotation import Annotation
from ..models.user import User
from ..schemas.base import ImageResponse
from ..config import settings
from ..services.dataset_zip import manifest_from_zip
from ..api.auth import get_current_user
from ..api.deps import get_owned_project, get_owned_image
from typing import List
from pydantic import BaseModel
import os
import re
import io
import json
import uuid
import zipfile
import shutil
import logging
import tempfile
from PIL import Image as PILImage

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/images", tags=["images"])

# Formats browsers decode natively. PIL reads many more (TIFF, PPM, ...),
# but a photo that cannot be shown in a browser cannot be annotated, so
# uploads are limited to these — see upload_images.
BROWSER_DISPLAYABLE_FORMATS = {"JPEG", "PNG", "GIF", "WEBP", "BMP"}


@router.post("/upload/{project_id}")
async def upload_images(
    project_id: str,
    files: List[UploadFile] = File(...),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    await get_owned_project(project_id, current_user, db)

    project_dir = settings.upload_dir / project_id
    project_dir.mkdir(parents=True, exist_ok=True)

    uploaded_images = []
    failed_files = []

    for file in files:
        file_ext = os.path.splitext(file.filename)[1]
        unique_filename = f"{uuid.uuid4()}{file_ext}"
        file_path = project_dir / unique_filename

        try:
            contents = await file.read()
            if not contents:
                raise ValueError("File is empty")

            with open(file_path, "wb") as buffer:
                buffer.write(contents)

            with PILImage.open(file_path) as img:
                # PILImage.open() only reads the header, so a truncated or
                # corrupt file gets accepted here and then renders blank on
                # the annotation canvas with nothing to explain why. load()
                # forces the actual decode, failing now instead of silently.
                img.load()

                # Likewise, PIL reads plenty of formats browsers cannot
                # display (TIFF, CMYK JPEG, ...). Annotating happens in a
                # browser, so accepting one just produces a blank photo.
                if img.format not in BROWSER_DISPLAYABLE_FORMATS:
                    raise ValueError(
                        f"{img.format} images can't be displayed by browsers — "
                        "convert to JPEG or PNG first"
                    )
                if img.mode == "CMYK":
                    raise ValueError(
                        "CMYK images render black in most browsers — "
                        "convert to RGB JPEG or PNG first"
                    )

                width, height = img.size
                try:
                    exif_data = img._getexif()
                    if exif_data:
                        orientation = exif_data.get(274, 1)
                        if orientation in (5, 6, 7, 8):
                            width, height = height, width
                except Exception:
                    pass

            db_image = Image(
                project_id=project_id,
                filename=file.filename,
                filepath=f"/uploads/{project_id}/{unique_filename}",
                width=width,
                height=height,
            )
            db.add(db_image)
            uploaded_images.append(db_image)

        except Exception as e:
            # Clean up the bad file from disk if it was written
            if file_path.exists():
                file_path.unlink()
            failed_files.append({"filename": file.filename, "reason": str(e)})

    if uploaded_images:
        await db.commit()
        for img in uploaded_images:
            await db.refresh(img)

    return {
        "uploaded": uploaded_images,
        "failed": failed_files,
    }


@router.get("/project/{project_id}", response_model=List[ImageResponse])
async def list_project_images(
    project_id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    await get_owned_project(project_id, current_user, db)
    result = await db.execute(select(Image).where(Image.project_id == project_id))
    images = result.scalars().all()
    rows = (await db.execute(
        select(Annotation.image_id, Annotation.annotation_type, Annotation.bbox, Annotation.class_name)
        .join(Image, Image.id == Annotation.image_id)
        .where(Image.project_id == project_id)
    )).all()
    dims = {img.id: (img.width or 1, img.height or 1) for img in images}
    counts, shapes, longest, classes = {}, {}, {}, {}
    boxes = []                                      # (image_id, class, width/height in pixels)
    for image_id, atype, bbox, cls in rows:
        atype = atype or "bbox"
        counts[image_id] = counts.get(image_id, 0) + 1
        sh = shapes.setdefault(image_id, {})
        sh[atype] = sh.get(atype, 0) + 1
        cc = classes.setdefault(image_id, {})
        cc[cls] = cc.get(cls, 0) + 1
        if bbox and len(bbox) == 4:                    # every shape keeps an axis-aligned bbox
            w, h = dims[image_id]
            bw, bh = bbox[2] * w, bbox[3] * h          # box size in pixels
            if min(bw, bh) > 0:
                longest[image_id] = max(longest.get(image_id, 0), max(bw, bh) / min(bw, bh))
                boxes.append((image_id, cls, bw / bh))
    # Odd-one-out: compare each box's width/height with the usual shape of its own class.
    by_cls = {}
    for _, cls, r in boxes:
        by_cls.setdefault(cls, []).append(r)
    typical = {c: sorted(v)[len(v) // 2] for c, v in by_cls.items() if len(v) >= 5}
    odd = {}
    for image_id, cls, r in boxes:
        m = typical.get(cls)
        if m:
            odd[image_id] = max(odd.get(image_id, 1), max(r / m, m / r))      # 1 = normal, 3 = three times off
    for img in images:
        img.ann_count = counts.get(img.id, 0)      # plain attributes, read by ImageResponse
        img.ann_shapes = shapes.get(img.id, {})
        img.ann_classes = classes.get(img.id, {})
        img.ann_max_ratio = round(longest.get(img.id, 0), 2)
        img.ann_odd = round(odd.get(img.id, 1), 2)
    return images


@router.patch("/{image_id}/mark-empty", response_model=ImageResponse)
async def mark_image_empty(
    image_id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """
    Mark an image as annotated with no objects (negative/background frame).
    The image status is set to 'annotated' with zero annotation rows.
    YOLO training will generate an empty label file for it, which is valid
    and teaches the model to suppress false positives on blank frames.
    """
    image = await get_owned_image(image_id, current_user, db)
    image.status = "annotated"
    await db.commit()
    await db.refresh(image)
    return image


def _rotate_file_and_boxes(file_path, annotations, angle_deg_cw: float):
    """
    Rotate the image file on disk by an arbitrary angle (degrees, clockwise)
    with the canvas expanded so nothing is cropped, then remap every
    normalized [xc, yc, w, h] bbox into the new frame.

    For non-90° angles an axis-aligned box can only approximate the rotated
    region, so each box becomes the axis-aligned hull of its rotated corners.
    Returns (new_width, new_height).
    """
    import math
    from PIL import ImageOps

    with PILImage.open(file_path) as img:
        img = ImageOps.exif_transpose(img)
        old_w, old_h = img.size
        # PIL rotates counter-clockwise for positive angles
        rotated = img.rotate(
            -angle_deg_cw, expand=True, resample=PILImage.BICUBIC,
            fillcolor=(0, 0, 0) if img.mode == "RGB" else 0,
        )
        rotated.save(file_path)
        new_w, new_h = rotated.size

    # Visual CCW rotation of the image by theta maps a pixel (x, y) —
    # y-axis pointing down — to:
    #   x' =  (x-cx)·cosθ + (y-cy)·sinθ + cx'
    #   y' = -(x-cx)·sinθ + (y-cy)·cosθ + cy'
    theta = math.radians(-angle_deg_cw)
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    cx, cy = old_w / 2.0, old_h / 2.0
    ncx, ncy = new_w / 2.0, new_h / 2.0

    for ann in annotations:
        if not ann.bbox or len(ann.bbox) != 4:
            continue
        xc, yc, w, h = ann.bbox
        px, py, pw, ph = xc * old_w, yc * old_h, w * old_w, h * old_h
        corners = [
            (px - pw / 2, py - ph / 2), (px + pw / 2, py - ph / 2),
            (px - pw / 2, py + ph / 2), (px + pw / 2, py + ph / 2),
        ]
        xs, ys = [], []
        for x, y in corners:
            xs.append((x - cx) * cos_t + (y - cy) * sin_t + ncx)
            ys.append(-(x - cx) * sin_t + (y - cy) * cos_t + ncy)
        x0, x1 = max(0.0, min(xs)), min(float(new_w), max(xs))
        y0, y1 = max(0.0, min(ys)), min(float(new_h), max(ys))
        ann.bbox = [
            (x0 + x1) / 2 / new_w, (y0 + y1) / 2 / new_h,
            (x1 - x0) / new_w, (y1 - y0) / new_h,
        ]

    return new_w, new_h


def _detect_text_skew(file_path) -> float:
    """
    Estimate the dominant text/edge skew angle in degrees (clockwise-positive,
    i.e. the amount the content is tilted CW from horizontal). Returns 0.0
    when no confident estimate is found.

    Works on engraved/stamped plates: edge map -> probabilistic Hough lines ->
    length-weighted median of near-horizontal segment angles.
    """
    import math
    import cv2
    import numpy as np

    img = cv2.imread(str(file_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return 0.0
    # Downscale big photos so Hough stays fast and noise-tolerant
    scale = 1200.0 / max(img.shape) if max(img.shape) > 1200 else 1.0
    if scale < 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    edges = cv2.Canny(img, 50, 150)
    min_len = max(20, int(min(img.shape) * 0.10))
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180, threshold=60,
        minLineLength=min_len, maxLineGap=8,
    )
    if lines is None:
        return 0.0

    weighted = []  # (angle_deg, length)
    for line in lines:
        x1, y1, x2, y2 = np.ravel(line)[:4]
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        if length < min_len:
            continue
        angle = math.degrees(math.atan2(dy, dx))
        # Fold into [-45, 45): treat vertical strokes as their horizontal complement
        while angle <= -45:
            angle += 90
        while angle > 45:
            angle -= 90
        weighted.append((angle, length))

    if not weighted:
        return 0.0

    # Length-weighted median angle
    weighted.sort(key=lambda t: t[0])
    total = sum(l for _, l in weighted)
    acc = 0.0
    skew = 0.0
    for angle, length in weighted:
        acc += length
        if acc >= total / 2:
            skew = angle
            break

    # Sub-degree tilts aren't worth resampling; huge estimates are unreliable
    if abs(skew) < 0.3 or abs(skew) > 44.0:
        return 0.0
    return skew


def _image_file(image):
    file_path = settings.upload_dir.parent / image.filepath.lstrip("/")
    if not file_path.exists():
        file_path = settings.upload_dir / image.filepath.replace("/uploads/", "", 1)
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Image file not found on disk")
    return file_path


def _file_size(file_path):
    """(width, height) as a browser shows the file (EXIF orientation applied)."""
    with PILImage.open(file_path) as img:
        w, h = img.size
        if img.getexif().get(0x0112, 1) in (5, 6, 7, 8):
            w, h = h, w
    return w, h


async def _rotate_image_obj(image, direction: str, db: AsyncSession, file: bool = True, labels: bool = True):
    """Rotate the image file 90° on disk and/or remap its boxes / polygon
    points (``file`` / ``labels`` pick which). Does not commit."""
    file_path = _image_file(image)

    if file:
        try:
            from PIL import ImageOps
            with PILImage.open(file_path) as img:
                # Bake in any EXIF orientation first so the pixels match what
                # the browser has been displaying, then rotate.
                img = ImageOps.exif_transpose(img)
                # PIL's rotate is counter-clockwise; expand=True swaps dimensions
                rotated = img.rotate(-90 if direction == "cw" else 90, expand=True)
                rotated.save(file_path)
                image.width, image.height = rotated.size
        except Exception as e:
            logger.error("Could not rotate image: %s", e)
            raise HTTPException(status_code=422, detail="Could not rotate image")
    else:
        image.width, image.height = _file_size(file_path)   # trust the real file

    if not labels:
        return
    # Remap normalized [xc, yc, w, h] boxes (and polygon / segment points) into the rotated frame
    result = await db.execute(select(Annotation).where(Annotation.image_id == image.id))
    for ann in result.scalars().all():
        if ann.bbox and len(ann.bbox) == 4:
            xc, yc, w, h = ann.bbox
            ann.bbox = [1 - yc, xc, h, w] if direction == "cw" else [yc, 1 - xc, h, w]
        if ann.points:
            ann.points = [[1 - y, x] if direction == "cw" else [y, 1 - x] for x, y in ann.points]


@router.get("/project/{project_id}/size-mismatches")
async def size_mismatches(
    project_id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Images whose real file shape differs from the stored width/height.
    ``swapped`` = the file is landscape/portrait the other way round than the
    database says - what you get when labels were rotated but the picture was not."""
    await get_owned_project(project_id, current_user, db)
    imgs = (await db.execute(select(Image).where(Image.project_id == project_id))).scalars().all()
    swapped, other, missing = [], [], 0
    for im in imgs:
        try:
            fw, fh = _file_size(_image_file(im))
        except Exception:
            missing += 1
            continue
        if (fw, fh) == (im.width, im.height):
            continue
        row = {"id": im.id, "filename": im.filename, "db": [im.width, im.height], "file": [fw, fh]}
        (swapped if (fw, fh) == (im.height, im.width) else other).append(row)
    return {"checked": len(imgs), "swapped": swapped, "other": other, "missing_files": missing}


class IdsBody(BaseModel):
    image_ids: List[str]


@router.post("/project/{project_id}/reset-empty")
async def reset_empty_status(
    project_id: str,
    body: IdsBody,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Of the listed images, set those with NO annotations back to 'pending'
    (repairs images left 'annotated' after their boxes were deleted)."""
    await get_owned_project(project_id, current_user, db)
    imgs = (await db.execute(
        select(Image).where(Image.project_id == project_id, Image.id.in_(body.image_ids),
                            Image.status != "pending"))).scalars().all()
    has_ann = set()
    if imgs:
        rows = await db.execute(select(Annotation.image_id).where(Annotation.image_id.in_([i.id for i in imgs])).distinct())
        has_ann = {r[0] for r in rows.all()}
    reset = [i for i in imgs if i.id not in has_ann]
    for i in reset:
        i.status = "pending"
    await db.commit()
    return {"reset": [i.id for i in reset]}


class FixSizeBody(BaseModel):
    image_ids: List[str]
    mode: str       # "rotate_files": rotate the pictures clockwise to match the (already rotated) labels
                    # "revert_labels": rotate the labels back counter-clockwise to match the pictures


@router.post("/project/{project_id}/fix-size-mismatch")
async def fix_size_mismatch(
    project_id: str,
    body: FixSizeBody,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    if body.mode not in ("rotate_files", "revert_labels"):
        raise HTTPException(status_code=400, detail="mode must be 'rotate_files' or 'revert_labels'")
    await get_owned_project(project_id, current_user, db)
    imgs = (await db.execute(
        select(Image).where(Image.project_id == project_id, Image.id.in_(body.image_ids)))).scalars().all()
    fixed, failed = [], []
    for im in imgs:
        try:
            fw, fh = _file_size(_image_file(im))
            if (fw, fh) != (im.height, im.width):      # only the clean "swapped" case is touched
                failed.append({"id": im.id, "filename": im.filename, "error": "not a simple rotated-labels mismatch"})
                continue
            if body.mode == "rotate_files":
                await _rotate_image_obj(im, "cw", db, file=True, labels=False)
            else:
                await _rotate_image_obj(im, "ccw", db, file=False, labels=True)
            await db.commit()
            fixed.append({"id": im.id, "width": im.width, "height": im.height})
        except HTTPException as e:
            await db.rollback()
            failed.append({"id": im.id, "filename": im.filename, "error": e.detail})
    return {"fixed": fixed, "failed": failed}


@router.post("/{image_id}/rotate")
async def rotate_image(
    image_id: str,
    direction: str = "cw",
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """
    Rotate the image file 90° on disk ('cw' or 'ccw') and remap every
    annotation bbox so labels stay on their characters. Useful when a
    plate was photographed in portrait but is easier to label landscape.
    """
    if direction not in ("cw", "ccw"):
        raise HTTPException(status_code=400, detail="direction must be 'cw' or 'ccw'")

    image = await get_owned_image(image_id, current_user, db)
    await _rotate_image_obj(image, direction, db)
    await db.commit()
    await db.refresh(image)
    return {
        "status": "rotated",
        "id": image_id,
        "direction": direction,
        "width": image.width,
        "height": image.height,
    }


class BulkRotateBody(BaseModel):
    image_ids: List[str]
    direction: str = "cw"


@router.post("/project/{project_id}/rotate-bulk")
async def rotate_images_bulk(
    project_id: str,
    body: BulkRotateBody,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Rotate exactly the listed images of a project 90° (boxes and polygon
    points remapped). Each image is committed on its own, so one bad file
    does not undo the others; failures are reported."""
    if body.direction not in ("cw", "ccw"):
        raise HTTPException(status_code=400, detail="direction must be 'cw' or 'ccw'")
    await get_owned_project(project_id, current_user, db)
    result = await db.execute(
        select(Image).where(Image.project_id == project_id, Image.id.in_(body.image_ids))
    )
    rotated, failed = [], []
    for image in result.scalars().all():
        try:
            await _rotate_image_obj(image, body.direction, db)
            await db.commit()
            rotated.append({"id": image.id, "width": image.width, "height": image.height})
        except HTTPException as e:
            await db.rollback()
            failed.append({"id": image.id, "filename": image.filename, "error": e.detail})
    return {"rotated": rotated, "failed": failed}


class CopyToProjectBody(BaseModel):
    image_ids: List[str]
    new_name: str = ""
    target_project_id: str = ""
    rotate: str = ""            # "", "cw" or "ccw": rotate the COPIES 90deg (boxes / polygons move with them)


@router.post("/project/{project_id}/copy-to-project")
async def copy_images_to_project(
    project_id: str,
    body: CopyToProjectBody,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Copy the listed images (file + all boxes/polygons) into a new project
    (``new_name``) or an existing one (``target_project_id``). The source is
    left untouched; classes are added to the target."""
    import shutil
    from ..services.image_files import resolve_image_file
    if body.rotate not in ("", "cw", "ccw"):
        raise HTTPException(status_code=422, detail="rotate must be '', 'cw' or 'ccw'")
    source = await get_owned_project(project_id, current_user, db)
    if body.target_project_id:
        if body.target_project_id == project_id:
            raise HTTPException(status_code=422, detail="Pick a different project")
        target = await get_owned_project(body.target_project_id, current_user, db)
    elif body.new_name.strip():
        target = Project(name=body.new_name.strip()[:250], description=source.description, classes=[],
                         project_type=source.project_type, segments=list(source.segments or []),
                         user_id=current_user.id)
        db.add(target)
        await db.flush()
    else:
        raise HTTPException(status_code=422, detail="Choose a target project or a new project name")

    imgs = (await db.execute(select(Image).where(Image.project_id == project_id, Image.id.in_(body.image_ids)))).scalars().all()
    anns = {}
    for a in (await db.execute(select(Annotation).where(Annotation.image_id.in_([i.id for i in imgs])))).scalars().all():
        anns.setdefault(a.image_id, []).append(a)
    dest_dir = settings.upload_dir / target.id
    dest_dir.mkdir(parents=True, exist_ok=True)
    classes, copied, missing = list(target.classes or []), 0, 0
    for img in imgs:
        src = resolve_image_file(project_id, img.filepath)
        if src is None:
            missing += 1
            continue
        name = f"{uuid.uuid4()}{src.suffix}"
        shutil.copy2(src, dest_dir / name)
        new_img = Image(project_id=target.id, filename=img.filename, filepath=f"/uploads/{target.id}/{name}",
                        width=img.width, height=img.height, status=img.status)
        db.add(new_img)
        await db.flush()
        for a in anns.get(img.id, []):
            db.add(Annotation(image_id=new_img.id, class_name=a.class_name,
                              bbox=list(a.bbox) if a.bbox else None, source=a.source,
                              annotation_type=a.annotation_type, points=list(a.points) if a.points else None,
                              state=a.state))
            if a.class_name and a.class_name not in classes:
                classes.append(a.class_name)
        if body.rotate:
            await db.flush()
            await _rotate_image_obj(new_img, body.rotate, db)    # only the copy's file; the source stays as is
        copied += 1
    target.classes = classes
    await db.commit()
    return {"target_project_id": target.id, "target_name": target.name, "copied": copied, "missing_files": missing}


@router.post("/{image_id}/rotate-fine")
async def rotate_image_fine(
    image_id: str,
    angle: float,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """
    Rotate the image by an arbitrary angle in degrees (positive = clockwise)
    so a tilted plate can be leveled before drawing character boxes.
    Existing bboxes are remapped to the axis-aligned hull of their rotated
    corners — best used before annotating.
    """
    if not (-180.0 <= angle <= 180.0) or angle == 0:
        raise HTTPException(status_code=400, detail="angle must be non-zero, within ±180 degrees")

    image = await get_owned_image(image_id, current_user, db)
    file_path = settings.upload_dir.parent / image.filepath.lstrip("/")
    if not file_path.exists():
        file_path = settings.upload_dir / image.filepath.replace("/uploads/", "", 1)
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Image file not found on disk")

    result = await db.execute(select(Annotation).where(Annotation.image_id == image_id))
    anns = result.scalars().all()
    try:
        new_w, new_h = _rotate_file_and_boxes(file_path, anns, angle)
    except Exception as e:
        logger.error("Could not rotate image: %s", e)
        raise HTTPException(status_code=422, detail="Could not rotate image")

    image.width, image.height = new_w, new_h
    await db.commit()
    await db.refresh(image)
    return {
        "status": "rotated",
        "id": image_id,
        "angle": angle,
        "width": image.width,
        "height": image.height,
    }


@router.post("/{image_id}/auto-straighten")
async def auto_straighten_image(
    image_id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """
    Smart rotate: detect the dominant tilt of the engraved text/edges and
    level the image automatically. Returns the correction angle applied
    (0 when the image already looks straight or no confident estimate).
    """
    image = await get_owned_image(image_id, current_user, db)
    file_path = settings.upload_dir.parent / image.filepath.lstrip("/")
    if not file_path.exists():
        file_path = settings.upload_dir / image.filepath.replace("/uploads/", "", 1)
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Image file not found on disk")

    try:
        skew = _detect_text_skew(file_path)
    except Exception as e:
        logger.error("Skew detection failed: %s", e)
        raise HTTPException(status_code=422, detail="Skew detection failed")

    if skew == 0.0:
        return {
            "status": "already_straight",
            "id": image_id,
            "angle": 0.0,
            "width": image.width,
            "height": image.height,
        }

    result = await db.execute(select(Annotation).where(Annotation.image_id == image_id))
    anns = result.scalars().all()
    try:
        # Content is tilted `skew` degrees CW -> correct by rotating CCW
        new_w, new_h = _rotate_file_and_boxes(file_path, anns, -skew)
    except Exception as e:
        logger.error("Could not rotate image: %s", e)
        raise HTTPException(status_code=422, detail="Could not rotate image")

    image.width, image.height = new_w, new_h
    await db.commit()
    await db.refresh(image)
    return {
        "status": "rotated",
        "id": image_id,
        "angle": -skew,
        "width": image.width,
        "height": image.height,
    }


@router.post("/{image_id}/wipe")
async def wipe_image(
    image_id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Clear all annotations from an image and reset its status to pending."""
    image = await get_owned_image(image_id, current_user, db)
    await db.execute(sql_delete(Annotation).where(Annotation.image_id == image_id))
    image.status = "pending"
    await db.commit()
    return {"status": "wiped", "id": image_id}


@router.delete("/{image_id}")
async def delete_image(
    image_id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Delete an image, all its annotations, and the file from disk."""
    image = await get_owned_image(image_id, current_user, db)

    # Delete all annotations for this image
    await db.execute(sql_delete(Annotation).where(Annotation.image_id == image_id))

    # Remove the file from disk
    try:
        file_path = settings.upload_dir.parent / image.filepath.lstrip("/")
        if file_path.exists():
            file_path.unlink()
    except Exception:
        pass

    # Delete the image record
    await db.delete(image)
    await db.commit()
    return {"status": "deleted", "id": image_id}


# ── Dataset export / import ──────────────────────────────────────────
#
# Portable zip = images/ folder + manifest.json describing every image's
# annotations (all annotation_type values: bbox, polygon, segment). This
# lets a labeled dataset move between projects -- e.g. export a project's
# annotated plates and import them into a separate SAM-based project --
# without re-uploading images or redrawing any boxes/masks/polygons.

def _project_slug(name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "_", name or "").strip("_").lower()
    return slug or "project"


@router.get("/export/{project_id}")
async def export_dataset(
    project_id: str,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Download this project's images + all annotations as a single zip."""
    project = await get_owned_project(project_id, current_user, db)

    result = await db.execute(select(Image).where(Image.project_id == project_id))
    images = result.scalars().all()
    if not images:
        raise HTTPException(status_code=404, detail="This project has no images to export.")

    image_ids = [img.id for img in images]
    ann_result = await db.execute(select(Annotation).where(Annotation.image_id.in_(image_ids)))
    anns_by_image: dict = {}
    for ann in ann_result.scalars().all():
        anns_by_image.setdefault(ann.image_id, []).append({
            "class_name": ann.class_name,
            "bbox": ann.bbox,
            "annotation_type": ann.annotation_type,
            "points": ann.points,
            "state": ann.state,
            "source": ann.source,
        })

    manifest = {
        "project_name": project.name,
        "project_type": project.project_type,
        "classes": project.classes or [],
        "images": [],
    }

    cancel = threading.Event()

    def build():
        # Runs in a worker thread: zipping thousands of images used to run inside the
        # request handler and froze the whole server (every project) until it finished.
        # Write the zip to a temp file on disk, NOT into memory: a big project held in
        # a BytesIO used gigabytes of RAM and the OS killed the backend silently.
        fd, tmp_path = tempfile.mkstemp(suffix=".zip")
        os.close(fd)
        # images are already compressed (jpg/png) - storing them is far faster than deflating
        with zipfile.ZipFile(tmp_path, "w", zipfile.ZIP_STORED) as zf:
            for img in images:
                if cancel.is_set():
                    zf.close()
                    os.remove(tmp_path)
                    return None
                src_candidates = [
                    settings.upload_dir.parent / img.filepath.lstrip("/"),
                    settings.upload_dir / img.filepath.replace("/uploads/", "", 1),
                ]
                src_path = next((p for p in src_candidates if p.exists()), None)
                if src_path is None:
                    continue  # file missing on disk — skip but keep the rest of the export usable

                arc_filename = os.path.basename(img.filepath)
                zf.write(src_path, f"images/{arc_filename}")

                manifest["images"].append({
                    "filename": img.filename,
                    "stored_filename": arc_filename,
                    "width": img.width,
                    "height": img.height,
                    "status": img.status,
                    "annotations": anns_by_image.get(img.id, []),
                })
            zf.writestr("manifest.json", json.dumps(manifest, indent=2))
        return tmp_path

    async def watch_disconnect():
        # the Stop button aborts the browser request -> stop zipping instead of finishing for nobody
        while not cancel.is_set():
            if await request.is_disconnected():
                cancel.set()
                return
            await asyncio.sleep(0.5)

    watcher = asyncio.create_task(watch_disconnect())
    try:
        zip_path = await run_in_threadpool(build)
    finally:
        watcher.cancel()
    if zip_path is None:
        raise HTTPException(status_code=499, detail="Export cancelled.")

    slug = _project_slug(project.name)
    # FileResponse streams from disk in chunks; the temp file is deleted after sending.
    return FileResponse(
        zip_path,
        media_type="application/zip",
        filename=f"{slug}_dataset.zip",
        background=BackgroundTask(os.remove, zip_path),
    )


# ── Dataset export, background version (used by the app) ─────────────
# The zip is built in a background thread inside the data folder (next to the
# exe, where there is plenty of disk - NOT the system TEMP). The browser then
# downloads the finished file directly, so a big dataset is never held in
# browser memory.
_EXPORT_JOBS = {}   # job_id -> dict(state, done, total, path, error, user_id, name, cancel)


def _export_dir():
    folder = settings.upload_dir.parent / "tmp_export"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _clean_old_exports():
    """Delete zips left behind by old/crashed exports (older than 1 hour)."""
    import time
    for f in _export_dir().glob("*.zip"):
        try:
            if time.time() - f.stat().st_mtime > 3600:
                f.unlink()
        except OSError:
            pass


@router.post("/export-start/{project_id}")
async def export_start(
    project_id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Start building the dataset zip in the background. Returns a job_id."""
    project = await get_owned_project(project_id, current_user, db)
    result = await db.execute(select(Image).where(Image.project_id == project_id))
    images = result.scalars().all()
    if not images:
        raise HTTPException(status_code=404, detail="This project has no images to export.")

    ann_result = await db.execute(
        select(Annotation).where(Annotation.image_id.in_([i.id for i in images])))
    anns_by_image = {}
    for ann in ann_result.scalars().all():
        anns_by_image.setdefault(ann.image_id, []).append({
            "class_name": ann.class_name, "bbox": ann.bbox,
            "annotation_type": ann.annotation_type, "points": ann.points,
            "state": ann.state, "source": ann.source,
        })
    manifest = {
        "project_name": project.name, "project_type": project.project_type,
        "classes": project.classes or [], "images": [],
    }

    _clean_old_exports()
    job_id = uuid.uuid4().hex
    job = {"state": "running", "done": 0, "total": len(images), "path": None,
           "error": None, "user_id": current_user.id,
           "name": f"{_project_slug(project.name)}_dataset.zip", "cancel": False}
    _EXPORT_JOBS[job_id] = job
    zip_path = _export_dir() / f"{job_id}.zip"

    def build():
        try:
            with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as zf:
                for img in images:
                    if job["cancel"]:
                        break
                    candidates = [
                        settings.upload_dir.parent / img.filepath.lstrip("/"),
                        settings.upload_dir / img.filepath.replace("/uploads/", "", 1),
                    ]
                    src = next((p for p in candidates if p.exists()), None)
                    job["done"] += 1
                    if src is None:
                        continue   # file missing on disk - skip it, keep the rest
                    arc_name = os.path.basename(img.filepath)
                    zf.write(src, f"images/{arc_name}")
                    manifest["images"].append({
                        "filename": img.filename, "stored_filename": arc_name,
                        "width": img.width, "height": img.height, "status": img.status,
                        "annotations": anns_by_image.get(img.id, []),
                    })
                if not job["cancel"]:
                    zf.writestr("manifest.json", json.dumps(manifest, indent=2))
            if job["cancel"]:
                zip_path.unlink(missing_ok=True)
                job["state"] = "cancelled"
            else:
                job["path"] = str(zip_path)
                job["state"] = "ready"
        except Exception as e:
            zip_path.unlink(missing_ok=True)
            job["error"] = f"{type(e).__name__}: {e}"
            job["state"] = "error"

    threading.Thread(target=build, daemon=True).start()
    return {"job_id": job_id}


def _get_export_job(job_id: str, user_id=None):
    job = _EXPORT_JOBS.get(job_id)
    if job is None or (user_id is not None and job["user_id"] != user_id):
        raise HTTPException(status_code=404, detail="Export not found (start it again).")
    return job


@router.get("/export-status/{job_id}")
async def export_status(job_id: str, current_user: User = Depends(get_current_user)):
    job = _get_export_job(job_id, current_user.id)
    return {"state": job["state"], "done": job["done"], "total": job["total"],
            "error": job["error"]}


@router.post("/export-cancel/{job_id}")
async def export_cancel(job_id: str, current_user: User = Depends(get_current_user)):
    _get_export_job(job_id, current_user.id)["cancel"] = True
    return {"ok": True}


@router.get("/export-file/{job_id}")
async def export_file(job_id: str):
    """The finished zip. job_id is a random one-time code (so a plain browser
    download link works without a login header); the file is deleted after sending."""
    job = _get_export_job(job_id)
    if job["state"] != "ready" or not job["path"] or not os.path.exists(job["path"]):
        raise HTTPException(status_code=409, detail="The zip is not ready.")
    path = job["path"]

    def finish():
        try:
            os.remove(path)
        except OSError:
            pass
        _EXPORT_JOBS.pop(job_id, None)

    return FileResponse(path, media_type="application/zip", filename=job["name"],
                        background=BackgroundTask(finish))


def _import_log(msg):
    """Write one line to logs/import.log (next to crash_backend.log) so a failed import can be understood."""
    import datetime
    try:
        from ..crash_logs import get_log_dir
        with open(get_log_dir() / "import.log", "a", encoding="utf-8") as f:
            f.write(f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}\n")
    except Exception:
        pass


@router.post("/import/{project_id}")
async def import_dataset(
    project_id: str,
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Import a zip produced by /images/export/{project_id} into this project.

    Images are copied in under fresh filenames (no collision with anything
    already in this project) and every annotation -- bbox, precision
    polygon, or real segment mask -- is recreated as-is. New class names
    found in the manifest are merged into the project's class list.
    """
    project = await get_owned_project(project_id, current_user, db)
    _import_log(f"IMPORT (upload) start: project={project_id} file={file.filename}")

    if not file.filename or not file.filename.endswith(".zip"):
        _import_log("IMPORT (upload) refused: not a .zip file")
        raise HTTPException(status_code=400, detail="Only .zip files are supported.")

    # file.file is already a temp file on disk, so a big zip is NOT loaded into RAM.
    try:
        zf = zipfile.ZipFile(file.file)
        manifest = manifest_from_zip(zf)
    except (zipfile.BadZipFile, KeyError, ValueError) as e:
        _import_log(f"IMPORT (upload) refused: invalid zip ({type(e).__name__}: {e}) (not an AI Vision zip, and not YOLO or COCO either)")
        raise HTTPException(status_code=400, detail=f"Invalid dataset zip: {e}")
    zip_names = set(zf.namelist())
    _import_log(f"IMPORT (upload) zip opened: {len(manifest.get('images', []))} images in manifest, {len(zip_names)} files in zip")   # read the file list once, not once per image

    project_dir = settings.upload_dir / project_id
    project_dir.mkdir(parents=True, exist_ok=True)

    existing_classes = list(project.classes or [])
    imported_images = []
    imported_annotations = 0
    skipped = []

    for entry in manifest.get("images", []):
        stored_name = entry.get("stored_filename")
        arcname = entry.get("arc_path") or f"images/{stored_name}"
        if not stored_name or arcname not in zip_names:
            skipped.append(entry.get("filename", stored_name or "?"))
            continue

        file_ext = os.path.splitext(stored_name)[1]
        unique_filename = f"{uuid.uuid4()}{file_ext}"
        dest_path = project_dir / unique_filename
        try:
            with zf.open(arcname) as src, open(dest_path, "wb") as dst:
                shutil.copyfileobj(src, dst)   # copy in small pieces, not whole file in RAM
        except Exception as e:
            logging.getLogger(__name__).warning("Import: could not copy %s: %s", arcname, e)
            _import_log(f"IMPORT (upload) could not copy {arcname}: {type(e).__name__}: {e}")
            dest_path.unlink(missing_ok=True)
            skipped.append(entry.get("filename", stored_name))
            continue

        db_image = Image(
            project_id=project_id,
            filename=entry.get("filename", stored_name),
            filepath=f"/uploads/{project_id}/{unique_filename}",
            width=entry.get("width") or 0,
            height=entry.get("height") or 0,
            # Boxes make an image annotated, whatever status the exporting project
            # had stored; training and the stats only count "annotated" images.
            status="annotated" if entry.get("annotations") else entry.get("status", "pending"),
        )
        db.add(db_image)
        await db.flush()  # assigns db_image.id for its annotations below
        imported_images.append(db_image)

        for ann in entry.get("annotations", []):
            class_name = ann.get("class_name", "")
            if class_name and class_name not in existing_classes:
                existing_classes.append(class_name)
            db.add(Annotation(
                image_id=db_image.id,
                class_name=class_name,
                bbox=ann.get("bbox"),
                annotation_type=ann.get("annotation_type", "bbox"),
                points=ann.get("points"),
                state=ann.get("state"),
                source=ann.get("source", "manual"),
            ))
            imported_annotations += 1

    project.classes = existing_classes
    await db.commit()
    _import_log(f"IMPORT (upload) done: {len(imported_images)} images, {imported_annotations} annotations, {len(skipped)} skipped")
    for img in imported_images:
        await db.refresh(img)

    return {
        "status": "imported",
        "images_imported": len(imported_images),
        "annotations_imported": imported_annotations,
        "skipped": skipped,
        "classes": existing_classes,
    }


# ── Dataset import from a zip already on this computer (for big zips) ─────
# A 5 GB zip uploaded through the browser is slow and fills the TEMP drive.
# Here the user types the path of the zip (e.g. E:\old\dataset.zip); the app
# reads it straight from disk in the background and saves every 100 images.
_IMPORT_JOBS = {}   # job_id -> dict(state, done, total, annotations, skipped, error, user_id)


class ImportPathBody(BaseModel):
    path: str


@router.post("/import-path/{project_id}")
async def import_from_path(
    project_id: str,
    body: ImportPathBody,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    project = await get_owned_project(project_id, current_user, db)
    zip_path = body.path.strip().strip('"')
    _import_log(f"IMPORT (path) start: project={project_id} path={zip_path}")
    if not os.path.isfile(zip_path) or not zip_path.lower().endswith(".zip"):
        _import_log("IMPORT (path) refused: file not found or not a .zip")
        raise HTTPException(status_code=400, detail="That .zip file was not found on this computer.")
    try:
        with zipfile.ZipFile(zip_path) as zf:
            manifest = manifest_from_zip(zf)
    except (zipfile.BadZipFile, KeyError, ValueError) as e:
        _import_log(f"IMPORT (path) refused: invalid zip ({type(e).__name__}: {e}) (not an AI Vision zip, and not YOLO or COCO either)")
        raise HTTPException(status_code=400, detail=f"Invalid dataset zip: {e}")
    _import_log(f"IMPORT (path) zip ok: {len(manifest.get('images', []))} images in manifest")

    job_id = uuid.uuid4().hex
    job = {"state": "running", "done": 0, "total": len(manifest.get("images", [])),
           "annotations": 0, "skipped": 0, "error": None, "user_id": current_user.id}
    _IMPORT_JOBS[job_id] = job
    asyncio.create_task(_run_import(job, project_id, zip_path, manifest))
    return {"job_id": job_id}


async def _run_import(job, project_id, zip_path, manifest):
    from ..database import async_session
    log = logging.getLogger(__name__)
    project_dir = settings.upload_dir / project_id
    project_dir.mkdir(parents=True, exist_ok=True)
    try:
        zf = zipfile.ZipFile(zip_path)
        names = set(zf.namelist())
        async with async_session() as db:
            project = await db.get(Project, project_id)
            classes = list(project.classes or [])
            for entry in manifest.get("images", []):
                job["done"] += 1
                stored = entry.get("stored_filename")
                arc = entry.get("arc_path") or f"images/{stored}"
                if not stored or arc not in names:
                    _import_log(f"IMPORT (path) skipped, not in zip: {arc}")
                    job["skipped"] += 1
                    continue
                unique = f"{uuid.uuid4()}{os.path.splitext(stored)[1]}"
                dest = project_dir / unique

                def copy_one(arc=arc, dest=dest):
                    with zf.open(arc) as src, open(dest, "wb") as dst:
                        shutil.copyfileobj(src, dst)
                try:
                    await run_in_threadpool(copy_one)
                except Exception as e:
                    log.warning("Import: could not copy %s: %s", arc, e)
                    _import_log(f"IMPORT (path) could not copy {arc}: {type(e).__name__}: {e}")
                    dest.unlink(missing_ok=True)
                    job["skipped"] += 1
                    continue
                img = Image(
                    project_id=project_id,
                    filename=entry.get("filename", stored),
                    filepath=f"/uploads/{project_id}/{unique}",
                    width=entry.get("width") or 0,
                    height=entry.get("height") or 0,
                    status="annotated" if entry.get("annotations") else entry.get("status", "pending"),
                )
                db.add(img)
                await db.flush()
                for ann in entry.get("annotations", []):
                    name = ann.get("class_name", "")
                    if name and name not in classes:
                        classes.append(name)
                    db.add(Annotation(
                        image_id=img.id, class_name=name, bbox=ann.get("bbox"),
                        annotation_type=ann.get("annotation_type", "bbox"),
                        points=ann.get("points"), state=ann.get("state"),
                        source=ann.get("source", "manual")))
                    job["annotations"] += 1
                if job["done"] % 100 == 0:
                    project.classes = classes
                    await db.commit()
                    _import_log(f"IMPORT (path) progress: {job['done']}/{job['total']}")
            project.classes = classes
            await db.commit()
        zf.close()
        job["state"] = "done"
        _import_log(f"IMPORT (path) done: {job['done']} images seen, {job['annotations']} annotations, {job['skipped']} skipped")
    except Exception as e:
        import traceback
        _import_log(f"IMPORT (path) FAILED at image {job['done']}/{job['total']}: {type(e).__name__}: {e}\n{traceback.format_exc()}")
        log.exception("Dataset import failed")
        job["error"] = f"{type(e).__name__}: {e}"
        job["state"] = "error"


@router.get("/import-status/{job_id}")
async def import_status(job_id: str, current_user: User = Depends(get_current_user)):
    job = _IMPORT_JOBS.get(job_id)
    if job is None or job["user_id"] != current_user.id:
        raise HTTPException(status_code=404, detail="Import not found.")
    return {k: job[k] for k in ("state", "done", "total", "annotations", "skipped", "error")}
