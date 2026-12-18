"""Pure helpers for reading live numbers off an Ultralytics trainer."""

from __future__ import annotations


def _as_list(v):
    """tensor / ndarray / scalar / list -> flat list of floats-ish (None stays None)."""
    if v is None:
        return None
    if hasattr(v, "tolist"):
        v = v.tolist()
    return list(v) if isinstance(v, (list, tuple)) else [v]


def _one_number(v):
    """A 0-d tensor / numpy scalar / float -> float (None if it cannot be read)."""
    try:
        if hasattr(v, "item"):
            return float(v.item())
        return float(v)
    except Exception:
        return None


def trainer_losses(trainer, default_names=("box_loss", "cls_loss", "dfl_loss")) -> dict:
    """{loss name: value} for the epoch just finished.

    Detection / segmentation trainers keep a vector of loss items (box, cls,
    dfl ...). The classification trainer keeps ONE scalar (0-d tensor), which
    the vector code could not zip with the names, so the train-loss curve was
    silently empty for classifiers. A scalar is wrapped here, and for it the
    epoch-mean running loss (``tloss``) is preferred over the last batch's.
    """
    # Newer Ultralytics (8.4+) keeps the losses as a DICT {name: value}: "tloss" is
    # the epoch mean, "loss_items" the last batch. Prefer the epoch mean. Without this,
    # the dict was treated as ONE item and the box/cls/dfl losses silently vanished
    # (the loss chart and the loss columns of the results table stayed empty).
    for attr in ("tloss", "loss_items"):
        as_dict = getattr(trainer, attr, None)
        if isinstance(as_dict, dict) and as_dict:
            return {str(name): _one_number(value) for name, value in as_dict.items()}

    vals = _as_list(getattr(trainer, "loss_items", None))
    if vals is None:
        return {}
    names = list(getattr(trainer, "loss_names", None) or default_names)
    if len(vals) == 1:
        mean = _as_list(getattr(trainer, "tloss", None))
        if mean and len(mean) == 1:
            vals = mean
        names = names if len(names) == 1 else ["loss"]
    return dict(zip(names, vals))
