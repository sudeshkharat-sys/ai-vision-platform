"""Settings that keep the GPU fed with pictures during training.

The GPU is fast, but if the CPU is slow at reading and shrinking pictures the GPU
sits idle (low GPU-Util in nvidia-smi). Two things help:

1. cache  - OFF by default (it crashed the worker on Windows). TRAIN_CACHE=ram turns it on.
2. workers - extra loader processes. Default 0 on Windows (they crashed there
            before: "access violation"). Turn on to test with TRAIN_WORKERS=2.

Environment variables (optional):
    TRAIN_WORKERS=2          loader processes (0 = off)
    TRAIN_CACHE=ram|disk|0   force a cache type, or 0 to turn the cache off
"""
import os
import sys


def gpu_status():
    """One readable line: which device training will use, and if it is the CPU, why."""
    try:
        import torch
        if torch.cuda.is_available():
            return f"GPU: {torch.cuda.get_device_name(0)} (torch {torch.__version__}, CUDA {torch.version.cuda}) - training will use the GPU"
        if torch.version.cuda is None:
            why = "this torch is a CPU-only build (no CUDA files were bundled)"
        else:
            why = "torch has CUDA files but cannot reach the GPU (driver, busy GPU or CUDA_VISIBLE_DEVICES?)"
        return f"NO GPU in this process: torch {torch.__version__}, torch.version.cuda={torch.version.cuda}. {why}. Training will run on the CPU (slow)."
    except Exception as e:
        return f"GPU check failed: {type(e).__name__}: {e}. Training will run on the CPU (slow)."


def gpu_batch_fraction():
    """Share of GPU memory that automatic batch sizing may use.

    It was 90%. On a Windows PC the desktop (Chrome, Teams...) already holds ~3 GB of the
    GPU, so 90% fills the card and Windows starts paging GPU memory to RAM: iterations then
    take 10 to 70 seconds and GPU-Util falls to near 0. 65% leaves room. Set
    AIV_BATCH_FRACTION (for example 0.8) to change it."""
    try:
        value = float(os.environ.get("AIV_BATCH_FRACTION", "0.65"))
    except ValueError:
        value = 0.65
    return min(0.95, max(0.3, value))


def pick_device():
    """Device for training: 0 (the GPU) or "cpu".

    The exe sets AIV_REQUIRE_GPU=1 unless the user chose CPU-only at start-up. With
    it, a missing GPU is a clear error and not a silent (very slow) CPU run.
    Without it (Docker, local dev) a missing GPU simply means CPU."""
    try:
        import torch
        if torch.cuda.is_available():
            return 0
    except Exception:
        pass
    if os.environ.get("AIV_REQUIRE_GPU") == "1":
        raise RuntimeError(
            "No GPU available for training. " + gpu_status() +
            " Fix the GPU, or restart the exe and choose option 2 (CPU only) at start-up.")
    return "cpu"


def loader_options(n_images, imgsz, log=print):
    """Return (workers, cache) to pass to model.train()."""
    default_workers = 0 if sys.platform == "win32" else min(2, os.cpu_count() or 1)
    try:
        workers = int(os.environ.get("TRAIN_WORKERS", default_workers))
    except ValueError:
        workers = default_workers

    forced = os.environ.get("TRAIN_CACHE", "").strip().lower()
    if forced in ("0", "false", "none", "off"):
        cache = False
    elif forced in ("ram", "disk"):
        cache = forced
    else:
        # No automatic cache: ultralytics fills it with threads that call cv2.imread, and on
        # Windows that crashed the whole worker ("access violation", 12 Dec). Opt in with TRAIN_CACHE=ram.
        cache = False
    log(gpu_status())
    log(f"Data loading: workers={workers}, cache={cache or 'off'} "
        f"(set TRAIN_WORKERS / TRAIN_CACHE to change)")
    return workers, cache
