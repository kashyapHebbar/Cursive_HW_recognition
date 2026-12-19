"""Runtime settings shared by the command line and notebooks."""

from pathlib import Path

import torch


def select_device(requested: str = "auto") -> torch.device:
    available = {
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
        "cpu": True,
    }
    if requested == "auto":
        requested = next(name for name, ready in available.items() if ready)
    if not available.get(requested):
        raise RuntimeError(f"Device {requested!r} unavailable. Try --device cpu.")
    return torch.device(requested)


def prepare_workspace(root: Path) -> Path:
    root = root.expanduser().resolve()
    for folder in ("data/raw", "data/processed", "runs", "checkpoints"):
        (root / folder).mkdir(parents=True, exist_ok=True)
    return root
