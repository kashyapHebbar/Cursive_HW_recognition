"""Exercise image loading, accelerator, gradients and checkpoint storage."""

import argparse
import json
import os
import platform
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn

from cursive_htr.runtime import prepare_workspace, select_device


def check(root: Path, image: Path, device: str = "auto") -> dict:
    target = select_device(device)
    with Image.open(image) as source:
        gray = ImageOps.exif_transpose(source).convert("L")
        gray.thumbnail((512, 128))
        pixels = np.array(gray, dtype=np.float32) / 255
    workspace = prepare_workspace(root)
    batch = torch.from_numpy(pixels)[None, None].to(target)
    # Tiny disposable layer. No original model or training data is required.
    layer = nn.Conv2d(1, 2, 3, padding=1).to(target)
    optimizer = torch.optim.SGD(layer.parameters(), lr=0.01)
    loss = layer(batch).square().mean()
    loss.backward()
    optimizer.step()
    if not torch.isfinite(loss).item():
        raise RuntimeError("Non-finite smoke test loss")
    with TemporaryDirectory(dir=workspace / "checkpoints") as tmp:
        checkpoint = Path(tmp) / "check.pt"
        torch.save(layer.state_dict(), checkpoint)
        restored = torch.load(checkpoint, map_location="cpu", weights_only=True)
        for key, value in layer.state_dict().items():
            torch.testing.assert_close(restored[key], value.cpu(), rtol=0, atol=0)
    return {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "device": target.type,
        "cuda_gpu": torch.cuda.get_device_name() if target.type == "cuda" else None,
        "workspace": str(workspace),
        "input_shape": list(batch.shape),
        "training_step": "passed",
        "checkpoint_roundtrip": "passed",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=os.getenv("HTR_ROOT", "."))
    parser.add_argument("--image", type=Path, default=Path("images/hello_world.png"))
    parser.add_argument(
        "--device", choices=("auto", "cpu", "mps", "cuda"), default="auto"
    )
    args = parser.parse_args()
    print(json.dumps(check(args.root, args.image, args.device), indent=2))


if __name__ == "__main__":
    main()
