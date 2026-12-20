"""Variable-width line/word batches. Right padding is white."""

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageOps
from torch.utils.data import Dataset

from .data import local


class Handwriting(Dataset):
    def __init__(self, root, rows, *, height=64, augment=False):
        if augment and any(r["split"] != "train" for r in rows):
            raise ValueError("Augmentation is training-only")
        self.root, self.rows, self.height, self.augment = root, rows, height, augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(local(self.root, row["image"])) as src:
            im = ImageOps.exif_transpose(src).convert("L")
        width = max(1, round(im.width * self.height / im.height))
        im = im.resize((width, self.height), Image.Resampling.LANCZOS)
        if self.augment:
            im = ImageEnhance.Contrast(im).enhance(0.8 + 0.4 * torch.rand(()).item())
        return row, torch.from_numpy(np.array(im, dtype=np.float32) / 255).unsqueeze(0)


def collate(samples):
    rows, images = zip(*samples, strict=True)
    widths = torch.tensor([x.shape[-1] for x in images])
    batch = torch.ones((len(rows), 1, images[0].shape[1], int(widths.max())))
    for i, image in enumerate(images):
        batch[i, :, :, : image.shape[-1]] = image
    return {"images": batch, "widths": widths, "rows": rows}
