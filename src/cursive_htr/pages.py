"""Single-column document reading with explicit or per-line language selection."""

import math
from functools import lru_cache
from io import BytesIO

import numpy as np
from PIL import Image, ImageFilter, ImageOps, UnidentifiedImageError

from .recognizers import onnx

LANGUAGES = ("en", "hi", "kn")
MAX_BYTES = 15 * 1024 * 1024


def documents(data):
    if len(data) > MAX_BYTES:
        raise ValueError("Maximum upload size is 15 MiB")
    if data.startswith(b"%PDF"):
        import pypdfium2 as pdf

        try:
            with pdf.PdfDocument(data) as doc:
                if not 1 <= len(doc) <= 10:
                    raise ValueError("Use a PDF with 1–10 pages")
                for page in doc:
                    try:
                        w, h = page.get_size()
                        if not all(math.isfinite(x) and x > 0 for x in (w, h)):
                            raise ValueError("Invalid PDF page geometry")
                        bitmap = page.render(scale=min(2.5, 2600 / max(w, h)))
                        try:
                            yield bitmap.to_pil().convert("RGB")
                        finally:
                            bitmap.close()
                    finally:
                        page.close()
        except pdf.PdfiumError as error:
            raise ValueError("Unreadable or protected PDF") from error
    else:
        try:
            with Image.open(BytesIO(data), formats=["JPEG", "PNG", "WEBP"]) as im:
                if im.width * im.height > 24_000_000 or max(im.size) > 12000:
                    raise ValueError(
                        "Image too large. Resize below 24 megapixels and 12000 pixels per edge."
                    )
                yield ImageOps.exif_transpose(im).convert("RGB")
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
            raise ValueError("Use a readable JPG, PNG, WebP or PDF") from error


def line_boxes(page):
    """Find horizontal ink bands. Coordinates are left, top, right, bottom."""
    gray = page.convert("L")
    gray.thumbnail((1600, 2200))
    w, h = gray.size
    values = np.asarray(gray, dtype=np.float32)
    background = np.asarray(
        gray.filter(ImageFilter.BoxBlur(max(5, w // 40))), dtype=np.float32
    )
    ink = (background - values > 24) & (values < 200)
    density = ink.mean(1)
    active = np.flatnonzero((density > 0.004) & (density < 0.85))
    if not active.size:
        return []
    groups = np.split(active, np.flatnonzero(np.diff(active) > max(3, w // 120)) + 1)
    boxes = []
    for ys in groups:
        if len(ys) < max(3, w // 240):
            continue
        cols = np.flatnonzero(ink[ys].sum(0) >= 2)
        if len(cols) < 4:
            continue
        pad = max(2, int((ys[-1] - ys[0]) * 0.12))
        x0, x1 = max(0, cols[0] - pad), min(w, cols[-1] + 1 + pad)
        y0, y1 = max(0, ys[0] - pad), min(h, ys[-1] + 1 + pad)
        boxes.append(
            [
                int(x0 * page.width / w),
                int(y0 * page.height / h),
                int(x1 * page.width / w),
                int(y1 * page.height / h),
            ]
        )
    return boxes


@lru_cache(maxsize=3)
def engine(lang):
    return onnx(lang, with_score=True)


def read_document(data, lang="en", layout="page", predictor=None):
    if lang not in (*LANGUAGES, "auto") or layout not in ("page", "line"):
        raise ValueError("Invalid language or layout")
    pages = []
    for number, page in enumerate(documents(data), 1):
        boxes = line_boxes(page) if layout == "page" else [[0, 0, *page.size]]
        if len(boxes) > 100:
            raise ValueError(
                "Over 100 lines detected. Crop the page or reduce background noise."
            )
        lines = []
        for box in boxes:
            crop = page.crop(box)
            if predictor:
                text, score, selected = predictor(crop), None, lang
            else:
                candidates = LANGUAGES if lang == "auto" else [lang]
                text, score, selected = max(
                    ((*engine(code)(crop), code) for code in candidates),
                    key=lambda item: item[1],
                )
            lines.append(dict(box=box, text=text, lang=selected, score=score))
        pages.append(
            dict(page=number, width=page.width, height=page.height, lines=lines)
        )
    return {
        "pages": pages,
        "text": "\n\n".join(
            "\n".join(line["text"] for line in page["lines"]) for page in pages
        ),
    }
