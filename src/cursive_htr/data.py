"""Portable manifests, image checks and writer-aware splitting."""

import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from PIL import Image

from .metrics import normalize

LANGS = ("en", "hi", "kn")
SPLITS = ("train", "val", "test")


def local(root: Path, name: str) -> Path:
    path = (root / name).resolve()
    if Path(name).is_absolute() or not path.is_relative_to(root.resolve()):
        raise ValueError(f"Unsafe relative path {name}")
    return path


def writer_split(rows, seed=42):
    """Group writers across languages. Explicitly opt in for unsplit collections."""
    writers = {r.get("writer") for r in rows}
    if None in writers or "" in writers or len(writers) < 3:
        raise ValueError("At least three known writers required")
    order = sorted(writers)
    random.Random(seed).shuffle(order)
    size = max(1, round(len(order) * 0.1))
    assignment = {
        w: "test" if i < size else "val" if i < 2 * size else "train"
        for i, w in enumerate(order)
    }
    return [dict(row, split=assignment[row["writer"]]) for row in rows]


def validate(root, records):
    rows = []
    writers, images, ids = {}, {}, set()
    for item in records:
        row = dict(item)
        key = row["id"]
        if not key or key in ids:
            raise ValueError(f"Missing or duplicate ID: {key}")
        ids.add(key)
        if row["lang"] not in LANGS or row["split"] not in (*SPLITS, "demo"):
            raise ValueError(f"Invalid language or split for {key}")
        row["text"] = normalize(row["text"])
        if not row["text"]:
            raise ValueError(f"Blank label for {key}")
        path = local(root, row["image"])
        with Image.open(path) as im:
            im.load()
            row["width"], row["height"] = im.size
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        previous, split = images.setdefault(digest, (key, row["split"]))
        if split != row["split"]:
            raise ValueError(f"Duplicate image across splits: {key} and {previous}")
        if previous != key:
            row["duplicate_of"] = previous
        row["sha256"] = digest
        if row.get("writer"):
            if writers.setdefault(row["writer"], row["split"]) != row["split"]:
                raise ValueError(f"Writer leakage: {row['writer']}")
        rows.append(row)
    if not rows:
        raise ValueError(
            "No labeled images found. Check the source directory and split files."
        )
    return rows


def summary(rows):
    return {
        lang: dict(Counter(r["split"] for r in rows if r["lang"] == lang))
        for lang in LANGS
        if any(r["lang"] == lang for r in rows)
    }


def save_manifest(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    contents = "".join(
        json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows
    )
    tmp = path.with_suffix(".jsonl.tmp")
    tmp.write_text(contents, encoding="utf-8")
    tmp.replace(path)


def load_manifest(path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
