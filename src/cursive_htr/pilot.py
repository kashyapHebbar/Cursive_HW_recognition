"""Fetch the held-out examples used in the M3 comparison into a separate workspace."""

import hashlib
import json
import tempfile
import time
import zipfile
import zlib
from pathlib import Path

import requests

from .data import load_manifest, local, save_manifest, validate
from .sources import gnhk, labels, record

GNHK_URL = "https://huggingface.co/datasets/staghado/GNHK-Dataset/resolve/eaa67d396fd29b8b04e38d630da79f67db11b212/GNHK-dataset.zip"
GNHK_SHA = "d34316ad92bbf455ef5c7cc8bf3c6c10360523bfbac5f14ad34df27083e4bbcf"
INDIC = {
    "hi": ("hindi/IIIT-INDIC-HW-WORDS-Devanagari", 255308165),
    "kn": ("kannada/IIIT-INDIC-HW-WORDS-Kannada", 685536245),
}


def span(url, start, end, out):
    for attempt in range(3):
        try:
            out.seek(start)
            return _span(url, start, end, out)
        except (requests.RequestException, OSError):
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def _span(url, start, end, out):
    """HTTP range [start,end). Refuse an unexpected full-archive download."""
    with requests.get(
        url,
        headers={"Range": f"bytes={start}-{end - 1}", "Accept-Encoding": "identity"},
        stream=True,
        timeout=90,
    ) as response:
        response.raise_for_status()
        if response.status_code != 206 or not response.headers.get(
            "Content-Range", ""
        ).startswith(f"bytes {start}-{end - 1}/"):
            raise OSError(
                "Server did not provide the requested range. Try preview or a local manifest."
            )
        for chunk in response.iter_content(1024 * 256):
            out.write(chunk)
        if out.tell() != end:
            raise OSError("Incomplete archive range")


def english(root, selected, tmp):
    # The first member in this pinned outer archive is test_data.zip.
    part = tmp / "test.part"
    with part.open("wb") as stream:
        span(GNHK_URL, 0, 286039446, stream)
    with part.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != GNHK_SHA:
            raise ValueError("Unexpected GNHK archive")
        source.seek(65)
        decoder = zlib.decompressobj(-15)
        with (tmp / "test.zip").open("wb") as inner:
            while chunk := source.read(1024 * 1024):
                inner.write(decoder.decompress(chunk))
    pages = {Path(name).stem.rsplit("-", 1)[0] for name in selected}
    with zipfile.ZipFile(tmp / "test.zip") as archive:
        for page in sorted(pages):
            for suffix in (".jpg", ".json"):
                target = local(root, "data/raw/gnhk/test/" + page + suffix)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(archive.read("test/" + target.name))
    return [r for r in gnhk(root) if r["id"] in selected]


def indic(root, lang, selected, tmp):
    family, size = INDIC[lang]
    url = f"https://ilocr.iiit.ac.in/public/handwritten/phase-0/v0.5/{family}/val.zip"
    # Sparse temporary file on the runtime disk. Read the central directory,
    # label file and selected members only. ZipFile checks each member's CRC.
    rows = []
    with (tmp / f"{lang}.zip").open("w+b") as file:
        file.seek(size - 2500000)
        span(url, file.tell(), size, file)
        with zipfile.ZipFile(file) as z:

            def read(name):
                item = z.getinfo(name)
                start = item.header_offset
                if start < size - 2500000:
                    file.seek(start)
                    span(url, start, min(size, start + item.compress_size + 512), file)
                return z.read(item)

            texts = dict(
                labels(read("val/val_gt.txt").decode("utf-8-sig").splitlines())
            )
            for name, digest in selected.items():
                target = local(root, name)
                relative = target.relative_to(
                    root / f"data/raw/iiit/{lang}/val"
                ).as_posix()
                if (
                    not target.exists()
                    or hashlib.sha256(target.read_bytes()).hexdigest() != digest
                ):
                    data = read("val/" + relative)
                    if hashlib.sha256(data).hexdigest() != digest:
                        raise ValueError(f"Unexpected image {name}")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(data)
                rows.append(
                    record(
                        root,
                        target,
                        "IIIT-INDIC-HW-WORDS",
                        lang,
                        "val",
                        texts[relative],
                    )
                )
    return rows


def pilot(root, repo):
    index = json.loads((repo / "benchmarks/pilot.json").read_text())
    rows = []
    for lang, selected in index.items():
        print("Preparing", lang, len(selected), flush=True)
        manifest = root / f"data/processed/pilot-{lang}.jsonl"
        if manifest.exists():
            group = load_manifest(manifest)
        else:
            with tempfile.TemporaryDirectory() as directory:
                tmp = Path(directory)
                group = (
                    english(root, selected, tmp)
                    if lang == "en"
                    else indic(root, lang, selected, tmp)
                )
        if {r["id"] for r in group} != set(selected):
            raise ValueError(f"Incomplete {lang} sample")
        checked = validate(root, group)
        if lang != "en" and any(selected[r["id"]] != r["sha256"] for r in checked):
            raise ValueError(f"Unexpected {lang} file. Check pilot cache.")
        save_manifest(manifest, checked)
        rows.extend(checked)
    return rows
