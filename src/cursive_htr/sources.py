"""Import publisher formats without placing raw data in the repository."""

import hashlib
import json
import shutil
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path
from urllib.request import urlopen

from PIL import Image, ImageOps

from .data import SPLITS, local

# IIIT Hyderabad, IIIT-INDIC-HW-WORDS training previews (CC BY 4.0).
PREVIEWS = [
    (
        "hi",
        "/dataset/media/unzippedImages/IIIT-INDIC-HW-WORDS-Hindi/sample/images/10_194_22.jpg",
        "एक-डेढ़",
        "93b701a08922e280643381a012d83eaaecf399edc346b6234f8c363638177cd4",
    ),
    (
        "hi",
        "/dataset/media/unzippedImages/IIIT-INDIC-HW-WORDS-Hindi/sample/images/10_210_19.jpg",
        "मंत्रीमंडल",
        "2274fe67aef042154a38e6fd65966e4a8f459550626dda14f14bcd55d162eac9",
    ),
    (
        "hi",
        "/dataset/media/unzippedImages/IIIT-INDIC-HW-WORDS-Hindi/sample/images/10_224_20.jpg",
        "मिसिर",
        "fee1c2edc59e535ea600e11a8b4b0002cc6e369a52facc33115f1ece8ce42158",
    ),
    (
        "kn",
        "/dataset/media/unzippedImages/IIIT-INDIC-HW-WORDS-Kannada/sample/images/10389.jpg",
        "ನಾಟಕಕ್ಕೆ",
        "659b9dd63f02bfa74ea7f01c23a0edd934de9e77abe73e71ac60b7e2fed53117",
    ),
    (
        "kn",
        "/dataset/media/unzippedImages/IIIT-INDIC-HW-WORDS-Kannada/sample/images/10948.jpg",
        "ಮಂದಿರಕ್ಕೆ",
        "537fe70bb4c4cb4cee854682afddde84841088d0aa499dd88e5cb930da564ee4",
    ),
    (
        "kn",
        "/dataset/media/unzippedImages/IIIT-INDIC-HW-WORDS-Kannada/sample/images/11715.jpg",
        "ಪ್ರಯೋಗಿಸದೆ",
        "a147a787dbc82c842c30f7a5bed9b4d451b22c9ba41d1b02489300854e0fa072",
    ),
]


def download(url, dest, sha=None):
    dest.parent.mkdir(parents=True, exist_ok=True)

    def verify(path):
        if sha:
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != sha:
                    raise ValueError(f"Checksum mismatch for {dest}")
        elif not zipfile.is_zipfile(path):
            raise ValueError(f"Invalid archive: {dest}")

    if dest.exists():
        verify(dest)
        return
    with tempfile.TemporaryDirectory(dir=dest.parent) as td:
        tmp = Path(td) / dest.name
        with urlopen(url, timeout=90) as response, tmp.open("wb") as out:
            shutil.copyfileobj(response, out)
        verify(tmp)
        tmp.replace(dest)


def record(root, path, source, lang, split, text, writer=None):
    relative = path.relative_to(root).as_posix()
    return dict(
        id=relative,
        image=relative,
        source=source,
        lang=lang,
        split=split,
        text=text,
        writer=writer,
    )


def demo(root, repo):
    base = root / "data/raw/demo"
    base.mkdir(parents=True, exist_ok=True)
    for name, text in [
        ("myimage.jpeg", "I LOVE MACHINE LEARNING"),
        ("kat1.jpeg", "Because be doing"),
    ]:
        path = base / name
        if not path.exists():
            shutil.copyfile(repo / "images" / name, path)
        yield record(root, path, "repository", "en", "demo", text)
    for lang, url, label, sha in PREVIEWS:
        path = base / lang / Path(url).name
        bundled = repo / "examples/iiit" / path.name
        if bundled.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                shutil.copyfile(bundled, path)
        download("https://ilocr.iiit.ac.in" + url, path, sha)
        yield record(root, path, "IIIT-preview", lang, "demo", label)


def labels(lines):
    for line in lines:
        if line.strip():
            name, text = line.split("\t", 1)
            yield name, text


def iiit(root, lang, split, fetch=False):
    family = {
        "hi": "hindi/IIIT-INDIC-HW-WORDS-Devanagari",
        "kn": "kannada/IIIT-INDIC-HW-WORDS-Kannada",
    }[lang]
    if split not in SPLITS:
        raise ValueError(split)
    base = root / "data/raw/iiit" / lang
    gt = base / split / f"{split}_gt.txt"
    archive = base / f"{split}.zip"
    if not gt.is_file():
        if fetch:
            download(
                f"https://ilocr.iiit.ac.in/public/handwritten/phase-0/v0.5/{family}/{split}.zip",
                archive,
            )
        with zipfile.ZipFile(archive) as z:
            matches = [
                n
                for n in z.namelist()
                if Path(n).name == gt.name and "__MACOSX" not in n
            ]
            if len(matches) != 1:
                raise ValueError(f"Expected one {gt.name} in {archive}")
            prefix = Path(matches[0]).parent
            raw = z.read(matches[0])
            for name, _ in labels(raw.decode("utf-8-sig").splitlines()):
                dest = local(gt.parent, name)
                member = z.getinfo((prefix / name).as_posix())
                if member.file_size > 32_000_000 or dest.suffix.lower() not in (
                    ".png",
                    ".jpg",
                    ".jpeg",
                ):
                    raise ValueError(f"Invalid word image: {name}")
                dest.parent.mkdir(parents=True, exist_ok=True)
                if not dest.exists() or dest.stat().st_size != member.file_size:
                    dest.write_bytes(z.read(member))
            gt.write_bytes(raw)
    for name, text in labels(gt.read_text(encoding="utf-8-sig").splitlines()):
        yield record(
            root, local(gt.parent, name), "IIIT-INDIC-HW-WORDS", lang, split, text
        )


def iam(root):
    base = root / "data/raw/iam"
    writers = {
        p[0]: p[1]
        for line in (base / "forms.txt").read_text().splitlines()
        if (p := line.split()) and not line.startswith("#")
    }
    assignments = {}
    for split in SPLITS:
        for line in (base / f"{split}.txt").read_text().splitlines():
            key = line.strip()
            if key:
                if key in assignments:
                    raise ValueError(f"Overlapping IAM split: {key}")
                assignments[key] = split
    found = set()
    for line in (base / "lines.txt").read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        key, status, *_, text = line.split(maxsplit=8)
        group, form, _ = key.split("-")
        form = f"{group}-{form}"
        match = key if key in assignments else form
        if match not in assignments:
            continue
        found.add(match)
        if status == "ok":
            path = base / "lines" / group / form / f"{key}.png"
            yield record(
                root,
                path,
                "IAM",
                "en",
                assignments[match],
                text.replace("|", " "),
                "iam:" + writers[form],
            )
    if found != assignments.keys():
        raise ValueError("Unmatched IAM line/form IDs in split files")


def gnhk(root):
    """Build English line crops from GNHK word quadrilaterals."""
    base = root / "data/raw/gnhk"
    for split in SPLITS:
        for annotation in sorted((base / split).rglob("*.json")):
            stem = annotation.stem.removesuffix(".jpg")
            path = annotation.with_name(stem + ".jpg")
            lines = defaultdict(list)
            for word in json.loads(annotation.read_text(encoding="utf-8")):
                lines[int(word["line_idx"])].append(word)
            with Image.open(path) as original:
                page = ImageOps.exif_transpose(original)
                for idx, words in lines.items():
                    if any(
                        w.get("type", "H") != "H" or w["text"].startswith("%")
                        for w in words
                    ):
                        continue

                    def left(w):
                        return min(w["polygon"][f"x{i}"] for i in range(4))

                    words.sort(key=left)
                    text = " ".join(w["text"] for w in words)
                    xs, ys = (
                        [
                            int(w["polygon"][f"{axis}{i}"])
                            for w in words
                            for i in range(4)
                        ]
                        for axis in "xy"
                    )
                    box = (
                        max(0, min(xs)),
                        max(0, min(ys)),
                        min(page.width, max(xs) + 1),
                        min(page.height, max(ys) + 1),
                    )
                    out = (
                        root
                        / "data/processed/gnhk"
                        / annotation.relative_to(base).parent
                        / f"{stem}-{idx}.png"
                    )
                    out.parent.mkdir(parents=True, exist_ok=True)
                    page.crop(box).save(out)
                    yield record(root, out, "GNHK", "en", split, text)
