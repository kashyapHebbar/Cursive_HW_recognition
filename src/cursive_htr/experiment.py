"""Run notebook 02 in a fresh process with its own dependencies."""

import json
import sys
from pathlib import Path

import torch
from PIL import Image

from .benchmark import ALL, DEFAULT, benchmark
from .data import load_manifest, local, validate
from .pilot import pilot
from .pipeline import prepare
from .sources import record


def inputs(settings, root, repo):
    mode = settings["mode"]
    if mode == "pilot":
        return pilot(root, repo)
    if mode == "manifest":
        manifest = load_manifest(local(root, settings["manifest"]))
        subset = [row for row in manifest if row["split"] == settings["split"]]
        return validate(root, subset)
    if mode == "upload":
        return [
            dict(
                id=p.name,
                image=p.name,
                lang=settings["upload_language"],
                split="upload",
                source="upload",
            )
            for p in sorted(root.glob("sample-*"))
        ]
    if mode != "preview":
        raise ValueError(f"Unknown mode {mode}")
    rows, _ = prepare(root, repo, ["demo"])
    # Fixed crops only for this known two-line repository photograph.
    page = next(r for r in rows if r["image"].endswith("/kat1.jpeg"))
    rows.remove(page)
    with Image.open(root / page["image"]) as im:
        for i, (y1, y2, label) in enumerate(
            [(0, 155, "Because"), (155, im.height, "be doing")]
        ):
            dest = root / f"data/processed/kat1-{i}.png"
            im.crop((0, y1, im.width, y2)).save(dest)
            rows.append(record(root, dest, "repository", "en", "demo", label))
    return validate(root, rows)


def main():
    settings = json.loads(Path(sys.argv[1]).read_text())
    root = Path(settings["root"]).resolve()
    rows = inputs(settings, root, Path.cwd())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(
        "PyTorch",
        torch.__version__,
        device,
        torch.cuda.get_device_name() if device == "cuda" else "",
    )
    report = benchmark(
        rows,
        root,
        Path(settings["output"]),
        models=ALL if settings["full_suite"] else DEFAULT,
        limit=settings["limit"],
        device=device,
        commit=settings["commit"],
    )
    print("Completed", len(report["results"]), "Failed", len(report["failures"]))


if __name__ == "__main__":
    main()
