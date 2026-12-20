"""Prepare a manifest or score predictions against one split."""

import argparse
import json
import os
from pathlib import Path

from . import sources
from .data import SPLITS, load_manifest, save_manifest, summary, validate
from .metrics import evaluate

SOURCES = ("demo", "iam", "gnhk", "iiit-hi", "iiit-kn", "custom")


def prepare(root, repo, selected, splits=("val",), fetch=False):
    if (
        not selected
        or len(set(selected)) != len(selected)
        or not set(selected) <= set(SOURCES)
    ):
        raise ValueError(f"Select unique sources from {SOURCES}")
    if "demo" in selected and len(selected) > 1:
        raise ValueError("Keep preview data separate from real splits")
    if not splits or not set(splits) <= set(SPLITS):
        raise ValueError(f"Choose from {SPLITS}")

    def records():
        for name in selected:
            if name == "demo":
                yield from sources.demo(root, repo)
            elif name.startswith("iiit-"):
                for split in splits:
                    yield from sources.iiit(root, name[-2:], split, fetch)
            else:
                if name == "custom":
                    items = load_manifest(root / "data/raw/custom.jsonl")
                else:
                    items = {"iam": sources.iam, "gnhk": sources.gnhk}[name](root)
                found = False
                for item in items:
                    if item["split"] not in SPLITS:
                        raise ValueError(f"Invalid split for {item['id']}")
                    if item["split"] in splits:
                        found = True
                        yield item
                if not found:
                    raise ValueError(f"No {name} records for {splits}")

    rows = validate(root, records())
    tag = "demo" if "demo" in selected else "_".join([*selected, *splits])
    path = root / "data/processed" / f"{tag}.jsonl"
    save_manifest(path, rows)
    return rows, path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="action", required=True)
    build = cmd.add_parser("prepare")
    build.add_argument("--root", type=Path, default=os.getenv("HTR_ROOT", "."))
    build.add_argument("--sources", nargs="+", choices=SOURCES, default=["demo"])
    build.add_argument("--splits", nargs="+", choices=SPLITS, default=["val"])
    build.add_argument(
        "--fetch", action="store_true", help="Download missing IIIT ZIPs"
    )
    score = cmd.add_parser("score")
    score.add_argument("manifest", type=Path)
    score.add_argument(
        "predictions", type=Path, help="JSON object mapping IDs to strings"
    )
    score.add_argument("--split", choices=(*SPLITS, "demo"), required=True)
    args = parser.parse_args()
    if args.action == "prepare":
        rows, path = prepare(
            args.root.resolve(), Path.cwd(), args.sources, args.splits, args.fetch
        )
        print(path)
        print(json.dumps(summary(rows), indent=2))
    else:
        rows = [r for r in load_manifest(args.manifest) if r["split"] == args.split]
        preds = json.loads(args.predictions.read_text(encoding="utf-8"))
        print(json.dumps(evaluate(rows, preds), indent=2))


if __name__ == "__main__":
    main()
