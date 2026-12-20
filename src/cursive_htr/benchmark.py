"""Batch-one recognizer comparison over identical inputs within each language."""

import gc
import hashlib
import json
import statistics
import time
from pathlib import Path

from PIL import Image, ImageOps

from . import recognizers as engines
from .data import local
from .metrics import evaluate

DEFAULT = ("tesseract", "onnx", "small", "base")
ALL = (*DEFAULT, "large", "convtext")


def sample(rows, lang, limit, seed=42):
    eligible = [r for r in rows if r["lang"] == lang and not r.get("duplicate_of")]
    if len({r["split"] for r in eligible}) > 1:
        raise ValueError("Use exactly one split per language")
    if limit < 1:
        raise ValueError("Positive sample limit required")

    def order(row):
        return hashlib.sha256(f"{seed}/{row['id']}".encode()).digest()

    return sorted(eligible, key=order)[:limit]


def image(root, row):
    with Image.open(local(root, row["image"])) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def measure(rows, root, predict, cuda=False):
    if cuda:
        import torch
    predict(image(root, rows[0]))
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    predictions = {}
    times = []
    for row in rows:
        im = image(root, row)
        start = time.perf_counter()
        predictions[row["id"]] = predict(im)
        if cuda:
            torch.cuda.synchronize()
        times.append(1000 * (time.perf_counter() - start))
    result = {
        "median_ms": round(statistics.median(times), 2),
        "peak_cuda_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1)
        if cuda
        else None,
        "predictions": predictions,
    }
    if all("text" in r for r in rows):
        result.update(evaluate(rows, predictions)["overall"])
    return result


def run_one(name, lang, rows, root, cache, device):
    backend = "cpu"
    if name in engines.TROCR:
        model = f"microsoft/trocr-{name}-handwritten"
        revision = engines.TROCR[name]
        backend = device
        predict = engines.trocr(name, backend)
    elif name == "convtext":
        model, revision = "DAIR-Group/HTR-ConvText", engines.CONV_REV
        backend = device
        predict = engines.convtext(device)
    elif name == "onnx":
        model, revision = engines.ONNX[lang]
        predict = engines.onnx(lang)
    elif name == "tesseract":
        model, revision = "tessdata_best/" + engines.CODES[lang], engines.TESS
        predict = engines.tesseract(lang, cache)
    else:
        raise ValueError(name)
    return dict(
        model=model,
        revision=revision,
        device=backend,
        **measure(rows, root, predict, backend == "cuda"),
    )


def benchmark(
    rows,
    root,
    output,
    *,
    models=DEFAULT,
    limit=12,
    device="cpu",
    cache=Path(".cache"),
    commit=None,
):
    if not rows or not models or not set(models) <= set(ALL):
        raise ValueError("Check rows and model names")
    output.mkdir(parents=True, exist_ok=True)
    report = {"commit": commit, "inputs": {}, "results": [], "failures": []}
    for lang in sorted({r["lang"] for r in rows}):
        subset = sample(rows, lang, limit)
        if not subset:
            raise ValueError(f"No unique images for {lang}")
        report["inputs"][lang] = [
            {k: r.get(k) for k in ("id", "image", "source", "split", "sha256", "text")}
            for r in subset
        ]
        for name in models:
            if lang != "en" and name not in ("tesseract", "onnx"):
                continue
            print(f"{lang} · {name} · {len(subset)} samples", flush=True)
            try:
                result = run_one(name, lang, subset, root, cache, device)
                report["results"].append(dict(lang=lang, name=name, **result))
                print(f"  median {result['median_ms']} ms", flush=True)
            except Exception as exc:
                print("FAILED", type(exc).__name__, str(exc)[:300])
                report["failures"].append(
                    dict(lang=lang, name=name, error=type(exc).__name__)
                )
            finally:
                gc.collect()
                if device == "cuda":
                    import torch

                    torch.cuda.empty_cache()
            temp = output / "results.tmp"
            temp.write_text(
                json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            temp.replace(output / "results.json")
    if not report["results"]:
        raise RuntimeError(
            "No model completed. Check model selection and download errors."
        )
    return report
