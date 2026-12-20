"""Separate stage entry points so a failed download never hides earlier work."""

import json
import sys
import traceback
from pathlib import Path

import torch

from .benchmark import ALL, DEFAULT, benchmark
from .check import check
from .data import load_manifest, local, save_manifest, summary
from .experiment import inputs
from .pages import read_document
from .pipeline import prepare
from .recognizers import trocr
from .training import load_ctc, train


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def prepare_selection(config, workspace, repo, run):
    mode = config["mode"]
    root = workspace if mode == "manifest" else Path(config["scratch"]) / mode
    if mode == "upload":
        root = run / "uploads"
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    try:
        rows = inputs({**config, "mode": mode}, root, repo)
    except Exception:
        if mode != "pilot" or not config.get("fallback"):
            raise
        traceback.print_exc()
        print(
            "PILOT UNAVAILABLE. Running the nine-example preview only. This is not a pilot score.",
            flush=True,
        )
        mode = "preview"
        root = (Path(config["scratch"]) / mode).resolve()
        rows = inputs(dict(config, mode=mode), root, repo)
    if not rows:
        raise ValueError("No images in the chosen split or upload")
    save_manifest(run / "inputs.jsonl", rows)
    selection = dict(root=str(root), mode=mode, counts=summary(rows))
    save(run / "selection.json", selection)
    print(selection)


def stage(action, config, repo):
    run = Path(config["run"])
    workspace = Path(config["workspace"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if action == "environment":
        report = check(workspace, repo / "images/hello_world.png", device)
        report["commit"] = config["commit"]
        save(run / "environment.json", report)
        print(json.dumps(report, indent=2))
    elif action == "prepare":
        if config["sources"]:
            print("Preparing", config["sources"], flush=True)
            _, path = prepare(
                workspace, repo, config["sources"], config["splits"], config["fetch"]
            )
            print("Dataset manifest", path)
            if config["mode"] == "manifest":
                config["manifest"] = str(path.relative_to(workspace))
        prepare_selection(config, workspace, repo, run)
    elif action == "benchmark":
        selection = json.loads((run / "selection.json").read_text())
        rows = load_manifest(run / "inputs.jsonl")
        suite = {"quick": ("onnx",), "standard": DEFAULT, "full": ALL}[config["suite"]]
        print("Running", selection["mode"], suite, flush=True)
        report = benchmark(
            rows,
            Path(selection["root"]),
            run,
            models=suite,
            limit=config["limit"],
            device=device,
            commit=config["commit"],
        )
        print("Completed", len(report["results"]), "Failed", report["failures"])
    elif action == "train":
        name = config["training"]
        output = local(workspace / "checkpoints", config["experiment"]) / name
        history = train(
            workspace,
            local(workspace, config["training_manifest"]),
            output,
            name,
            config["epochs"],
            config["batch_size"],
            device,
            config["resume"],
        )
        save(run / "history.json", history)
        print("Checkpoints", output)
    elif action == "pages":
        source = run / "pages"
        files = (
            sorted(source.glob("input-*"))
            if config["own_pages"]
            else [repo / "images/kat1.jpeg"]
        )
        if not files:
            raise ValueError("Choose one or more image or PDF files")
        reader = None
        if config["checkpoint"]:
            path = local(workspace / "checkpoints", config["checkpoint"])
            reader = (
                load_ctc(path, device)
                if path.is_file()
                else trocr("small", device, path)
            )
        for i, file in enumerate(files):
            result = read_document(
                file.read_bytes(), config["language"], config["layout"], reader
            )
            save(run / f"document-{i}.json", result)
            (run / f"document-{i}.txt").write_text(result["text"], encoding="utf-8")
            print("Document", i + 1, result["text"], sep="\n")
    elif action == "check":
        from fastapi.testclient import TestClient

        from .api import app

        with TestClient(app) as client:
            for url in ["/", "/health", "/openapi.json"]:
                response = client.get(url)
                response.raise_for_status()
                print(url, response.status_code)
            print(client.get("/health").json())
    else:
        raise ValueError(action)


if __name__ == "__main__":
    stage(sys.argv[1], json.loads(Path(sys.argv[2]).read_text()), Path.cwd())
