import json
from io import BytesIO
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from cursive_htr import pages, workflow
from cursive_htr.api import app
from cursive_htr.data import save_manifest
from cursive_htr.training import load_ctc, split_data, train


def page(fmt="PNG"):
    im = Image.new("RGB", (300, 155), "white")
    draw = ImageDraw.Draw(im)
    for y in (23, 105):
        draw.text((18, y), "hello", font_size=30, fill="black")
    out = BytesIO()
    im.save(out, format=fmt)
    return out.getvalue()


def fake_engine(lang):
    return lambda im: (lang, 0.9 if lang == "kn" else 0.45)


def test_routing_and_layout(monkeypatch):
    monkeypatch.setattr(pages, "engine", fake_engine)
    result = pages.read_document(page(), "auto")
    assert result["text"] == "kn\nkn"
    assert result["pages"][0]["lines"][0]["box"][1] < 60
    assert pages.read_document(page("PDF"), "hi", "line")["text"] == "hi"
    assert pages.line_boxes(Image.new("L", (150, 150), 255)) == []
    with pytest.raises(ValueError):
        pages.read_document(b"invalid")


def test_api_and_exports(monkeypatch):
    monkeypatch.setattr(pages, "engine", fake_engine)
    with TestClient(app) as client:
        assert "Inkline" in client.get("/").text
        for asset in ("app.js", "app.css", "credits.txt", "en.jpg", "hi.jpg", "kn.jpg"):
            assert client.get("/assets/" + asset).status_code == 200
        assert client.get("/assets/unknown").status_code == 404
        result = client.post("/recognize?lang=kn", files={"file": ("note.png", page())})
        assert result.json()["text"] == "kn\nkn"
        assert (
            client.post("/recognize", files={"file": ("x", b"bad")}).status_code == 422
        )
        assert client.post("/docx", json={"text": "ಕನ್ನಡ हिन्दी"}).content.startswith(
            b"PK"
        )
        assert client.get("/health").json()["requests"] >= 2


@pytest.mark.parametrize("kind", ["crnn", "hybrid"])
def test_training_resume_and_reload(tmp_path, kind):
    import torch

    torch.set_num_threads(1)
    rows = []
    for i, text in enumerate(["ಕ", "क", "a", "aa"]):
        path = tmp_path / f"{i}.png"
        Image.new("L", (70, 48), 130 + i).save(path)
        rows.append(
            dict(
                id=str(i),
                image=path.name,
                text=text,
                split="val" if i == 3 else "train",
                lang=["kn", "hi", "en", "en"][i],
            )
        )
    manifest = tmp_path / "rows.jsonl"
    save_manifest(manifest, rows)
    output = tmp_path / kind
    train(tmp_path, manifest, output, kind, 1)
    assert len(train(tmp_path, manifest, output, kind, 2, resume=True)) == 2
    assert isinstance(load_ctc(output / "best.pt")(Image.new("RGB", (60, 40))), str)
    save_manifest(manifest, rows[:2])
    with pytest.raises(ValueError, match="train and val"):
        split_data(tmp_path, manifest)


def test_pilot_failure_visible_and_separate(monkeypatch, tmp_path, capsys):
    real = workflow.inputs

    def offline(config, root, repo):
        if config["mode"] == "pilot":
            raise OSError("publisher unavailable")
        return real(config, root, repo)

    monkeypatch.setattr(workflow, "inputs", offline)
    config = dict(mode="pilot", scratch=str(tmp_path), fallback=True)
    workflow.prepare_selection(config, tmp_path, Path.cwd(), tmp_path)
    assert "publisher unavailable" in capsys.readouterr().err
    report = json.loads((tmp_path / "selection.json").read_text())
    assert report["mode"] == "preview" and len(report["counts"]) == 3
    with pytest.raises(OSError):
        workflow.prepare_selection(
            dict(config, fallback=False), tmp_path, Path.cwd(), tmp_path
        )


def test_single_notebook_shows_worker_error(tmp_path, capsys):
    import os
    import subprocess
    import sys

    import nbformat

    notebooks = list(Path("notebooks").glob("*.ipynb"))
    assert len(notebooks) == 1
    cell = next(
        c.source
        for c in nbformat.read(notebooks[0], 4).cells
        if "def run_stage" in c.source
    )
    context = dict(
        out=tmp_path,
        repo=Path.cwd(),
        python=sys.executable,
        config=tmp_path / "missing.json",
        env=os.environ,
        subprocess=subprocess,
    )
    exec(cell[cell.index("def run_stage") : cell.index("def upload_to")], context)
    with pytest.raises(RuntimeError, match="exited"):
        context["run_stage"]("prepare")
    assert "FileNotFoundError" in capsys.readouterr().out
    assert "missing.json" in (tmp_path / "prepare.log").read_text()
