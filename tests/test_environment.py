from pathlib import Path

import nbformat
import pytest
import torch

from cursive_htr.check import check
from cursive_htr.runtime import prepare_workspace, select_device


@pytest.mark.parametrize(
    "cuda,mps,expected",
    [(True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")],
)
def test_auto_device(monkeypatch, cuda, mps, expected):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    assert select_device().type == expected
    assert select_device("cpu").type == "cpu"


def test_unavailable_device(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="unavailable"):
        select_device("cuda")


def test_cpu_roundtrip_preserves_workspace(tmp_path):
    root = prepare_workspace(tmp_path / "workspace with spaces")
    existing = root / "checkpoints" / "existing.pt"
    existing.write_bytes(b"existing")
    result = check(root, Path("images/hello_world.png"), "cpu")
    assert result["checkpoint_roundtrip"] == "passed"
    assert result["input_shape"][:2] == [1, 1]
    assert existing.read_bytes() == b"existing"
    assert list(existing.parent.iterdir()) == [existing]
    for name in ("runs", "data/raw", "data/processed"):
        assert (root / name).is_dir()


@pytest.mark.parametrize("notebook_path", sorted(Path("notebooks").glob("*.ipynb")))
def test_colab_notebook(notebook_path):
    notebook = nbformat.read(notebook_path, as_version=4)
    nbformat.validate(notebook)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            compile(cell.source, str(notebook_path), "exec")
            assert not cell.outputs


def test_colab_setup_ignores_partial_environment(tmp_path, monkeypatch):
    import subprocess

    legacy = tmp_path / "venv-m3/bin/python"
    legacy.parent.mkdir(parents=True)
    legacy.write_text("incomplete")
    repo = tmp_path / "cursive-unified"
    repo.mkdir()
    calls = []

    def run(cmd, **kwargs):
        calls.append([str(arg) for arg in cmd])
        output = {
            "origin": "https://github.com/kashyapHebbar/Cursive_HW_recognition.git",
            "--show-current": "codex/unified-htr",
            "HEAD": "abc",
        }.get(cmd[-1], "")
        return subprocess.CompletedProcess(cmd, 0, stdout=output)

    monkeypatch.setattr(subprocess, "run", run)
    notebook = nbformat.read("notebooks/Handwriting.ipynb", 4)
    setup = next(
        c.source
        for c in notebook.cells
        if c.cell_type == "code" and "def git(" in c.source
    )
    scope = {"use_drive": False, "suite": "quick", "training": "off", "checkpoint": ""}
    for _ in range(2):
        exec(compile(setup.replace("/content", str(tmp_path)), "setup", "exec"), scope)
    targets = [cmd[-1] for cmd in calls if cmd[1:3] == ["-m", "virtualenv"]]
    assert len(set(targets)) == 2
    assert all(cmd[1:3] != ["-m", "venv"] and str(legacy) not in cmd for cmd in calls)
    assert legacy.read_text() == "incomplete"
