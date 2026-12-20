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
