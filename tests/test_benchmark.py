import json
from pathlib import Path

import pytest
from PIL import Image

pytest.importorskip("huggingface_hub")
from cursive_htr import benchmark as bench
from cursive_htr.recognizers import decode
from cursive_htr.sources import gnhk


def test_ctc_blank_and_repeat():
    assert decode([0, 1, 1, 0, 1, 2, 2, 0], ["क", "ि"]) == "ककि"


def test_sample_is_order_independent_and_split_safe():
    rows = [dict(id=str(j), lang="kn", split="val") for j in range(12)]
    assert bench.sample(rows, "kn", 5) == bench.sample(rows[::-1], "kn", 5)
    with pytest.raises(ValueError, match="split"):
        bench.sample(rows + [dict(rows[0], split="test")], "kn", 2)


def test_paired_evaluation_and_missing_engine(tmp_path, monkeypatch):
    Image.new("RGB", (24, 10)).save(tmp_path / "one.png")
    rows = [dict(id="x", lang="hi", text="क", split="val", image="one.png")]
    calls = []

    def load(lang):
        def predict(image):
            calls.append(image.size)
            return "क"

        return predict

    def missing(lang, cache):
        raise OSError("unavailable")

    monkeypatch.setattr(bench.engines, "onnx", load)
    monkeypatch.setattr(bench.engines, "tesseract", missing)
    report = bench.benchmark(rows, tmp_path, tmp_path / "out")
    assert len(calls) == 2
    assert report["results"][0]["cer"] == 0
    assert len(report["results"]) == 1
    assert report["failures"] == [dict(lang="hi", name="tesseract", error="OSError")]
    assert json.loads((tmp_path / "out/results.json").read_text()) == report


def test_upload_is_unscored(tmp_path):
    Image.new("RGB", (24, 10)).save(tmp_path / "one.png")
    result = bench.measure([dict(image="one.png", id="1")], tmp_path, lambda im: "word")
    assert "cer" not in result and result["predictions"] == {"1": "word"}


def test_gnhk_exif_rotation(tmp_path):
    base = tmp_path / "data/raw/gnhk/test"
    base.mkdir(parents=True)
    exif = Image.Exif()
    exif[274] = 6
    Image.new("RGB", (100, 40)).save(base / "r.jpg", exif=exif)
    word = dict(
        text="Hi",
        line_idx=1,
        type="H",
        polygon=dict(x0=1, x1=12, x2=12, x3=1, y0=65, y1=65, y2=85, y3=85),
    )
    (base / "r.json").write_text(json.dumps([word]))
    [row] = gnhk(tmp_path)
    with Image.open(tmp_path / row["image"]) as crop:
        assert crop.size == (12, 21)


def test_pilot_ids():
    index = json.loads(Path("benchmarks/pilot.json").read_text())
    assert {lang: len(items) for lang, items in index.items()} == {
        "en": 32,
        "hi": 64,
        "kn": 64,
    }
    for lang, items in index.items():
        assert len(set(items.values())) == len(items), lang
