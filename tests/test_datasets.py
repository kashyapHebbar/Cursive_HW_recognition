import json
import zipfile

import pytest
from PIL import Image

from cursive_htr import sources
from cursive_htr.batches import Handwriting, collate
from cursive_htr.data import load_manifest, validate, writer_split
from cursive_htr.metrics import evaluate, normalize, units
from cursive_htr.pipeline import prepare


def photo(path, shade=0):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("L", (100 + shade, 50), shade).save(path)
    return path


def test_scores():
    rows = [
        dict(id="1", lang="en", text="a b"),
        dict(id="2", lang="hi", text="कि"),
        dict(id="3", lang="kn", text="ಕು"),
    ]
    result = evaluate(rows, {"1": "a", "2": "क", "3": "ಕು"})
    assert result["overall"]["cer"] == 3 / 7
    assert result["overall"]["wer"] == 2 / 4
    assert result["overall"]["exact_match"] == 1 / 3
    assert result["hi"]["ger"] == 1
    assert result["kn"]["cer"] == 0
    assert len(units("ಕು")["ger"]) == 1
    assert normalize(" e\u0301\n a! ") == "é a!"
    with pytest.raises(ValueError, match="missing"):
        evaluate(rows, {"2": "क"})
    assert evaluate(rows[:1], {"1": ""})["en"]["wer"] == 1


@pytest.mark.parametrize(
    "lang,filename,text", [("hi", "3/165/18.jpg", "शरावती"), ("kn", "1.jpg", "ಚುರಮರಿ")]
)
def test_zip_and_cache(tmp_path, lang, filename, text):
    archive = tmp_path / "data/raw/iiit" / lang / "val.zip"
    archive.parent.mkdir(parents=True)
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("val/val_gt.txt", f"images/{filename}\t{text}\n")
        z.write(photo(tmp_path / "example.jpg"), f"val/images/{filename}")
    rows, path = prepare(tmp_path, tmp_path, ["iiit-" + lang])
    assert rows == load_manifest(path)
    assert rows[0]["text"] == text
    archive.unlink()
    assert rows == prepare(tmp_path, tmp_path, ["iiit-" + lang], fetch=True)[0]


def test_iam(tmp_path):
    base = tmp_path / "data/raw/iam"
    photo(base / "lines/a01/a01-000u/a01-000u-00.png")
    (base / "forms.txt").write_text("# head\na01-000u 000 0\n")
    (base / "lines.txt").write_text(
        "a01-000u-00 ok 1 2 3 4 5 6 Test|Line\na01-000u-01 err 1 2 3 4 5 6 Bad\n"
    )
    for split in ("train", "val", "test"):
        (base / f"{split}.txt").write_text("a01-000u" if split == "val" else "")
    row = prepare(tmp_path, tmp_path, ["iam"])[0][0]
    assert row["text"] == "Test Line" and row["writer"] == "iam:000"


def test_gnhk(tmp_path):
    path = photo(tmp_path / "data/raw/gnhk/val/page.jpg")

    def word(x, text):
        return dict(
            line_idx=1,
            text=text,
            type="H",
            polygon=dict(x0=x, x1=x, x2=x + 10, x3=x + 10, y0=1, y1=20, y2=20, y3=1),
        )

    path.with_suffix(".json").write_text(
        json.dumps([word(35, "world"), word(1, "Hello")])
    )
    row = prepare(tmp_path, tmp_path, ["gnhk"])[0][0]
    assert row["text"] == "Hello world" and row["width"] == 45


def test_validation_and_batches(tmp_path):
    rows = [
        sources.record(
            tmp_path,
            photo(tmp_path / f"{i}.png", i * 10),
            "user",
            "en",
            "train",
            "a",
            str(i),
        )
        for i in range(4)
    ]
    assert writer_split(rows) == writer_split(rows)
    assert {r["split"] for r in writer_split(rows)} == {"train", "test", "val"}
    with pytest.raises(ValueError, match="Writer leakage"):
        validate(tmp_path, [rows[0], dict(rows[1], writer="0", split="test")])
    with pytest.raises(ValueError, match="Duplicate image"):
        validate(tmp_path, [rows[0], dict(rows[0], id="new", split="val")])
    assert (
        validate(tmp_path, [rows[0], dict(rows[0], id="copy")])[1]["duplicate_of"]
        == rows[0]["id"]
    )
    with pytest.raises(ValueError, match="Unsafe"):
        validate(tmp_path, [dict(rows[0], image="../out.png")])
    with pytest.raises(ValueError, match="Blank"):
        validate(tmp_path, [dict(rows[0], text=" ")])
    with pytest.raises(ValueError, match="training-only"):
        Handwriting(tmp_path, writer_split(rows), augment=True)
    batch = collate(list(Handwriting(tmp_path, rows)))
    assert batch["images"].shape == (4, 1, 64, 166)
    assert batch["images"][0, 0, :, -1].min() == 1


def test_preview_integrity(tmp_path):
    assert len(sources.PREVIEWS) == 6
    path = photo(tmp_path / "bad.jpg")
    with pytest.raises(ValueError, match="Checksum"):
        sources.download("unused", path, "invalid")
    with pytest.raises(ValueError, match="separate"):
        prepare(tmp_path, tmp_path, ["demo", "iiit-hi"])
