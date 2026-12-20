"""Pinned local recognizers. ConvText checks architecture hashes before import."""

import json
import math

import numpy as np
from huggingface_hub import snapshot_download
from PIL import Image

from .sources import download

TROCR = {
    "small": "b4648cfa171985a6745f37ddd637e98c0da958ac",
    "base": "eaacaf452b06415df8f10bb6fad3a4c11e609406",
    "large": "e68501f437cd2587ae5d68ee457964cac824ddee",
}
ONNX = {
    "en": (
        "PaddlePaddle/PP-OCRv6_small_rec_onnx",
        "b8f84f0b80c529de40b4fbb3544b84fa7233a513",
    ),
    "hi": (
        "PaddlePaddle/devanagari_PP-OCRv5_mobile_rec_onnx",
        "251aec19e36739540d35e2cc943f6aa7503b98e5",
    ),
    "kn": ("anandkaman/arjuna-ocr-kn-en", "32c2519439959d11a7805cc18b3ef452c3f04985"),
}
TESS = "e12c65a915945e4c28e237a9b52bc4a8f39a0cec"
CODES = {"en": "eng", "hi": "hin", "kn": "kan"}


def trocr_folder(size):

    name = f"microsoft/trocr-{size}-handwritten"
    return snapshot_download(
        name,
        revision=TROCR[size],
        allow_patterns=[
            "*.json",
            "*.txt",
            "*.model",
            "model.safetensors" if size == "base" else "pytorch_model.bin",
        ],
    )


def trocr(size, device, folder=None):
    import torch
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    folder = folder or trocr_folder(size)
    processor = TrOCRProcessor.from_pretrained(folder, use_fast=False)
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = (
        VisionEncoderDecoderModel.from_pretrained(
            folder, dtype=dtype, weights_only=True
        )
        .to(device)
        .eval()
    )

    @torch.inference_mode()
    def predict(image):
        pixels = processor(images=image, return_tensors="pt").pixel_values.to(
            device, dtype=dtype
        )
        tokens = model.generate(
            pixels, max_new_tokens=96, num_beams=1, do_sample=False, use_cache=True
        )
        return processor.batch_decode(tokens, skip_special_tokens=True)[0]

    return predict


def decode(ids, alphabet):
    result = []
    previous = 0
    for token in ids:
        if token and token != previous:
            result.append(alphabet[token - 1])
        previous = token
    return "".join(result)


def onnx(lang, *, with_score=False):
    from pathlib import Path

    import onnxruntime as ort
    import yaml

    name, revision = ONNX[lang]
    folder = Path(
        snapshot_download(
            name,
            revision=revision,
            allow_patterns=["inference.onnx", "inference.yml", "models/rec/*"],
        )
    )
    if lang == "kn":
        path = folder / "models/rec/kanen_rec_e5.onnx"
        alphabet = json.loads((path.parent / "charset.json").read_text())
    else:
        path = folder / "inference.onnx"
        alphabet = yaml.safe_load((folder / "inference.yml").read_text())[
            "PostProcess"
        ]["character_dict"] + [" "]
    options = ort.SessionOptions()
    options.log_severity_level = 3
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(
        str(path), sess_options=options, providers=["CPUExecutionProvider"]
    )
    inp = session.get_inputs()[0]
    height = inp.shape[2]
    if session.get_outputs()[0].shape[-1] != len(alphabet) + 1:
        raise ValueError("Incompatible CTC vocabulary")

    def predict(image):
        width = max(8, math.ceil(image.width * height / image.height))
        if lang == "kn":
            width = min(width, 1280)
            padded = next(
                n
                for n in (64, 96, 128, 192, 256, 320, 480, 640, 960, 1280)
                if n >= width
            )
            image = image.convert("L").convert("RGB")
        else:
            width = min(width, 3200)
            padded = max(320, width)
        resized = image.resize((width, height), Image.Resampling.BILINEAR)
        pixels = np.full((1, 3, height, padded), float(lang == "kn"), dtype=np.float32)
        pixels[0, :, :, :width] = (
            np.asarray(resized, dtype=np.float32).transpose(2, 0, 1)[::-1] / 127.5 - 1
        )
        logits = session.run(None, {inp.name: pixels})[0]
        ids = logits[0].argmax(-1)
        text = decode(ids, alphabet)
        if not with_score:
            return text
        kept = (ids != 0) & (ids != np.r_[0, ids[:-1]])
        probabilities = logits[0]
        if not np.allclose(probabilities.sum(-1), 1, atol=1e-3):
            probabilities = np.exp(probabilities - probabilities.max(-1, keepdims=True))
            probabilities /= probabilities.sum(-1, keepdims=True)
        return text, float(probabilities[kept].max(-1).mean()) if kept.any() else 0.0

    return predict


def tesseract(lang, cache):
    import tesserocr

    code = CODES[lang]
    path = cache / "tessdata" / f"{code}.traineddata"
    download(
        f"https://raw.githubusercontent.com/tesseract-ocr/tessdata_best/{TESS}/{path.name}",
        path,
        TESS_HASH[code],
    )
    api = tesserocr.PyTessBaseAPI(
        path=str(path.parent), lang=code, psm=tesserocr.PSM.SINGLE_LINE
    )

    def predict(image):
        api.SetImage(image)
        return api.GetUTF8Text().strip()

    return predict


TESS_HASH = {
    "eng": "8280aed0782fe27257a68ea10fe7ef324ca0f8d85bd2fd145d1c2b560bcb66ba",
    "hin": "bd2e65a2184af08a167b0be2439e91fa5edbc4394399ca2f692b843ae26e78d6",
    "kan": "6f195e0f33f0ec5118c97eff777ed70ac453d67c32bf06a43f79dab875f8ebfe",
}

CONV_REV = "8ed2ad5390d67f44828c528d9254cc72deeab423"
CONV_FILES = {
    "htr_convtext.py": "e35b792e6c0b47fc789fb8dd49747df3bd9471259b654da9eed62c9cd50f59b5",
    "layer.py": "0c1f1c83d70292307fd48c699e231121fd1a88e143a76c675957a92aee8533bb",
    "resnet18.py": "47204fae5a3d7743ea0738bcc55d342803e3d1989d17e5cf0964a93361daf657",
}


def convtext(device):
    """Load the publisher's pinned architecture in a temporary import directory."""
    import hashlib
    import importlib
    import sys
    import tempfile
    from pathlib import Path

    import torch

    folder = Path(
        snapshot_download(
            "DAIR-Group/HTR-ConvText",
            revision=CONV_REV,
            allow_patterns=["checkpoints/iam.pth", *["model/" + f for f in CONV_FILES]],
        )
    )
    if "model" in sys.modules:
        raise RuntimeError(
            "The upstream model package conflicts with another import. Use a fresh runtime."
        )
    with tempfile.TemporaryDirectory() as td:
        package = Path(td) / "model"
        package.mkdir()
        (package / "__init__.py").touch()
        for filename, digest in CONV_FILES.items():
            source = (folder / "model" / filename).read_bytes()
            if hashlib.sha256(source).hexdigest() != digest:
                raise ValueError(f"Unexpected source hash for {filename}")
            (package / filename).write_bytes(source)
        sys.path.insert(0, td)
        try:
            factory = importlib.import_module("model.htr_convtext").create_model
        finally:
            sys.path.remove(td)
            for key in ("model", "model.layer", "model.resnet18", "model.htr_convtext"):
                sys.modules.pop(key, None)
    model = factory(nb_cls=80, img_size=(64, 512))
    try:
        from numpy._core.multiarray import _reconstruct
    except ImportError:
        from numpy.core.multiarray import _reconstruct

    types = [
        np.ndarray,
        np.dtype,
        _reconstruct,
        np.dtypes.Float64DType,
        np.dtypes.Float32DType,
        np.dtypes.Int64DType,
        np.dtypes.UInt32DType,
    ]
    with torch.serialization.safe_globals(types):
        state = torch.load(
            folder / "checkpoints/iam.pth", map_location="cpu", weights_only=True
        )
    model.load_state_dict(
        {k.removeprefix("module."): v for k, v in state["state_dict_ema"].items()}
    )
    model.to(device).eval()
    alphabet = """ !"#&'()*+,-./0123456789:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"""

    @torch.inference_mode()
    def predict(image):
        width = max(1, min(int(image.width * 64 / image.height), 512))
        pixels = np.ones((1, 1, 64, 512), dtype=np.float32)
        pixels[0, 0, :, :width] = (
            np.asarray(image.convert("L").resize((width, 64)), dtype=np.float32) / 255
        )
        ids = model(torch.from_numpy(pixels).to(device))[0].argmax(-1).tolist()
        return decode(ids, alphabet)

    return predict
