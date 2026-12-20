"""Custom sequence recognition and English decoder adaptation."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader

from .batches import Handwriting, collate
from .benchmark import image
from .data import load_manifest, validate
from .metrics import evaluate
from .recognizers import decode, trocr_folder


class LineCTC(nn.Module):
    """Four input columns per time step. Zero is reserved for CTC blank."""

    def __init__(self, alphabet, architecture="crnn"):
        super().__init__()
        self.alphabet = alphabet
        self.architecture = architecture
        self.visual = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 96, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, None)),
        )
        self.project = nn.Linear(384, 128)
        if architecture == "crnn":
            self.sequence = nn.LSTM(
                128, 64, num_layers=2, bidirectional=True, batch_first=True, dropout=0.1
            )
        elif architecture == "hybrid":
            self.position = nn.Conv1d(128, 128, 5, padding=2, groups=128)
            self.sequence = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(128, 4, 256, batch_first=True),
                2,
                enable_nested_tensor=False,
            )
        else:
            raise ValueError("Unknown CTC architecture")
        self.head = nn.Linear(128, len(alphabet) + 1)

    def forward(self, pixels, widths):
        lengths = widths // 4
        if int(lengths.min()) < 1:
            raise ValueError("Image is too narrow for CTC")
        x = self.project(self.visual(1 - pixels).flatten(1, 2).transpose(1, 2))
        if self.architecture == "crnn":
            packed = pack_padded_sequence(
                x, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            x = pad_packed_sequence(self.sequence(packed)[0], batch_first=True)[0]
        else:
            mask = (
                torch.arange(x.size(1), device=x.device)[None, :]
                >= lengths.to(x.device)[:, None]
            )
            x = x.masked_fill(mask.unsqueeze(-1), 0)
            x = x + self.position(x.transpose(1, 2)).transpose(1, 2)
            x = self.sequence(x, src_key_padding_mask=mask)
        return self.head(x), lengths

    def loss(self, batch, device):
        lookup = {c: i + 1 for i, c in enumerate(self.alphabet)}
        texts = [row["text"] for row in batch["rows"]]
        logits, lengths = self(batch["images"].to(device), batch["widths"])
        for text, n in zip(texts, lengths, strict=True):
            if len(text) + sum(
                a == b for a, b in zip(text, text[1:], strict=False)
            ) > int(n):
                raise ValueError(
                    "Label exceeds CTC time steps. Check tight crops and transcription."
                )
        ids = torch.tensor([lookup[c] for text in texts for c in text], device=device)
        loss = nn.functional.ctc_loss(
            logits.log_softmax(-1).transpose(0, 1),
            ids,
            lengths,
            torch.tensor(list(map(len, texts))),
        )
        return loss

    def read(self, batch, device):
        scores, lengths = self(batch["images"].to(device), batch["widths"])
        return [
            decode(seq[: int(n)], self.alphabet)
            for seq, n in zip(scores.argmax(-1).tolist(), lengths, strict=True)
        ]


def load_ctc(path, device="cpu"):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = LineCTC(state["alphabet"], state["architecture"])
    model.load_state_dict(state["model"])
    model.to(device).eval()

    @torch.inference_mode()
    def predict(im):
        w = max(4, round(im.width * 64 / im.height))
        x = (
            np.array(im.convert("L").resize((w, 64), resample=1), dtype=np.float32)
            / 255
        )
        return model.read(
            {"images": torch.from_numpy(x)[None, None], "widths": torch.tensor([w])},
            device,
        )[0]

    return predict


def split_data(root, manifest):
    rows = validate(
        root, [r for r in load_manifest(manifest) if r["split"] in ("train", "val")]
    )
    train = [r for r in rows if r["split"] == "train" and not r.get("duplicate_of")]
    val = [r for r in rows if r["split"] == "val" and not r.get("duplicate_of")]
    if not train or not val:
        raise ValueError(
            "Training needs labeled train and val rows. Preview and test samples cannot be used."
        )
    return train, val


def train(
    root,
    manifest,
    output,
    architecture="crnn",
    epochs=1,
    batch_size=4,
    device="cpu",
    resume=False,
):
    if epochs < 1 or batch_size < 1:
        raise ValueError("Positive epochs and batch size required")
    train_rows, val = split_data(root, manifest)
    torch.manual_seed(42)
    is_trocr = architecture == "trocr-small"
    if is_trocr:
        if any(r["lang"] != "en" for r in train_rows + val):
            raise ValueError(
                "TrOCR Small fine-tuning uses English lines. Use CTC for multilingual data."
            )
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel

        folder = trocr_folder("small")
        processor = TrOCRProcessor.from_pretrained(folder, use_fast=False)
        model = VisionEncoderDecoderModel.from_pretrained(folder, weights_only=True)
        model.config.decoder_start_token_id = (
            model.generation_config.decoder_start_token_id
        )
        model.config.pad_token_id = processor.tokenizer.pad_token_id
        model.encoder.requires_grad_(False)

        def loader(rows, training):
            return DataLoader(
                rows, batch_size=batch_size, shuffle=training, collate_fn=list
            )
    else:
        alphabet = "".join(sorted(set("".join(r["text"] for r in train_rows))))
        model = LineCTC(alphabet, architecture)

        def loader(rows, training):
            return DataLoader(
                Handwriting(root, rows, augment=training),
                batch_size=batch_size,
                shuffle=training,
                collate_fn=collate,
            )

    model.to(device)
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=2e-5 if is_trocr else 1e-3,
    )
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "latest.pt"
    history = []
    signature = hashlib.sha256(
        json.dumps([architecture, train_rows, val], sort_keys=True).encode()
    ).hexdigest()
    if resume:
        state = torch.load(checkpoint, weights_only=True, map_location="cpu")
        if state["signature"] != signature:
            raise ValueError("Dataset or model changed since checkpoint")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history = state["history"]
        torch.set_rng_state(state["rng"])
        del state
    elif checkpoint.exists():
        raise FileExistsError("Choose a new experiment name or resume")
    best = min((r["scores"]["overall"]["cer"] for r in history), default=float("inf"))
    for epoch in range(len(history) + 1, epochs + 1):
        model.train()
        if is_trocr:
            model.encoder.eval()
        total = 0
        for batch in loader(train_rows, True):
            optimizer.zero_grad(set_to_none=True)
            if is_trocr:
                pixels = processor(
                    images=[image(root, r) for r in batch], return_tensors="pt"
                ).pixel_values.to(device)
                labels = processor.tokenizer(
                    [r["text"] for r in batch], padding=True, return_tensors="pt"
                ).input_ids.to(device)
                labels[labels == processor.tokenizer.pad_token_id] = -100
                loss = model(pixel_values=pixels, labels=labels).loss
            else:
                loss = model.loss(batch, device)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * len(batch if is_trocr else batch["rows"])
        model.eval()
        preds = {}
        with torch.inference_mode():
            for batch in loader(val, False):
                if is_trocr:
                    rows = batch
                    px = processor(
                        images=[image(root, r) for r in rows], return_tensors="pt"
                    ).pixel_values.to(device)
                    values = processor.batch_decode(
                        model.generate(px, max_new_tokens=96, num_beams=1),
                        skip_special_tokens=True,
                    )
                else:
                    rows = batch["rows"]
                    values = model.read(batch, device)
                preds.update({r["id"]: v for r, v in zip(rows, values, strict=True)})
        scores = evaluate(val, preds)
        history.append(dict(epoch=epoch, loss=total / len(train_rows), scores=scores))
        cer = scores["overall"]["cer"]
        print(
            f"Epoch {epoch} · loss {total / len(train_rows):.4f} · validation CER {cer:.2%}",
            flush=True,
        )
        weights = dict(
            architecture=architecture,
            model=model.state_dict(),
            alphabet=getattr(model, "alphabet", ""),
        )
        if cer < best:
            best = cer
            if is_trocr:
                model.save_pretrained(output / "best")
                processor.save_pretrained(output / "best")
            else:
                torch.save(weights, output / "best.tmp")
                (output / "best.tmp").replace(output / "best.pt")
        torch.save(
            dict(
                **weights,
                history=history,
                signature=signature,
                optimizer=optimizer.state_dict(),
                rng=torch.get_rng_state(),
            ),
            output / "latest.tmp",
        )
        (output / "latest.tmp").replace(checkpoint)
        (output / "history.json").write_text(json.dumps(history, indent=2))
    return history
