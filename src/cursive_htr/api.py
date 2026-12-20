"""Local document service. Inputs and transcripts stay in memory."""

from io import BytesIO
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Literal

from docx import Document
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .pages import MAX_BYTES, read_document

app = FastAPI(title="Handwriting reader")
app.mount(
    "/assets", StaticFiles(directory=Path(__file__).with_name("web")), name="assets"
)
inference = Lock()
counters = {"requests": 0, "failures": 0, "seconds": 0.0}


@app.get("/", response_class=HTMLResponse)
def home():
    return Path(__file__).with_name("index.html").read_text(encoding="utf-8")


@app.get("/health")
def health():
    return {"status": "ok", **counters}


@app.post("/recognize")
def recognize(
    file: UploadFile,
    lang: Literal["en", "hi", "kn", "auto"] = "en",
    layout: Literal["line", "page"] = "page",
):
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Maximum upload size is 15 MiB")
    with inference:
        start = perf_counter()
        counters["requests"] += 1
        try:
            return read_document(data, lang, layout)
        except ValueError as exc:
            counters["failures"] += 1
            raise HTTPException(422, str(exc)) from exc
        except Exception as exc:
            counters["failures"] += 1
            raise HTTPException(
                503, "Recognition failed. Check the model cache and server log."
            ) from exc
        finally:
            counters["seconds"] += perf_counter() - start


class Transcript(BaseModel):
    text: str = Field(max_length=200000)


@app.post("/docx")
def docx(body: Transcript):
    doc = Document()
    for paragraph in body.text.split("\n\n"):
        doc.add_paragraph(paragraph)
    buf = BytesIO()
    doc.save(buf)
    return Response(
        buf.getvalue(),
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )
