# Handwriting recognition in one notebook

[Open Handwriting.ipynb in Google Colab](https://colab.research.google.com/github/kashyapHebbar/Cursive_HW_recognition/blob/codex/unified-htr/notebooks/Handwriting.ipynb)

## First run

Select **Runtime → Run all**. CPU is sufficient. The default uses the repository photos and the six credited [IIIT samples](../examples/iiit/README.md). It runs three ONNX recognizers on nine examples, then reads a two-line image and checks the app. The first run downloads dependencies and roughly 120 MB of model weights. Use the full pilot for comparisons.

Set `use_drive = True` to retain reports, checkpoints and user-supplied datasets under MyDrive/CursiveHTR. Reports can include private text, uploaded images, original filenames, predictions and diagnostic output. Do not share the folder indiscriminately. The source checkout, Python environment, pilot scratch data and model cache are local to the runtime.

| Stage | What to change |
| --- | --- |
| M0–M1 | Review the [pilot evidence](benchmarks.md), then check the runtime and temporary save/reload. |
| M2 | Preview works offline after installation. To import data set sources, splits and fetch as described in the [dataset guide](datasets.md). |
| M3 | Choose pilot and full to reproduce all ten comparisons on 160 examples. A T4 or L4 is enough to start. Set fallback to False to stop on a pilot download error. Quick runs CPU ONNX only. Standard adds Tesseract and two English TrOCR sizes. |
| M4 | Pick crnn or hybrid and supply a training manifest. These are compact implementations of CNN–BiLSTM–CTC and CNN–Transformer–CTC. They learn labels from the training split. |
| M5 | Select trocr-small for English decoder fine-tuning. The encoder stays frozen. Use a small batch to start. |
| M6 | Enable own_pages to read an upright single-column photo or PDF. Select line for a pre-cropped line. Raw line boxes are in rendered page pixels. |
| M7 | Choose en, hi, kn, or auto for pages. Auto runs all three recognizers per line and compares mean emitted-token scores. These scores are uncalibrated. Mixed-script lines, overlapping lines, tables and complex layouts remain experimental. |
| M8–M9 | Inkline opens inside Colab by default. Set launch_app to False to skip the embedded React editor. The editor uses pretrained ONNX models. Corrections export to TXT, JSON and DOCX. Browser printing supports PDF. |
| M10 | Run the service checks. Local deployment instructions appear below. |

### Data and training

Keep the pilot isolated from training. For a custom collection, set sources to `["custom"]`, splits to `["train","val"]`, mode to `"manifest"`, split to `"val"` and training_manifest to `"data/processed/custom_train_val.jsonl"`. Use M2-compatible labeled rows with distinct writers. For downloaded Indic words choose sources `["iiit-hi","iiit-kn"]`, the same splits and mode, fetch True and training_manifest `"data/processed/iiit-hi_iiit-kn_train_val.jsonl"`. This downloads very large archives. All selected splits are checked for leakage together. If a data audit flags overlap, correct the source split assignments before training.

Choose a distinct experiment name. Every epoch logs loss and validation CER, WER, GER and exact match. The best validation CER determines the saved model. Training writes to checkpoints/EXPERIMENT/MODEL. To continue after a disconnect use the same workspace, data and experiment with resume True and higher total epochs. To read documents with a trained checkpoint, set checkpoint to a path such as trial-01/hybrid/best.pt or trial-01/trocr-small/best. The notebook does not launch training by default. A successful smoke test says nothing about handwriting accuracy.

### Troubleshooting

The unified checkout uses /content/cursive-unified and ignores earlier virtual environments. Use a fresh runtime to fetch newer commits. Every run has its own runs/unified-* directory. Stage logs combine stdout and stderr. The first exception above a stage failure is generally more useful than the final exit code. A killed process may have no traceback. Try quick mode with smaller batches. For a failed pilot download, check selection.json before interpreting results. Preview scores and pilot scores should never be compared. A failed engine gets an entry in failures and no score.

### Local deployment

Use Python 3.11 or later for local development. From the repository root, run:

```sh
make setup
make verify
make serve
```

On macOS with the project environment installed, double-click **Launch Inkline.command** to open port 8765 instead. See the [React app guide](../frontend/README.md) for frontend changes.

With make serve, visit [the editor](http://127.0.0.1:8000/) or [the API reference](http://127.0.0.1:8000/docs). The /health route returns process-local request and failure counts and total processing seconds. On a host with Docker installed:

```sh
make image
docker run --rm -p 127.0.0.1:8000:8000 cursive-reader:local
```

The service processes one request at a time, supports up to 15 MiB per upload and 10 PDF pages, and has no user accounts or persistent document history. Keep it local. Public hosting would need authentication, rate limiting, document isolation, storage and retention controls, monitoring and deployment-specific license review. No cloud service is provisioned.
