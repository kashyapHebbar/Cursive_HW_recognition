# Multilingual handwriting data and scoring

[Run notebook 01 in Colab](https://colab.research.google.com/github/kashyapHebbar/Cursive_HW_recognition/blob/codex/m1-pytorch-colab/notebooks/01_datasets.ipynb) on a CPU runtime. To persist data under `MyDrive/CursiveHTR`, set `use_drive = True`. Otherwise the workspace disappears with the runtime. For local development, follow [setup](development.md), activate the virtual environment, and run from the repository root.

## Pick an input

| Notebook sources | Input and preparation |
| --- | --- |
| `["demo"]` | Two English repository photos plus three Hindi and three Kannada public training previews. The six downloads are verified against SHA-256 digests. Only use these for setup. |
| `["iiit-hi", "iiit-kn"]` | Set `download_iiit = True` for the official IIIT word ZIPs. Select `splits = ["val"]` first. |
| `["iam"]` | Local IAM English lines, form metadata and split lists, described below. |
| `["gnhk"]` | Local English pages with JSON polygons. |
| `["custom"]` | Own word, line or page images and UTF-8 JSONL, including paired page transcriptions converted to this format. |

Real sources can be combined. Use the same granularity for model comparisons. Keep separate scores for pages, lines and isolated words. Each manifest is regenerated under `data/processed`. Image paths are relative to the workspace. The notebook records the commit, manifest hash, duplicate count, split counts and scoring mode in `runs/`. Keep private data and predictions there.

### IIIT Hindi and Kannada

Credits to IIIT Hyderabad, CVIT, IIIT-INDIC-HW-WORDS. The [Hindi](https://ilocr.iiit.ac.in/dataset/18/) and [Kannada](https://ilocr.iiit.ac.in/dataset/19/) pages list [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Follow their citation instructions. Original image files are cached unchanged. Labels are normalized and tensors resized at load time.

The validation archives total approximately 941 MB compressed. Allow extra storage for extraction. Train and test are separate downloads. For offline use, place `val.zip` in `data/raw/iiit/hi/` or `data/raw/iiit/kn/`, or provide the extracted `val/val_gt.txt` and `val/images/` tree. Use the corresponding names for train and test. Each ground truth row contains an image path relative to the split folder, a tab and the transcript. Preserve nested Hindi paths. To refresh, move the corresponding cached split directory and archive aside before rerunning. A publisher outage can be handled by preloading the ZIPs.

### English datasets

- [IAM](https://fki.tic.heia-fr.ch/databases/iam-handwriting-database) requires registration and restricts dataset use to non-commercial research. Supply `data/raw/iam/forms.txt`, `lines.txt`, `lines/a01/a01-000u/a01-000u-00.png` and the rest of the original image hierarchy. Provide `train.txt`, `val.txt`, `test.txt` in the IAM directory with one line ID or one form ID per line, using one ID convention throughout. Combine validation lists when appropriate. Only lines with status ok are used. Writers come from forms.txt.
- [GoodNotes GNHK](https://github.com/GoodNotes/GNHK-dataset) (Lee, Chung and Lee, CC BY 4.0) uses `data/raw/gnhk/{train,val,test}/`. Place paired `page.jpg` and `page.json` or `page.jpg.json` files in each available split. If there is no validation split, choose `splits = ["test"]` for final evaluation or hold out training pages separately. The importer groups by line index, orders words left to right, and makes rectangular crops. It skips lines with printed words or percent-prefixed special annotations. Inspect rotated or overlapping lines before using these derived crops.

### Own samples

Put one object per line in `data/raw/custom.jsonl`. Use stable unique string IDs, a relative image path and the original transcription. Accepted languages are en, hi and kn. Supply a stable writer ID whenever known.

```json
{"id":"notes-01","source":"notes","image":"data/raw/notes/01.png","text":"ಕನ್ನಡ","lang":"kn","split":"val","writer":"notes-07"}
```

For unsplit collections, call `cursive_htr.data.writer_split(rows, seed=42)` before saving. It needs at least three known writers, holds out roughly 10% of writers each for validation and test and keeps all samples of a writer together. Inspect language balance. To audit leakage prepare all splits together. The check covers only the rows in the current manifest. Unknown writers cannot be checked. IDs must be unique, labels nonempty and images readable. Byte-identical images across splits fail. Repeats within a split retain their original weight and get a duplicate_of field. Near duplicates require separate review.

## Local commands

```sh
source .venv/bin/activate
export HTR_ROOT="$PWD"
htr-data prepare
htr-data prepare --sources iiit-hi iiit-kn --splits val --fetch
htr-data prepare --sources iam --splits train val test
htr-data score data/processed/iiit-hi_iiit-kn_val.jsonl runs/predictions.json --split val
```

For scoring, provide one JSON object mapping every sample ID in the chosen split to a predicted string. Use an empty string for a missed transcription. Extra and missing IDs fail. The notebook's built-in preview deletes the final grapheme to test scoring. It never runs a recognizer. Supply `predictions_file` and `score_split` for real results.

The scorer uses Unicode NFC and collapses whitespace. It preserves case, punctuation and joiners. CER, WER and GER divide summed Levenshtein edits by summed reference code points, whitespace-separated words and extended grapheme clusters respectively. Ratios can exceed one with insertions. Exact match is the fraction of normalized samples that match. Overall rates weight by reference length for each error metric. These metrics do not evaluate layout.

For PyTorch, use `Handwriting(root, rows)` and `collate` from `cursive_htr.batches`. This provides grayscale inputs with height 64, preserved proportions, white right padding and individual widths. Set `augment=True` only for training contrast jitter. Model-specific processors may need the original images.
