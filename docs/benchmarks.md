# M3 · Pretrained recognizers

[Open the unified notebook](https://colab.research.google.com/github/kashyapHebbar/Cursive_HW_recognition/blob/codex/unified-htr/notebooks/Handwriting.ipynb) on a T4 or L4. Select **Run all**. The notebook clones this branch and installs the benchmark extra in a disposable environment with the runtime's PyTorch. Initial model downloads total about 4.5 GB for the full comparison. Start a fresh runtime to pick up a new commit.

| Mode | Inputs |
| --- | --- |
| pilot | Fixed list of 32 English lines, 64 Hindi words and 64 Kannada words. About 300 MB of data downloads plus temporary extraction space. |
| preview | Eight M2 photos. The two-line English image is cropped at a known boundary, giving nine inputs. Only a functional check. |
| manifest | One labeled split in a [Milestone 2 manifest](datasets.md). Set the relative path, split and limit. Enable Drive for existing Drive files. |
| upload | Cropped images in one chosen language. Returns predictions only. Whole notebook pages need segmentation first. |

Select pilot and the full suite for all available engines below. Quick uses only ONNX and standard omits Large and ConvText. Model weights stay in the runtime cache. With Drive enabled, reports persist under MyDrive/CursiveHTR. Reports include reference text, predictions and input IDs. Keep them private for personal documents.

## Local pilot results

These are actual predictions from ten model and language combinations on 160 distinct inputs. Re-scoring verified all 448 predictions against the pinned sample IDs and image hashes. The [CSV](../benchmarks/mac_cpu.csv) includes edit counts, denominators and checkpoint revisions.

| Language | Model | Samples | CER | WER | GER | Exact matches | Median ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| en | PaddlePaddle/PP-OCRv6_small_rec_onnx | 32 | 21.58% | 56.10% | 21.58% | 8 | 18.90 |
| en | microsoft/trocr-large-handwritten | 32 | 23.29% | 60.16% | 23.29% | 5 | 9541.14 |
| en | microsoft/trocr-base-handwritten | 32 | 32.76% | 53.66% | 32.76% | 6 | 2722.19 |
| en | DAIR-Group/HTR-ConvText | 32 | 40.37% | 70.73% | 40.37% | 3 | 117.98 |
| en | tessdata_best/eng | 32 | 77.80% | 92.68% | 77.80% | 0 | 22.15 |
| en | microsoft/trocr-small-handwritten | 32 | 81.83% | 109.76% | 81.83% | 0 | 104.39 |
| hi | PaddlePaddle/devanagari_PP-OCRv5_mobile_rec_onnx | 64 | 60.75% | 100.00% | 80.95% | 3 | 17.71 |
| hi | tessdata_best/hin | 64 | 83.33% | 118.75% | 99.05% | 1 | 58.10 |
| kn | anandkaman/arjuna-ocr-kn-en | 64 | 31.15% | 103.12% | 42.99% | 9 | 92.76 |
| kn | tessdata_best/kan | 64 | 67.76% | 148.44% | 88.79% | 3 | 102.34 |

PP-OCRv6 Small had the lowest English character error rate, while TrOCR Base made the fewest word edits. The gap between PP-OCRv6 and TrOCR Large was only eleven character edits. The best Hindi and Kannada systems transcribed just 3 and 9 whole words correctly, respectively. These samples are too small to establish production accuracy.

Local measurements used Python 3.11.18, PyTorch 2.16.0, Transformers 4.57.6, ONNX Runtime 1.32.0, tesserocr 2.13.0 and an 8 GB Apple Silicon Mac on CPU. Runs used shared resources and some overlapped. The larger models were particularly sensitive to memory pressure. Use a fresh Colab run for GPU timings.

## What runs

| Inputs | Engine | Backend |
| --- | --- | --- |
| English | Microsoft TrOCR [Small](https://huggingface.co/microsoft/trocr-small-handwritten), [Base](https://huggingface.co/microsoft/trocr-base-handwritten), [Large](https://huggingface.co/microsoft/trocr-large-handwritten) | PyTorch, greedy decoding, max 96 generated tokens |
| English | [HTR-ConvText IAM](https://huggingface.co/DAIR-Group/HTR-ConvText) | PyTorch, 512 × 64 grayscale, EMA weights, greedy CTC |
| English | [PP-OCRv6 Small](https://huggingface.co/PaddlePaddle/PP-OCRv6_small_rec_onnx) | ONNX Runtime CPU |
| Hindi | [PP-OCRv5 Devanagari](https://huggingface.co/PaddlePaddle/devanagari_PP-OCRv5_mobile_rec_onnx) | ONNX Runtime CPU |
| Kannada | [Arjuna KanEn](https://huggingface.co/anandkaman/arjuna-ocr-kn-en) recognizer only | ONNX Runtime CPU |
| All | [Tesseract Best](https://github.com/tesseract-ocr/tessdata_best) eng, hin and kan | Native CPU, single-line mode |

The general OCR baselines were evaluated directly on handwriting. The v6 dictionary used here lacks the two Indic scripts. [Bodhan IndicOCR](https://huggingface.co/bodhan-ai/indic-ocr) requires accepting access terms and is excluded. No gated weights, paid services, model fine-tuning or language correction are used. Check upstream licensing before deployment.

ConvText loads three hash-checked Python files from the pinned publisher revision, then loads weights with PyTorch's restricted loader and explicitly allowed NumPy types. TrOCR uses FP32 on CPU and FP16 on CUDA. Other models use their native weights. Source revisions are in recognizers.py and each results file. CPU latency and GPU latency should be compared separately.

## Reproduce the pilot

The sample list in [pilot.json](../benchmarks/pilot.json) fixes the exact inputs by ID. IDs were ordered by SHA-256 of the string 42/ followed by the relative ID, omitting duplicate files. Pilot hashes for derived PNGs refer to the local encoder build. PNG compression can vary by platform.

- English uses the [GNHK](https://github.com/GoodNotes/GNHK-dataset) test split from the [archive mirror](https://huggingface.co/datasets/staghado/GNHK-Dataset), by Lee, Chung and Lee. The loader corrects EXIF orientation, groups words by annotated line, rejects printed and special-token lines and crops axis-aligned rectangles. It draws 32 lines from 1,918 eligible crops across the test set. The selected examples span 26 pages. This evaluates recognition with known boxes. Cursive-only accuracy and page layout accuracy are unmeasured.
- IIIT Hyderabad [Hindi](https://ilocr.iiit.ac.in/dataset/18/) and [Kannada](https://ilocr.iiit.ac.in/dataset/19/) each use 64 words drawn from the full validation indexes of 12,708 and 13,752 words. Writer independence is unverified. The sampled Hindi IDs span only two top-level image folders.
- Images and annotations are credited under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Only IDs and digests are committed. The loader uses HTTP ranges and checks the pinned test member and Indic image hashes. If hosts change their archives or block range requests, use a local manifest.

The score file is updated after each engine. A failed engine has no score. Each model gets the same examples within its language, batch size one, and one untimed warm-up. Median milliseconds include preprocessing, inference and decoding, excluding file loading, weight download and warm-up. CUDA peak denotes PyTorch allocated memory after resetting peak stats, including resident model weights. Shared hardware load affects timings.

CER, WER and GER aggregate edit counts over reference code points, whitespace-separated words and extended grapheme clusters respectively. Normalization applies NFC and folds whitespace while preserving case and punctuation. Exact match measures entire normalized samples. Insertions can raise error rates above 100%. Compare models within each language and use a larger writer-diverse evaluation before selection.

For local runs use Python 3.11+, install `python -m pip install -e '.[dev,benchmark]'` in a virtual environment and run `python -m cursive_htr.experiment settings.json` from the project root. Example settings follow.

```json
{"root":"data/pilot","output":"runs/m3-local","mode":"pilot","full_suite":true,"limit":64,"commit":"local"}
```
