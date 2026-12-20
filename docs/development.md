# Connected handwriting development

[Open the environment check in Google Colab](https://colab.research.google.com/github/kashyapHebbar/Cursive_HW_recognition/blob/codex/unified-htr/notebooks/Handwriting.ipynb)

This branch adds a PyTorch workspace alongside the original TensorFlow desktop application. The original README, Python scripts, model and samples remain in place. Use a separate Python environment for the TensorFlow application. The environment check uses a temporary convolution layer. The [unified notebook](unified.md) then runs pretrained recognition.

## Local development

From a fresh checkout with Python 3.11 or newer, run these commands from the repository root.

```sh
git clone --branch codex/unified-htr https://github.com/kashyapHebbar/Cursive_HW_recognition.git
cd Cursive_HW_recognition
make setup PYTHON=python3.11
make verify
```

If Make is unavailable, use the equivalent Python commands.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,app,benchmark]'
python -m pytest -q
htr-check
```

The optional constraints file records the tested Python 3.11 Apple Silicon environment. To reproduce it in a fresh virtual environment, use
`python -m pip install -c requirements-macos-arm64-py311.txt -e '.[dev,app,benchmark]'`.
Keep the platform's PyTorch build in Colab. The notebook uses the package requirements and does not apply Mac constraints.

## Verify the installation

- `make lint` checks the new package, tests and notebook with Ruff.
- `make test` runs CPU and device-selection tests and validates the notebook. Pytest discovery is scoped to `tests/` because the original `test_handwriting.py` runs an interactive CLI on import.
- `make check` runs the sample check on CUDA, then MPS, then CPU in order of availability. To force CPU, run `.venv/bin/htr-check --device cpu`.
- `make verify` runs all three and checks installed dependencies.

Expect both `training_step` and `checkpoint_roundtrip` to say `passed`. A null CUDA GPU field is normal on Mac and CPU. To check another image or workspace, run
`.venv/bin/htr-check --image images/num.png --root ./artifacts`.

## Google Colab

1. Open the notebook above. CPU is sufficient for setup. Choose a GPU runtime to verify CUDA.
2. Leave `use_drive = False` for temporary storage. For persistent storage, set it to True and approve the Google Drive mount when prompted.
3. Run all cells. Check the printed branch commit, device and both checks. The environment report in `runs/` records the environment and commit.
4. After a disconnect, run all cells again. A new runtime fetches the current branch. A live runtime reuses its checkout to avoid discarding edits. Save notebook edits separately before ending a session.

The checkout lives in `/content/cursive-unified`. The workspace is `/content/htr-workspace` or `/content/drive/MyDrive/CursiveHTR`. See [the unified guide](unified.md) for storage and privacy settings. The test checkpoint is removed after reload.

## Project map

| Path | Purpose |
| --- | --- |
| `src/cursive_htr/runtime.py` | Device selection and workspace creation |
| `src/cursive_htr/check.py` | CLI and notebook verification |
| `tests/` | Automated checks |
| `notebooks/Handwriting.ipynb` | Colab bootstrap and verification |
| `data/raw/`, `data/processed/` | Local source files and derived datasets |
| `runs/`, `checkpoints/` | Experiment outputs and saved state |

The last two rows are generated under the workspace root. Local defaults are Git-ignored. Set `HTR_ROOT` to move them outside the checkout. Keep datasets, private samples, tokens and checkpoints out of Git. No dataset or pretrained model download is part of setup.
