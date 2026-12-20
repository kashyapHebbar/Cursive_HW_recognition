PYTHON ?= python3.11
BIN := .venv/bin

.PHONY: setup check test lint verify

setup:
	$(PYTHON) -m venv .venv
	$(BIN)/python -m pip install -e '.[dev]'

check:
	PYTHONPATH=src $(BIN)/htr-check

test:
	PYTHONPATH=src $(BIN)/python -m pytest -q

lint:
	$(BIN)/ruff check src tests notebooks
	$(BIN)/ruff format --check src tests notebooks

verify: lint test check
	$(BIN)/python -m pip check
