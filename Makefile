PYTHON ?= python3.11
BIN := .venv/bin

.PHONY: setup check test lint verify

setup:
	$(PYTHON) -m venv .venv
	$(BIN)/python -m pip install -e '.[dev]'

check:
	$(BIN)/htr-check

test:
	$(BIN)/python -m pytest -q

lint:
	$(BIN)/ruff check src tests notebooks
	$(BIN)/ruff format --check src tests notebooks

verify: lint test check
	$(BIN)/python -m pip check
