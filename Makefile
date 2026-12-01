# Uses .venv if present, otherwise the active python (e.g. on Colab).
PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)

.PHONY: venv setup setup-detect test lint format download splits baseline-dry-run report demo-assets demo publish publish-space clean

venv:
	python3 -m venv .venv
	.venv/bin/python -m pip install --upgrade pip

setup:
	$(PYTHON) -m pip install -e ".[dev]"

setup-detect:
	$(PYTHON) -m pip install -e ".[dev,detect]"

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check src tests
	$(PYTHON) -m ruff format --check src tests

format:
	$(PYTHON) -m ruff check --fix src tests
	$(PYTHON) -m ruff format src tests

download:
	$(PYTHON) -m defectgen.data.download

splits:
	$(PYTHON) -m defectgen.data.splits

baseline-dry-run:
	$(PYTHON) -m defectgen.detect.train_eval --method real --k 3 --seed 0 --dry-run

report:
	$(PYTHON) -m defectgen.eval.report

demo-assets:
	$(PYTHON) -m defectgen.demo.build

demo: demo-assets
	cd app && ../$(PYTHON) -m http.server 8000   # open http://localhost:8000

publish: demo-assets
	$(PYTHON) -m defectgen.demo.publish

publish-space: demo-assets
	$(PYTHON) -m defectgen.demo.publish --what space

clean:
	rm -rf .pytest_cache .ruff_cache build *.egg-info src/*.egg-info
