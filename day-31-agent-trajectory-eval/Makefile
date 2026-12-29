PY ?= python3
export PYTHONPATH := src

.PHONY: setup data run test lint clean

setup:  ## install pinned dependencies (Python 3.11+, CPU only, no API key)
	$(PY) -m pip install -r requirements.txt

data:  ## seeded SYNTHETIC agent traces -> data/raw/ (git-ignored) + data/sample/ (committed)
	$(PY) scripts/generate_data.py

run:  ## generate traces -> parse -> detect failure modes -> score naive vs trajectory-aware -> results/
	$(PY) scripts/run_pipeline.py

test:  ## pytest: schemas, generator, detectors, scoring, sample reproducibility, pipeline smoke
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check src tests scripts
	$(PY) -m ruff format --check src tests scripts

clean:
	rm -rf data/raw .pytest_cache .ruff_cache
