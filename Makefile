# Rebuild every table and figure of this study from the input data in data/ (CPU only, about 2 minutes).
# Usage: make help | make all        (pick another interpreter with  make PY=/path/to/python all)
# Note: `python` must be Python 3.12 with requirements.txt installed (activate your venv, or pass PY=).
PY ?= python
export PYTHONPATH := .

.DEFAULT_GOAL := help
.PHONY: help all test check-inputs check-reproducible clean

help:  ## show this list
	@grep -E '^[a-zA-Z0-9_-]+:.*## ' $(MAKEFILE_LIST) | sed -E 's/^([a-zA-Z0-9_-]+):.*## /\1\t/' | awk -F'\t' '{printf "  %-20s %s\n", $$1, $$2}'

all:  ## rebuild tables t1..t10 and figures fig1..fig6 in results/ from data/ (PNG needs rsvg-convert)
	$(PY) -m combined_study.run_all

test:  ## run the unit tests in tests/ (they read results/, so run `make all` first)
	$(PY) -m unittest discover -s tests -v

check-inputs:  ## compare the input files in data/ against data/MANIFEST.sha256
	$(PY) -m combined_study.check_reproducible --inputs

check-reproducible:  ## compare the generated tables and SVG figures against results/MANIFEST.sha256
	$(PY) -m combined_study.check_reproducible

clean:  ## remove __pycache__ directories
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
