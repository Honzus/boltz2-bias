# Rebuild every table and figure of cross_study from the input data in data/ (CPU only, ~2 minutes).
# Usage: make help | make all        (pick another interpreter with  make PY=/path/to/python all)
# Note: `python` must be Python 3.12 with the root requirements.txt installed.
PY ?= python
export PYTHONPATH := .

.DEFAULT_GOAL := help
.PHONY: help all features evaluate robustness tables figures check-inputs check-reproducible reproduce clean

help:  ## show this list
	@grep -E '^[a-zA-Z0-9_-]+:.*## ' $(MAKEFILE_LIST) | sed -E 's/^([a-zA-Z0-9_-]+):.*## /\1\t/' | awk -F'\t' '{printf "  %-20s %s\n", $$1, $$2}'

all:  ## check the inputs, then rebuild tables t1..t10 and figures fig1..fig6 in results/ from data/
	$(PY) -m combined_study.run_all

features:  ## confidence and clash features of the 300 predicted structures -> results/tables/t6
	$(PY) -m combined_study.run_all --only features

evaluate:  ## cross-validated warning scores and failure taxonomy -> t7, t8, bound300_oof_predictions.csv (needs features)
	$(PY) -m combined_study.run_all --only evaluate

robustness:  ## threshold sensitivity and paired AUROC differences -> t9, t10 (needs evaluate)
	$(PY) -m combined_study.run_all --only robustness

tables:  ## cross-study summary tables -> t1..t5 (needs evaluate)
	$(PY) -m combined_study.run_all --only tables

figures:  ## SVG/PNG figures -> results/figures/fig1..fig6 (needs evaluate and tables; PNG needs rsvg-convert)
	$(PY) -m combined_study.run_all --only figures

check-inputs:  ## compare the input files in data/ against data/MANIFEST.sha256
	$(PY) -m combined_study.check_reproducible --inputs

check-reproducible:  ## compare the tables and SVG figures in results/ against results/MANIFEST.sha256 (rebuilds nothing)
	$(PY) -m combined_study.check_reproducible

reproduce:  ## rebuild everything into an empty temporary directory and compare that with results/MANIFEST.sha256 (results/ is not touched)
	$(PY) -m combined_study.check_reproducible --rebuild

clean:  ## remove __pycache__ directories
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
