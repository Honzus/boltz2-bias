# Entry point for the repository.
#   make help                list all targets
#   make notebooks           re-execute all three notebooks in fast mode (reads committed tables; ~20 seconds)
#   make notebooks-full      re-execute all three notebooks recomputing everything from the 1,800 predicted structures
#   make figures             redraw the eight main figures into figures/ (needs rsvg-convert for PNG)
#   make all                 rebuild every table and figure of pocket_study/ and cross_study/ (~15 minutes)
#   make check-reproducible  compare generated outputs against the SHA-256 manifests
#
# Python: automatically uses ./.venv/bin/python if present, otherwise `python` from PATH.
# Override with e.g. `make PY=/path/to/python all`.
PY ?= $(if $(wildcard $(CURDIR)/.venv/bin/python),$(CURDIR)/.venv/bin/python,python)
NB_TIMEOUT ?= 1800
NOTEBOOKS = notebooks/00_data_prep_and_predictions.ipynb notebooks/01_benchmark_and_sampling.ipynb notebooks/02_warning_model_and_selection.ipynb

.DEFAULT_GOAL := help
.PHONY: help all pocket cross figures notebooks notebooks-full check-reproducible reproduce clean

help:  ## show this list
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-20s %s\n", $$1, $$2}'

all: pocket cross figures  ## rebuild every result of pocket_study/, cross_study/, and figures/ from committed data

pocket:  ## pocket_study: features, warning model, 8-run grid, Top-2 selection, study figures (~9 minutes)
	$(MAKE) -C pocket_study PY=$(PY) all

cross:  ## cross_study: features, warning scores, tables t1..t10, study figures (~2 minutes)
	$(MAKE) -C cross_study PY=$(PY) all

figures:  ## redraw the eight main figures into figures/ (PNG needs rsvg-convert)
	$(PY) figures/make_figures.py

notebooks:  ## re-execute all three notebooks in place, fast mode (committed tables; ~20 seconds)
	NB_RECOMPUTE=0 $(PY) -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=$(NB_TIMEOUT) $(NOTEBOOKS)

notebooks-full:  ## re-execute all three notebooks recomputing everything from the 1,800 predicted structures
	NB_RECOMPUTE=1 $(PY) -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 $(NOTEBOOKS)

check-reproducible:  ## compare every generated file of both studies with its SHA-256 manifest (rebuilds nothing)
	$(MAKE) -C pocket_study PY=$(PY) check-reproducible
	$(MAKE) -C cross_study PY=$(PY) check-reproducible

reproduce:  ## cross_study only: rebuild into a temporary directory and compare with the manifest (results/ untouched)
	$(MAKE) -C cross_study PY=$(PY) reproduce

clean:  ## remove __pycache__ directories everywhere
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
