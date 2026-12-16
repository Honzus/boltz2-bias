# Reproduce every analysis of pocket_study from the scored Boltz-2 outputs (CPU only).
# Usage: make help | make all        (pick another interpreter with  make PY=/path/to/python all)
# Note: `python` must be Python 3.12 with the root requirements.txt installed.
PY ?= python
export PYTHONPATH := .

ARMS := scale15 scale12 msa32_scale15 msa32_scale12 \
        seed1_msa256_scale15 seed1_msa256_scale12 seed1_msa32_scale15 seed1_msa32_scale12

.DEFAULT_GOAL := help
.PHONY: help all score features train analyze supplementary pose_features grid_analyze select_top2 \
        figures check-reproducible clean

help:  ## show this list
	@grep -E '^[a-zA-Z0-9_-]+:.*## ' $(MAKEFILE_LIST) | sed -E 's/^([a-zA-Z0-9_-]+):.*## /\1\t/' | awk -F'\t' '{printf "  %-20s %s\n", $$1, $$2}'

all: features train analyze supplementary pose_features grid_analyze select_top2 figures  ## run the whole analysis pipeline

score:  ## re-score all 8 arms from runs/ against the crystals -> data/scores/scores_<arm>.csv
	for arm in $(ARMS); do \
	  $(PY) -m analysis.score_samples runs/$$arm data/scores/scores_$$arm.csv --arm $$arm || exit 1; \
	done

features:  ## zero-leakage pocket features from the predictions -> results/features_bound.csv
	$(PY) -m pocket_warning.features --arm-dir scale15=runs/scale15 --arm-dir scale12=runs/scale12 --cases-csv data/cases.csv --output results/features_bound.csv

train:  ## leave-one-protein-out pocket-warning model -> results/pocket_warning/
	$(PY) -m pocket_warning.train_eval --features results/features_bound.csv --scores data/scores/scores_scale15.csv data/scores/scores_scale12.csv --out-dir results/pocket_warning

analyze:  ## main step_scale 1.5 vs 1.2 comparison -> results/benchmark/
	$(PY) -m analysis.analyze_benchmark --scale15 data/scores/scores_scale15.csv --scale12 data/scores/scores_scale12.csv --heldout-ml results/pocket_warning/heldout_risk_scores.csv --out-dir results/benchmark

supplementary:  ## paired tests, geometry and robustness checks -> results/supplementary/ (SUPP_FLAGS=... to pass options)
	$(PY) -m analysis.supplementary.run_all $(SUPP_FLAGS)

pose_features:  ## extra zero-leakage features (clash overlap, ligand peer RMSD), 5- and 6-feature warning models -> results/supplementary/pose_features_*
	$(PY) -m analysis.supplementary.pose_features

grid_analyze:  ## 2x2 MSA depth x step_scale grid over 8 arms -> results/msa_grid/
	$(PY) -m analysis.analyze_msa_grid

select_top2:  ## zero-leakage Top-2 diversity selection -> results/selection_top2/
	$(PY) -m analysis.select_top2

figures:  ## SVG/PNG figures -> results/figures/ (PNG needs rsvg-convert)
	$(PY) -m analysis.make_figures
	$(PY) -m analysis.make_grid_figures

check-reproducible:  ## compare generated files against results/MANIFEST.sha256
	$(PY) -m analysis.check_reproducible

clean:  ## remove __pycache__ directories
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
