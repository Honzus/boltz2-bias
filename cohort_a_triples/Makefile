# Reproduce every analysis in this repository from the scored Boltz-2 outputs.
# Usage: make all            (uses the environment in PY; override with  make PY=python all)
PY ?= /home/richtj28/boltz-env/bin/python
export PYTHONPATH := .

.PHONY: all provenance features train analyze supplementary figures test verify clean

all: provenance features train analyze supplementary figures verify

provenance:
	$(PY) scripts/collect_provenance.py

score:
	$(PY) scripts/score_samples.py runs/scale15 scores_scale15.csv --arm scale15
	$(PY) scripts/score_samples.py runs/scale12 scores_scale12.csv --arm scale12

features:
	$(PY) -m pocket_warning.features --arm-dir scale15=runs/scale15 --arm-dir scale12=runs/scale12 --cases-csv cases.csv --output results/features_bound.csv

train:
	$(PY) -m pocket_warning.train_eval --features results/features_bound.csv --scores scores_scale15.csv scores_scale12.csv --out-dir results/pocket_warning

analyze:
	$(PY) scripts/analyze_benchmark.py --scale15 scores_scale15.csv --scale12 scores_scale12.csv --heldout-ml results/pocket_warning/heldout_risk_scores.csv --out-dir results/benchmark

supplementary:
	$(PY) -m scripts.supplementary.run_all $(SUPP_FLAGS)

figures:
	$(PY) scripts/make_figures.py

test:
	$(PY) pocket_warning/test_features.py
	$(PY) pocket_warning/test_pipeline.py

verify: test
	$(PY) scripts/check_report_claims.py

reports:
	$(PY) audit/apply_report_corrections.py

clean:
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
