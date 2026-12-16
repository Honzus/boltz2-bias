#!/bin/bash
# Re-run Stage 1 from the top: the 33 target runs, the pocket extras, and the five table/figure scripts.
#
# Origin: this is the Stage 1 half (function run_stage1, lines 35-50) of the upstream driver
# scripts/rerun_all.sh in https://github.com/floribau/ml-project2 (branch stage3, an untracked file in the
# working tree of 2026-12-06; see SOURCE.md). Three changes: the final step
# "uv run python scripts/build_benchmark.py --out data/benchmark --force" is left out, because that script and
# the Stage 3 package it builds were not copied; the argument parsing is reduced to --workers; and the banner
# line no longer mentions the benchmark package.
#
# IFIT must be exported before running: it is the root of the large data tree (raw/ mmCIF cache, results/ run
# folders, logs/). The two set launchers fall back to a cluster path when it is unset, so the script refuses to
# start without it. Every run needs network access (RCSB search and metadata, PDBe mmCIF downloads, RCSB CCD
# SMILES); see README.md, "Running one target from scratch". Sequential runtime of the 33 runs was about 67
# minutes with 4 threads on the upstream cluster, plus the pocket extras.
#
# Usage (from the screen_study folder, after `uv sync`):
#   export IFIT=/path/to/data/tree
#   bash scripts/rerun_stage1.sh [--workers N]      # N = worker processes for pocket_extras.py, default 8
set -euo pipefail

WORKERS="${WORKERS:-8}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --workers) WORKERS="$2"; shift 2 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done

unset VIRTUAL_ENV || true

: "${IFIT:?Export IFIT before running Stage 1}"
echo "=== [STAGE 1] Full target pipeline, pocket extras and tables ==="
bash scripts/run_set1_litpcba.sh
bash scripts/run_set2_literature.sh
for d in "$IFIT"/results/EXP_* "$IFIT"/results/LIT_* "$IFIT"/results/KREF_*; do
    [[ -d "$d" ]] || continue
    uv run python scripts/pocket_extras.py --result-dir "$d" --cache-dir "$IFIT/raw" --workers "$WORKERS"
done
uv run python scripts/set_comparison.py --results "$IFIT/results"
uv run python scripts/annotation_check.py --results "$IFIT/results"
uv run python scripts/expansion_compare.py --exp-root "$IFIT/results"
uv run python scripts/final_verdicts.py --results "$IFIT/results"
uv run python scripts/stage1_supplement.py --results "$IFIT/results"
