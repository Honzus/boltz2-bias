#!/bin/bash
# One expansion run (login node or inside slurm/run_target.sbatch). Writes $IFIT/results/<NAME>/ (+ command.txt)
# and $IFIT/logs/<NAME>.{out,time} (/usr/bin/time -v: wall time, peak RSS).
#   bash scripts/run_expansion.sh EXP_MAPK1 P28482 --ref-mol2 data/ref/litpcba_ligands/MAPK1/4qte_ligand.mol2 [extra args]
set -euo pipefail
NAME=$1; ACC=$2; REF_FLAG=$3; REF_VALUE=$4; shift 4
# Export IFIT=/path/to/data/tree before running (holds raw/, results/, logs/).
: "${IFIT:?Export IFIT=/path/to/data/tree before running (see root README.md)}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-4}
cmd=(uv run python scripts/run_target.py --name "$NAME" --uniprot "$ACC" --all "$REF_FLAG" "$REF_VALUE"
     --cutoffs 4 5 6 --cache-dir "$IFIT/raw" --out-dir "$IFIT/results" "$@")
mkdir -p "$IFIT/raw" "$IFIT/results/$NAME" "$IFIT/logs"
echo "${cmd[*]}" > "$IFIT/results/$NAME/command.txt"
echo "git $(git rev-parse --short HEAD) host $(hostname) start $(date -Is)" >> "$IFIT/results/$NAME/command.txt"
nice -n 10 /usr/bin/time -v -o "$IFIT/logs/$NAME.time" "${cmd[@]}" > "$IFIT/logs/$NAME.out" 2>&1
