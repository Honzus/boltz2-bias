#!/bin/bash
# Array job: one row of slurm/expansion_targets.tsv per task (row 1 = first non-comment line).
#   sbatch $SITE --array=1-3 slurm/run_target.sbatch    # all targets   ($SITE = the account/partition/log options
#   sbatch $SITE --array=1 slurm/run_target.sbatch      # MAPK1 only     of the paragraph below)
# CIIRC clara: GPU-only partitions, so this asks for CPUs only (no --gres). Entries must be pre-downloaded with
# scripts/prefetch_entries.py (run_target.py still calls RCSB Search/GraphQL at run time).
#
# The account, the partition and the log file are deliberately NOT #SBATCH lines: a #SBATCH line cannot read a
# variable, so one would pin one site's values. sbatch takes all three from the environment (SBATCH_ACCOUNT,
# SBATCH_PARTITION, SBATCH_OUTPUT; "INPUT ENVIRONMENT VARIABLES" in man sbatch) or from its command line, e.g.
#   export SBATCH_ACCOUNT=ciirc SBATCH_PARTITION=l40s SBATCH_OUTPUT=$IFIT/logs/slurm_%x_%A_%a.out
# The exact invocation on CIIRC clara is therefore
#   sbatch --account=ciirc --partition=l40s \
#          --output=/mnt/home_lustre/richtj28/ifit/logs/slurm_%x_%A_%a.out --array=1-3 slurm/run_target.sbatch
# With none of them set, SLURM picks the cluster's default account and partition and writes slurm-%A_%a.out into
# the directory sbatch was run from.
#SBATCH --job-name=ifit-exp
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
set -euo pipefail
# CIIRC clara paths, used unless they are already exported (data tree, checkout, uv cache).
IFIT=${IFIT:-/mnt/home_lustre/richtj28/ifit}
REPO=${REPO:-/mnt/home_lustre/richtj28/ml-project2}
export UV_CACHE_DIR=${UV_CACHE_DIR:-/mnt/home_lustre/richtj28/uv-cache}
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
cd "$REPO"
row=$(grep -v '^#' slurm/expansion_targets.tsv | sed -n "${SLURM_ARRAY_TASK_ID}p")
IFS=$'\t' read -r NAME ACC REF_FLAG REF_VALUE <<< "$row"
exec bash scripts/run_expansion.sh "$NAME" "$ACC" "$REF_FLAG" "$REF_VALUE"
