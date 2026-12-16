#!/bin/bash
# Set 2 (Part 3 of the plan): run every verified literature target plus the kinase references through the same
# unchanged pipeline as set 1 (scripts/run_expansion.sh, --all, cutoffs 4 5 6), one run at a time.
# For each target: prefetch the mmCIFs, run the pipeline, then the post-hoc pocket extras (volume, contacts,
# disorder). A failure is recorded in $IFIT/logs/SET2_status.tsv and the loop goes on; nothing is worked around.
# Targets come from data/ref/literature_targets.csv (name, uniprot, ref_ligand) as LIT_<name>; the kinase reference
# re-runs are KREF_EGFR and KREF_MK14 (ABL1 is EXP_ABL1 from the earlier expansion). Build the table afterwards with
#   uv run python scripts/set2_literature_table.py
# Usage (from the repository root):  nohup bash scripts/run_set2_literature.sh [NAME ...] > $IFIT/logs/SET2.out 2>&1 &
# (This is the launcher form of the queue that produced the LIT_* / KREF_* folders on 2026-11-10; the exact command of
# every run is in its folder's command.txt.)
set -u
# Cluster entry point: the data tree and the uv cache are the CIIRC clara paths unless they are already exported.
# Elsewhere export IFIT (and UV_CACHE_DIR) before the run; every other path in this file is repository-relative.
IFIT=${IFIT:-/mnt/home_lustre/richtj28/ifit}
export UV_CACHE_DIR=${UV_CACHE_DIR:-/mnt/home_lustre/richtj28/uv-cache}
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
STATUS=$IFIT/logs/SET2_status.tsv

TARGETS=()
while IFS=$'\t' read -r name acc ref; do TARGETS+=("LIT_$name $acc $ref"); done < <(
  uv run python -c "
import pandas as pd
for r in pd.read_csv('data/ref/literature_targets.csv').itertuples():
    print(f'{r.name}\t{r.uniprot}\t{r.ref_ligand}')")
TARGETS+=("KREF_EGFR P00533 3POZ:03P" "KREF_MK14 Q16539 3KQ7:KQ7")

SELECT=("$@")
want() { [ ${#SELECT[@]} -eq 0 ] && return 0; local t; for t in "${SELECT[@]}"; do [ "$t" = "$1" ] && return 0; done; return 1; }
record() { printf '%s\t%s\t%s\t%s\n' "$(date -Is)" "$1" "$2" "$3" >> "$STATUS"; }

for line in "${TARGETS[@]}"; do
  read -r name acc ref <<< "$line"
  want "$name" || continue
  echo "=== $name ($acc, $ref) $(date -Is)"
  nice -n 10 uv run python scripts/prefetch_entries.py --name "$name" --uniprot "$acc" --ref-ligand "$ref" \
      --cache-dir "$IFIT/raw" --log-dir "$IFIT/logs" > "$IFIT/logs/prefetch_$name.out" 2>&1
  record "$name" prefetch $?
  bash scripts/run_expansion.sh "$name" "$acc" --ref-ligand "$ref"
  rc=$?
  record "$name" pipeline $rc
  if [ $rc -eq 0 ]; then
    nice -n 10 uv run python scripts/pocket_extras.py --result-dir "$IFIT/results/$name" --cache-dir "$IFIT/raw" \
        --workers 4 > "$IFIT/logs/pocket_extras_$name.log" 2>&1
    record "$name" extras $?
  fi
done
echo "=== all done $(date -Is)"
