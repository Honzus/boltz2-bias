#!/bin/bash
# Set 1 (Part 2 of the plan): expand every LIT-PCBA target to all its X-ray PDB entries, one run at a time.
# For each target: prefetch the mmCIFs, run the unchanged pipeline (scripts/run_expansion.sh, --all), then the
# post-hoc pocket extras (volume, contacts, disorder). A failure is recorded in $IFIT/logs/SET1_status.tsv and the
# loop goes on to the next target; nothing is worked around. Build the table afterwards with
#   uv run python scripts/set1_litpcba_table.py
# Usage (from the repository root):  nohup bash scripts/run_set1_litpcba.sh [TARGET ...] > $IFIT/logs/SET1.out 2>&1 &
# EXP_MAPK1 and EXP_ESR1 were run earlier (pre-meeting extras, slurm/expansion_targets.tsv, commit b790736); only
# their pocket extras are added here.
set -u
# Cluster entry point: the data tree and the uv cache are the CIIRC clara paths unless they are already exported.
# Elsewhere export IFIT (and UV_CACHE_DIR) before the run; every other path in this file is repository-relative.
IFIT=${IFIT:-/mnt/home_lustre/richtj28/ifit}
export UV_CACHE_DIR=${UV_CACHE_DIR:-/mnt/home_lustre/richtj28/uv-cache}
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
LIG=data/ref/litpcba_ligands
STATUS=$IFIT/logs/SET1_status.tsv

# name  uniprot  reference mol2 (the LIT-PCBA template ligand that defines each site; target list as in
# scripts/set1_litpcba_table.py); small targets first, TP53/PPARG last.
TARGETS=(
  "OPRK1          P41145 OPRK1/6b73_ligand.mol2"
  "KAT2A          Q92830 KAT2A/5h84_ligand.mol2"
  "KAT2A_BRD      Q92830 KAT2A/5mlj_ligand.mol2"
  "FEN1           P39748 FEN1/5fv7_ligand.mol2"
  "ALDH1          P00352 ALDH1/4wp7_ligand.mol2"
  "ALDH1_5L2OSITE P00352 ALDH1/5l2o_ligand.mol2"
  "MTORC1_FRB     P42345 MTORC1/1fap_ligand.mol2"
  "MTORC1_kinase  P42345 MTORC1/4jsx_ligand.mol2"
  "ADRB2          P07550 ADRB2/3p0g_ligand.mol2"
  "VDR            P11473 VDR/3a2i_ligand.mol2"
  "PKM2           P14618 PKM2/3gr4_ligand.mol2"
  "GBA            P04062 GBA/2v3d_ligand.mol2"
  "IDH1           O75874 IDH1/5tqh_ligand.mol2"
  "IDH1_site2     O75874 IDH1/4i3l_ligand.mol2"
  "TP53           P04637 TP53/2vuk_ligand.mol2"
  "PPARG          P37231 PPARG/2p4y_ligand.mol2"
)

want() { [ $# -eq 0 ] && return 0; local t; for t in "${SELECT[@]}"; do [ "$t" = "$1" ] && return 0; done; return 1; }
SELECT=("$@")
record() { printf '%s\t%s\t%s\t%s\n' "$(date -Is)" "$1" "$2" "$3" >> "$STATUS"; }

extras() {  # pocket extras on one finished result folder
  local name=$1
  nice -n 10 uv run python scripts/pocket_extras.py --result-dir "$IFIT/results/$name" --cache-dir "$IFIT/raw" \
      --workers 4 > "$IFIT/logs/pocket_extras_$name.log" 2>&1
  record "$name" extras $?
}

for line in "${TARGETS[@]}"; do
  read -r t acc mol2 <<< "$line"
  if [ ${#SELECT[@]} -gt 0 ] && ! want "$t" "${SELECT[@]}"; then continue; fi
  name=EXP_$t
  echo "=== $name ($acc, $mol2) $(date -Is)"
  nice -n 10 uv run python scripts/prefetch_entries.py --name "$name" --uniprot "$acc" --ref-mol2 "$LIG/$mol2" \
      --cache-dir "$IFIT/raw" --log-dir "$IFIT/logs" > "$IFIT/logs/prefetch_$name.out" 2>&1
  record "$name" prefetch $?
  bash scripts/run_expansion.sh "$name" "$acc" --ref-mol2 "$LIG/$mol2"
  rc=$?
  record "$name" pipeline $rc
  if [ $rc -eq 0 ]; then extras "$name"; fi
done

# Earlier expansions: add the pocket extras only where they are missing.
for name in EXP_MAPK1 EXP_ESR1; do
  if [ ${#SELECT[@]} -gt 0 ] && ! want "${name#EXP_}" "${SELECT[@]}"; then continue; fi
  if [ ! -f "$IFIT/results/$name/volume.csv" ]; then echo "=== extras $name $(date -Is)"; extras "$name"; fi
done
echo "=== all done $(date -Is)"
