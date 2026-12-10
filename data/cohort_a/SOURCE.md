# Cohort A inputs (copied from `ml-project2-2`)

## What these files are

Cohort A is a controlled experiment on 15 proteins. For each protein there are three crystal
structures with the same sequence: the empty protein (`apo`) and the protein bound to two different
ligands (`A` and `B`). The structure predictor Boltz-2 was run on each of these 45 inputs and
produced 5 predicted structures per input, under two sampler settings called arms:
`scale15` (`step_scale` 1.5, the default) and `scale12` (`step_scale` 1.2).

This directory holds only the part of that experiment that this repository reads.

| Local file | Content |
|---|---|
| `cases.csv` | One row per protein (15 rows): the three crystal structures (PDB IDs), the two ligands and the pocket residues. |
| `reference_origins.csv` | One row per crystal structure (45 rows): PDB ID and download link. Kept as a record; no code reads it. |
| `scores/scores_scale15.csv`, `scores/scores_scale12.csv` | One row per predicted structure (225 rows per arm = 15 proteins x 3 inputs x 5 samples): Boltz confidence values and the distance (RMSD) of the predicted pocket from each crystal structure. These distances are the ground truth used to evaluate predictions. |
| `features_bound.csv` | Upstream's own features of the 300 ligand-bound predictions. Read only by a test, which checks that this repository computes the same values. |
| `heldout_risk_scores.csv` | Upstream's warning-model scores for the same 300 predictions. Kept as a record; no code reads it. |
| `master_comparison_table.csv` | Upstream's summary of how many inputs are predicted accurately under each way of choosing among the 5 samples (8 rows). |
| `predictions/<arm>/<PROTEIN>_<A or B>/` | The predicted structures for the 30 ligand-bound inputs of each arm: 5 structure files (`*_model_0.cif` to `*_model_4.cif`, mmCIF format) and 5 Boltz confidence files (`confidence_*_model_N.json`) per input. 30 inputs x 2 arms x 10 files = 600 files. |

Not copied, because nothing here reads them: predictions for the `apo` inputs, the `.npz` arrays
next to each prediction, the crystal structures, the sequence alignments, and upstream's six
other arms.

## Where they come from

- Upstream repository: `ml-project2-2` (origin remote `https://github.com/Honzus/ml-project2-new`).
- Copied on 2026-12-10 from branch `cleanup/publication` at commit
  `40ec73ecd0c0238cdced1d5dcde003ab85345ea4`, with a clean working tree. That branch was local
  (not pushed) at the time of the copy.
- Every file is byte-identical to the same file in commit
  `0d522bafb150e0a8558fa44d8a8b55421145080c`, which is pushed (`origin/main`). In that commit the
  files had their original paths, listed in the last column below. This was verified at the time
  of the copy: the 7 tables have the SHA-256 checksums that this repository recorded on
  2026-12-07, and the 600 prediction files were compared byte by byte with `git archive 0d522ba`.
- The copy is made by `python -m combined_study.sync_inputs`, whose `PATH_MAP` is the
  authoritative version of the table below. Checksums of all files are in `data/MANIFEST.sha256`
  (`make check-inputs`).

| Upstream path (commit `40ec73e`) | Local path under `data/cohort_a/` | Original path (commit `0d522ba`) |
|---|---|---|
| `data/cases.csv` | `cases.csv` | `cases.csv` |
| `data/reference_origins.csv` | `reference_origins.csv` | `reference_origins.csv` |
| `data/scores/scores_scale15.csv` | `scores/scores_scale15.csv` | `scores_scale15.csv` |
| `data/scores/scores_scale12.csv` | `scores/scores_scale12.csv` | `scores_scale12.csv` |
| `results/features_bound.csv` | `features_bound.csv` | `results/features_bound.csv` |
| `results/pocket_warning/heldout_risk_scores.csv` | `heldout_risk_scores.csv` | `results/pocket_warning/heldout_risk_scores.csv` |
| `results/benchmark/master_comparison_table.csv` | `master_comparison_table.csv` | `results/benchmark/master_comparison_table.csv` |
| `runs/scale15/boltz_results_inputs/predictions/<PROTEIN>_<A or B>/*.cif` and `confidence_*.json` | `predictions/scale15/<PROTEIN>_<A or B>/` (same file names) | same as upstream path |
| `runs/scale12/boltz_results_inputs/predictions/<PROTEIN>_<A or B>/*.cif` and `confidence_*.json` | `predictions/scale12/<PROTEIN>_<A or B>/` (same file names) | same as upstream path |

The column `model_file` in the upstream tables, and in this repository's `t6` table, names each
predicted structure by its upstream path inside one arm
(`boltz_results_inputs/predictions/<PROTEIN>_<A or B>/<file>.cif`), not by its local path.
