# Cohort A inputs (copied from `ml-project2-2`)

## What these files are

Cohort A is a controlled experiment on 15 proteins. For each protein there are three crystal
structures with the same sequence: the empty protein (`apo`) and the protein bound to two different
ligands (`A` and `B`). The structure predictor Boltz-2 was run on each of these 45 inputs and
produced 5 predicted structures per input. One run over all 45 inputs with fixed settings is
called an arm. Two arms are copied here: `scale15` (`step_scale` 1.5, the default) and `scale12`
(`step_scale` 1.2), both with random seed 0 and with MSAs of 256 sequences (an MSA, multiple
sequence alignment, is a list of related protein sequences that Boltz-2 reads as extra input).
Upstream has six more arms: the same runs with a second seed, and runs with MSAs cut to 32
sequences. That makes 8 arms and 1,800 predicted structures upstream.

This directory holds only the part of that experiment that this repository reads, plus three
small summary tables of all 8 arms (`upstream_summaries/`).

| Local file | Content |
|---|---|
| `cases.csv` | One row per protein (15 rows): the three crystal structures (PDB IDs), the two ligands and the pocket residues. |
| `reference_origins.csv` | One row per crystal structure (45 rows): PDB ID and download link. Kept as a record; no code reads it. |
| `scores/scores_scale15.csv`, `scores/scores_scale12.csv` | One row per predicted structure (225 rows per arm = 15 proteins x 3 inputs x 5 samples): Boltz confidence values and the distance (RMSD) of the predicted pocket from each crystal structure. These distances are the ground truth used to evaluate predictions. |
| `features_bound.csv` | Upstream's own features of the 300 ligand-bound predictions. Read only by a test, which checks that this repository computes the same values. |
| `heldout_risk_scores.csv` | Upstream's warning-model scores for the same 300 predictions. Kept as a record; no code reads it. |
| `master_comparison_table.csv` | Upstream's summary of how many inputs are predicted accurately under each way of choosing among the 5 samples (8 rows). |
| `predictions/<arm>/<PROTEIN>_<A or B>/` | The predicted structures for the 30 ligand-bound inputs of each arm: 5 structure files (`*_model_0.cif` to `*_model_4.cif`, mmCIF format) and 5 Boltz confidence files (`confidence_*_model_N.json`) per input. 30 inputs x 2 arms x 10 files = 600 files. |
| `upstream_summaries/grid_master_table.csv` | One row per upstream arm (8 rows): seed, MSA depth, `step_scale`, and summary numbers of that arm, for example the spread of the 5 samples and how many inputs are predicted accurately. |
| `upstream_summaries/grid_persistent_misses_audit.csv` | One row for each of the 9 ligand-bound inputs that have no accurate sample in both arms copied here: the number of accurate samples and the best pocket distance (RMSD) in each of the 8 upstream arms. |
| `upstream_summaries/top2_pooled_tests.csv` | Upstream's comparison of ways to keep two of the 5 samples of an input (12 rows: seed 0, seed 1 and all 8 arms, four comparisons each). |

The three tables in `upstream_summaries/` were added on 2026-12-10. No pipeline step reads them
and no table or figure of this repository is computed from them. Only the claim checker
(`make verify`) reads them: it checks the upstream numbers that `README.md`, `REPORT.md` and
`docs/GLOSSARY.md` quote about the six arms that are not analysed here.

Not copied, because nothing here reads them: predictions for the `apo` inputs, the `.npz` arrays
next to each prediction, the crystal structures, the sequence alignments, and the predictions and
score tables of upstream's six other arms.

## Where they come from

- Upstream repository: `ml-project2-2` (origin remote `https://github.com/Honzus/ml-project2-new`).
- Copied on 2026-12-10 from commit `5d0d1720abe5e56602b1e46290f8cf01bb9715e8`, with a clean
  working tree. This commit is on the upstream branch `cleanup/publication`. That branch was
  local (not pushed) at the time of the copy.
- An earlier copy on the same day came from commit `40ec73ecd0c0238cdced1d5dcde003ab85345ea4` of
  the same branch. The 607 files of that copy came out byte-identical again from `5d0d172`.
- Every file is byte-identical to the same file in commit
  `0d522bafb150e0a8558fa44d8a8b55421145080c`, which is pushed (`origin/main`). In that commit
  some of the files had other paths, listed in the last column below. This was verified at the
  time of the copy: all 10 tables and all 600 prediction files were compared byte by byte with
  `git archive 0d522ba`. The 7 tables of the earlier copy also have the SHA-256 checksums that
  this repository recorded on 2026-12-07.
- The copy is made by `python -m combined_study.sync_inputs`, whose `PATH_MAP` is the
  authoritative version of the table below. Checksums of all files are in `data/MANIFEST.sha256`
  (`make check-inputs`).

| Upstream path (commit `5d0d172`) | Local path under `data/cohort_a/` | Original path (commit `0d522ba`) |
|---|---|---|
| `data/cases.csv` | `cases.csv` | `cases.csv` |
| `data/reference_origins.csv` | `reference_origins.csv` | `reference_origins.csv` |
| `data/scores/scores_scale15.csv` | `scores/scores_scale15.csv` | `scores_scale15.csv` |
| `data/scores/scores_scale12.csv` | `scores/scores_scale12.csv` | `scores_scale12.csv` |
| `results/features_bound.csv` | `features_bound.csv` | `results/features_bound.csv` |
| `results/pocket_warning/heldout_risk_scores.csv` | `heldout_risk_scores.csv` | `results/pocket_warning/heldout_risk_scores.csv` |
| `results/benchmark/master_comparison_table.csv` | `master_comparison_table.csv` | `results/benchmark/master_comparison_table.csv` |
| `results/msa_grid/grid_master_table.csv` | `upstream_summaries/grid_master_table.csv` | same as upstream path |
| `results/msa_grid/grid_persistent_misses_audit.csv` | `upstream_summaries/grid_persistent_misses_audit.csv` | same as upstream path |
| `results/selection_top2/top2_pooled_tests.csv` | `upstream_summaries/top2_pooled_tests.csv` | same as upstream path |
| `runs/scale15/boltz_results_inputs/predictions/<PROTEIN>_<A or B>/*.cif` and `confidence_*.json` | `predictions/scale15/<PROTEIN>_<A or B>/` (same file names) | same as upstream path |
| `runs/scale12/boltz_results_inputs/predictions/<PROTEIN>_<A or B>/*.cif` and `confidence_*.json` | `predictions/scale12/<PROTEIN>_<A or B>/` (same file names) | same as upstream path |

The column `model_file` in the upstream tables, and in this repository's `t6` table, names each
predicted structure by its upstream path inside one arm
(`boltz_results_inputs/predictions/<PROTEIN>_<A or B>/<file>.cif`), not by its local path.
