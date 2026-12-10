# Pipeline guide

This guide walks through the pipeline step by step, for someone who wants to understand or change it. Terms are defined in [GLOSSARY.md](GLOSSARY.md). Run everything from the repository root. The Makefile sets `PYTHONPATH=.` for you, and `python -m combined_study.<module>` run from the repository root also finds the package without it. Use `PY=/path/to/python` with make to pick an interpreter; `python` must be Python 3.12 with `requirements.txt` installed. Run `make help` for the list of targets.

```
data/cohort_a/predictions/ --make features--> t6
t6 + data/cohort_a/scores/ --make evaluate--> t7, t8, bound300_oof_predictions.csv
bound300_oof_predictions.csv --make robustness--> t9, t10
data/cohort_a/ + data/cohort_b/tables/ + bound300_oof_predictions.csv --make tables--> t1..t5
results/tables/ + data/cohort_b/tables/ --make figures--> results/figures/fig1..fig6
results/ --make check-reproducible--> compared with results/MANIFEST.sha256
data/ --make reproduce--> everything rebuilt in a temporary directory, compared with results/MANIFEST.sha256
```

`make all` runs the steps inputs, features, evaluate, robustness, tables and figures, in that order, in one Python process. It takes about 2 minutes on a CPU. It does not run the tests or the checks of steps 7 to 9. There is no GPU step: Boltz-2 was run in the upstream studies, and its predictions are inputs here.

The pipeline steps 2 to 6 are run through one entry point, `combined_study/run_all.py`. Their five modules (`clash_features`, `warning_evaluation`, `robustness`, `cross_study_tables`, `figures`) have no command line of their own. The maintenance and checking scripts of steps 0, 1, 8 and 9 (`sync_inputs`, `check_reproducible`, `check_report_claims`) are run directly with `python -m`. A step that needs a table from an earlier step takes it from memory when both run in the same command, and otherwise reads the CSV file from the output directory. So a single step works once the earlier steps have been run into the same directory.

## 0. Where the inputs come from (maintainers only)

- Purpose: copy the files this study needs from checkouts of the two upstream repositories into `data/`. You do not need this to reproduce the study, because `data/` is committed.
- Make target: none. Command: `python -m combined_study.sync_inputs` (expects the upstream repositories `ml-project2-2` and `ml-project2` next to this one), or with `--cohort-a PATH --cohort-b PATH`.
- Module: `combined_study/sync_inputs.py`.
- Inputs: a checkout of `ml-project2-2` (Cohort A) and of `ml-project2` (Cohort B).
- Outputs: `data/cohort_a/...`, `data/cohort_b/tables/...` and `data/MANIFEST.sha256`. Nothing is written outside this repository.
- What and why: `PATH_MAP` in the module is the one list that says where each input comes from, as (source, upstream path, local path). The copy is plain file copying. Afterwards the script rewrites the input manifest. The two files `data/cohort_a/SOURCE.md` and `data/cohort_b/SOURCE.md` record the upstream commit and the original path of every file, and what was not copied.
- By hand: the script does not write the two `SOURCE.md` files. After a sync, update the upstream commit and the date of the copy in both, then run the script again so that the manifest holds their new checksums. The script does not delete files either. If `data/` holds a file that `PATH_MAP` does not produce, it stops before copying anything and lists the file.
- Note: the Cohort B tables are not committed upstream. The copy in `data/cohort_b/tables/` is their only versioned copy.
- Note: `data/cohort_a/upstream_summaries/` holds three summary tables of all 8 arms of the upstream Cohort A study. No pipeline step (steps 2 to 6) reads them. They are read only in step 9, to check the upstream numbers that the documents quote about the six arms not analysed here.

## 1. Check the inputs

- Purpose: stop early if an input file is missing or has changed.
- Make target: `make check-inputs` (prints the list of differences). `make all` runs the same comparison as its first step. Both stop if a file is changed, missing, or present under `data/` but not listed in the manifest.
- Commands: `python -m combined_study.check_reproducible --inputs`, or `python -m combined_study.run_all --only inputs`.
- Modules: `combined_study/check_reproducible.py`, `combined_study/checksums.py`; `step_inputs` in `combined_study/run_all.py`.
- Inputs: every file under `data/`, and `data/MANIFEST.sha256`.
- Outputs: none.
- What and why: each file is hashed with SHA-256 and compared with the manifest. Every result depends on the inputs, so a changed input would silently change the tables.

## 2. Features

- Purpose: turn each of the 300 ligand-bound Cohort A predictions into one row of features, using the predicted structure alone.
- Make target: `make features`. Command: `python -m combined_study.run_all --only features`.
- Module: `combined_study/clash_features.py` (run_all calls `extract_bound_physics_features`).
- Inputs: `data/cohort_a/predictions/<arm>/<PROTEIN>_<A or B>/<job>_model_<0..4>.cif` and, next to each, `confidence_<job>_model_<0..4>.json`.
- Output: `results/tables/t6_bound300_physics_features.csv`, 300 rows.
- What it computes:
  - From the confidence file: `confidence_score` and `ligand_iptm`.
  - From the structure file: the protein and ligand heavy atoms. The pocket is the set of residues with an atom within 5 Å of the ligand. `local_pocket_plddt` is the mean pLDDT of these residues.
  - Clash features: all protein-ligand atom distances are computed. An atom pair overlaps if its distance is below 0.75 x the sum of the two van der Waals radii (the PoseBusters rule). The largest overlap is `max_vdw_overlap_A`. Above 0 sets `posebusters_clash_flag`; at least 0.25 Å sets `severe_clash_flag`.
  - Agreement among the 5 samples of an input: every pair of samples is aligned on the Cα atoms outside the pocket (Kabsch alignment). The RMSD of the pocket Cα atoms and of the ligand atoms is measured. Each sample gets the median over its 4 peers: `peer_pocket_rmsd_median` and `peer_ligand_rmsd_median_A`.
- Why: a warning method may only use what is known at prediction time. If a feature used the crystal structure, the method would look better than it can be in practice. The module therefore opens predicted files only. One test scans its source for forbidden imports and names, and another records the files it opens when it runs (step 7).
- Read: `parse_predicted_cif`, `compute_steric_metrics`, `peer_rmsds`, `compute_group_peer_metrics`, `featurize_job`.

Columns of `t6`:

| Column | Meaning |
|---|---|
| `protein`, `state`, `job`, `arm`, `rank` | Which sample: protein, ligand (`A` or `B`), input name, arm, Boltz rank 0 to 4 |
| `model_file` | The structure file, named by its path in the upstream run directory |
| `confidence_score`, `ligand_iptm` | Boltz-2's own confidence values (0 to 1) |
| `local_pocket_plddt` | Mean pLDDT of the pocket residues (0 to 100) |
| `peer_pocket_rmsd_median` | Median pocket RMSD to the other 4 samples of the input (Å) |
| `min_interatomic_dist_A` | Smallest protein-ligand atom distance (Å) |
| `n_clashes_lt_2p0A` | Number of protein-ligand atom pairs closer than 2.0 Å |
| `max_vdw_overlap_A` | Largest van der Waals overlap (Å); 0 if there is none |
| `posebusters_clash_flag`, `severe_clash_flag` | 1 if the overlap is above 0; 1 if it is at least 0.25 Å |
| `peer_ligand_rmsd_median_A` | Median ligand RMSD to the other 4 samples of the input (Å) |
| `n_contact_residues`, `n_union_pocket_residues`, `n_ligand_heavy_atoms` | Size of the pocket of this sample, of the pocket over all 5 samples, and of the ligand |
| `flag_incomplete_features` | 1 if a feature could not be computed (0 in every row) |

## 3. Evaluate the warning scores

- Purpose: compare 12 warning scores that should be high when a predicted pocket is wrong, and sort every pool of 5 samples into an outcome type.
- Make target: `make evaluate` (needs step 2). Command: `python -m combined_study.run_all --only evaluate`.
- Module: `combined_study/warning_evaluation.py` (run_all calls `evaluate_warning_methods`).
- Inputs: `t6` from step 2; `data/cohort_a/scores/scores_scale15.csv` and `scores_scale12.csv`, which hold the labels.
- Outputs: `results/tables/t7_selective_prediction_lopo_lofo.csv` (one row per score), `t8_collapse_regime_taxonomy.csv` (one row per pool), `bound300_oof_predictions.csv` (one row per sample: features, labels and all 12 scores).
- What it computes, in four parts:
  1. Join the features with the labels. The label `wrong_pocket` is 1 when `own_pocket_rmsd` is above 2.0 Å. The join must give exactly 300 rows, and the two Boltz confidences must agree between the tables.
  2. The 12 scores. Six are trained: a logistic regression (`StandardScaler`, then L2 `LogisticRegression`, `C=1.0`) on 4, 5 or 6 features (ML4, ML5, ML6), each with LOPO and with LOFO cross-validation. Every sample is scored by a model that did not see its protein (or its superfamily). Six need no training: minus `confidence_score`, minus `ligand_iptm`, minus `local_pocket_plddt`, `peer_pocket_rmsd_median`, `max_vdw_overlap_A`, and the severe-clash gate (`severe_clash_flag * 10 - confidence_score`).
  3. The measures in `t7`, see the column table below.
  4. The outcome types in `t8`: `Rank0_Accurate`, `Selection_Miss`, `Compressive_Collapse_0of5` (all 5 wrong, at least one clash), `Permissive_Collapse_0of5` (all 5 wrong, no clash).
- Why LOPO and LOFO: the samples of one protein are not independent. They share the protein and often look alike. A random split would put some of them in the training set and some in the test set, and the score would look too good. LOFO holds out a whole group of related proteins and is a harder test.
- Why several measures: a score can be good at telling hard proteins from easy ones and poor at ordering the 5 samples of one input, or the reverse. `ligand_iptm` is the example (REPORT.md section 6).
- Read: `join_features_with_labels`, `out_of_fold_risk`, `add_training_free_scores`, `score_warning_method`, `classify_pool`.

Columns of `t7`:

| Column | Meaning |
|---|---|
| `method`, `cv_regime`, `score_col` | Name of the score, how it was cross-validated, and its column in `bound300_oof_predictions.csv` |
| `pooled_auroc`, `pooled_auroc_ci95_lo`, `_hi` | AUROC over all 300 samples, with a 95% interval from the protein-clustered bootstrap (5,000 rounds) |
| `pooled_auprc` | Area under the precision-recall curve over all 300 samples |
| `brier_score` | Mean squared error of the predicted probability; empty for scores that are not probabilities |
| `top2_warnings`, `top2_tp`, `top2_fp`, `top2_precision` (+ interval) | Equal-effort warnings: the 2 riskiest of the 10 samples of every protein in every arm are flagged (60 warnings). How many hit a wrong pocket, how many do not, and the share that hit |
| `pct_of_oracle_catchable` | `top2_tp` as a percentage of the most wrong pockets that any 60 such warnings could hit |
| `between_protein_spearman` | Rank correlation, over the 15 proteins, between mean risk and share of wrong pockets |
| `macro_within_protein_auroc` | AUROC inside each protein, averaged over the proteins |
| `within_input_mean_spearman` | Rank correlation between risk and pocket error inside a pool, averaged over the pools |
| `within_input_top1_regret_A` | Pocket error of the lowest-risk sample of a pool minus that of its best sample, averaged over the pools (Å) |
| `scale15_*`, `scale12_*` | The score used as a selector in one arm: accurate picks out of 30, the two-ligand outcomes `both_own`, `both_same`, `swap_or_tie` out of 15, and the median pocket error of the picks |

Columns of `t8`: `arm`, `protein`, `superfamily`, `state`; `regime` (the outcome type) and `mechanism_note` (its description, see the note below); `n_accurate_of_5`; `rank0_rmsd_A` and `oracle_best_rmsd_A` (pocket error of rank 0 and of the best sample); `rank0_nearer_holo`; means and medians of the features over the 5 samples; clash counts.

Note on `regime` and `mechanism_note`: the outcome type is assigned from three facts only: whether rank 0 is wrong, how many of the 5 samples are accurate, and how many have a PoseBusters clash. The part in brackets in `mechanism_note` begins with "interpretation, not measured:". What follows it, "constricted wrong pocket" or "spacious/alternate wrong pocket", is a reading of the outcome, not a result. No pocket size is computed anywhere. `Compressive_Collapse_0of5` is Regime IIIa of REPORT.md and `Permissive_Collapse_0of5` is Regime IIIb. Regimes I and II of REPORT.md have no value in this column.

## 4. Robustness tables

- Purpose: show how much the headline numbers depend on a cut-off or on a few proteins.
- Make target: `make robustness` (needs step 3). Command: `python -m combined_study.run_all --only robustness`.
- Module: `combined_study/robustness.py` (run_all calls `build_robustness_tables`).
- Input: `bound300_oof_predictions.csv` from step 3.
- Outputs: `results/tables/t9_threshold_sensitivity.csv`, `t10_paired_auroc_deltas.csv`.
- What it computes:
  - `t9`: the accuracy counts of each arm for six cut-offs on `own_pocket_rmsd` (1.5, 1.75, 2.0, 2.25, 2.5, 3.0 Å): accurate at rank 0, accurate under the oracle, inputs with no accurate sample, share of wrong samples. Two more columns count the pools with no accurate sample at 2.0 Å, and how many of them have a best sample below 2.5 Å.
  - `t10`, three kinds of rows (column `kind`). `paired_auroc_delta`: the AUROC difference of two scores with a 95% interval from a paired, protein-clustered bootstrap. `auroc_excluding_GRIN1`: the severe-clash gate against confidence without the protein `GRIN1`. `severe_clash_threshold_sweep`: the gate rebuilt with other overlap cut-offs. In the sweep rows the columns `score_a`, `score_b` and `delta_point_or_precision` hold something else than their names say: the number of flagged samples, the number of distinct inputs they come from, and the share of flagged samples with a wrong pocket.
- Why: the 2.0 Å and 0.25 Å cut-offs are choices, and the 0.25 Å cut-off was made on these same samples. AUROC values from 15 proteins are uncertain. An interval on the difference of two scores says whether one is distinguishably better. All samples with a severe clash come from two inputs, so the gain of the gate is checked without `GRIN1`.
- Read: `build_threshold_sensitivity`, `resample_proteins`, `paired_auroc_delta_rows`, `severe_clash_sweep_rows`. The docstring of `build_paired_auroc_deltas` explains every column of `t10`.
- Note: the bootstrap here and the one in `warning_evaluation.py` are two separate implementations. One draws protein names with `rng.choice`, the other draws positions with `rng.integers`. Do not merge them: that would change the random numbers and therefore the tables.

## 5. Cross-study tables

- Purpose: put the results of Cohort A and Cohort B side by side, without pooling them.
- Make target: `make tables` (needs step 3). Command: `python -m combined_study.run_all --only tables`.
- Module: `combined_study/cross_study_tables.py` (run_all calls the five `build_t*` functions).
- Inputs: `data/cohort_a/master_comparison_table.csv`, `cases.csv` and the two score tables; 17 of the tables in `data/cohort_b/tables/`; `bound300_oof_predictions.csv` from step 3.
- Outputs, in `results/tables/`:
  - `t1_benchmark_grounding_and_controls.csv`: Cohort B, one row per tier (primary, secondary, control): number of targets, units and PDB entries, and the main result of each upstream stage.
  - `t2_matched_triple_master_and_sde.csv`: Cohort A, one row per selector and arm: accurate apo and bound inputs, two-ligand outcomes, median error. The `arm_*` columns repeat per-arm numbers: mean spread, error rate, clash counts, sampling and selection misses.
  - `t3_bridge_targets_reconciliation.csv`: the 4 proteins that are in both cohorts, and 5 more Cohort B targets. Cohort B columns and Cohort A columns side by side, with a note.
  - `t4_causal_trunk_and_oracle_wall.csv`: one row per intervention on Boltz-2 (sampler setting, apo against holo, cofactor, MSA depth, recycling and potentials, averaging): before, after, upper bound, comment. The upper bound is in the column `oracle_ceiling`: the result when the best sample is picked with the crystal structure. In the 4 of the 11 rows that have no such run, the column holds a caveat instead, for example "Single target, seed 0, n=24 units".
  - `t5_counterfactuals_and_physics_duality.csv`: the Cohort B tests with changed ligands (suites 3A, 3B, 3C), two filters built on them, and the Cohort A clash counts.
- Names: the file names of `t4` and `t5`, and of fig1, fig3, fig4 and fig5, contain the words `causal`, `localization`, `wall`, `paradox`, `duality` or `simpson`. So do some figure titles. They are kept from the first version of the study and are labels, not claims. The Stage 4 rows are exploratory and do not locate a cause.
- What it computes: mostly it selects, rounds and joins numbers that already exist in the inputs. `t2` and `t5` also count and average over the Cohort A samples. Two tests are computed here: Fisher's exact test in `t1` and the Wilcoxon test in `t2`.
- Why: the cohorts measure different things under different settings, so their numbers cannot be averaged. Placing them in one row per protein or per intervention lets a reader compare them. Every row names its cohort.
- Hand-written cells: several cells of `t3`, `t4` and `t5` are sentences. They are collected in the block "HAND-WRITTEN TEXT THAT CONTAINS NUMBERS" at the top of the module. A part in curly brackets is filled in from a table when the cell is written. Every other number in these texts was typed by hand and is not computed. A comment above each text says where each number can be looked up or comes from. The Stage 4 rows carry the word EXPLORATORY and the outcome of the upstream pre-registered test.
- Read: the module docstring (it defines the Cohort B terms), then `build_t1_benchmark_grounding` to `build_t5_counterfactuals_and_physics`.

## 6. Figures

- Purpose: draw the six figures of REPORT.md.
- Make target: `make figures` (needs steps 3 and 5). Command: `python -m combined_study.run_all --only figures`.
- Modules: `combined_study/figures.py` (run_all calls `generate_all_figures`); drawing helpers in `combined_study/svg.py`.
- Inputs: `t1`, `t2`, `t7`, `t8` and `bound300_oof_predictions.csv` in `results/tables/`; eight tables in `data/cohort_b/tables/`.
- Outputs: `results/figures/fig1..fig6` as `.svg`, and as `.png` if `rsvg-convert` is installed.
- What and why: no plotting library is used. Each figure is written as SVG text, so the output is the same on every machine and can be compared byte by byte. Each `make_figN` function reads tables, turns values into pixel positions and writes the SVG tags. Every plotted mark comes from a table, with one exception that the module docstring names. Texts with numbers are collected in a block "HAND-WRITTEN TEXT THAT CONTAINS NUMBERS"; a part in curly brackets is filled in from a table, every other number in those texts was typed by hand.
- To change: edit the per-figure function and rerun. The SVG is deterministic. The PNG is not: it depends on the local `rsvg-convert` version and is not checked.

How to read each figure:

- **fig1.** Panel A shows how the two cohorts and the Stage 4 experiments fit together. Panel B: per primary Cohort B target, how well Boltz-2 ranks the pocket residues that move (teal bar, partial ρ) against the baseline from its own pLDDT (grey bar). Longer is better. Panel C: for each way of picking a sample, how many of the 15 Cohort A proteins have both picks nearer their own crystal (teal), both nearer the same crystal (red), or swapped (purple). The top bar, `Pilot (k=1)`, is not a way of picking a sample. It is an earlier run of the upstream Cohort A study with one sample per input. Its counts (2 both own, 13 both same, 0 swap) are quoted from the upstream report. No file under `data/` holds them, so this is the one bar that cannot be rebuilt or checked here.
- **fig2.** Panel A compares the usable selection rules in both arms with the crystal oracle. Panel B shows the 30 bound inputs at `step_scale` 1.2. Each row connects the pocket error of rank 0 (open diamond) with that of the best of the 5 samples (filled dot). Left of the dashed 2 Å line is accurate. A row whose dot is right of the line is a sampling failure.
- **fig3** (exploratory). Panel A: spread of the apo predictions against spread of the holo predictions per primary target; red marks targets whose apo average lies close to the crystal holo average along PC1. Panel B: what changes when a missing cofactor or partner chain is added to the input. Panel C: `var_PC1` and `Sr` for strategies that pool 15 samples; the dashed line at 1.0 is the crystal value.
- **fig4** (exploratory). Panel A, top: per target, the pocket shift for foreign ligands (decoys) relative to the true ligand, and the AUROC of `ligand_iptm` for telling them apart. Bottom: the share of decoys rejected and of true ligands kept as the `ligand_iptm` cut-off rises. Panel B, top: Cohort A samples with a clash, overlap against `ligand_iptm` (red = wrong pocket, teal = accurate). Bottom: the share of Cohort B ladders in which the ligand is pushed out of the pocket. The subtitle of panel B begins with "Hypothesis (not tested)": that one cause, a stiff backbone prior, gives steric overlap when the potentials are off and ejection when they are on. No experiment in this repository tests it. "Regime 1" and "Regime 2" in panel B mean potentials off and potentials on. They are not related to Regimes I to IIIb in fig6.
- **fig5.** The figure shows six of the scores in `t7`: `confidence_score`, the severe-clash rule, the 4-feature and 5-feature models, the local pocket pLDDT and `ligand_iptm`. It does not show the 6-feature model, the peer pocket RMSD or the raw overlap. Panel A: three AUROC bars per score shown: pooled under LOPO (blue), pooled under LOFO (red), and within protein (teal). The red dashed line at 0.5 is chance. Panel B: pooled AUROC (x) against top-1 regret (y, smaller is better and drawn at the top). `ligand_iptm` is far left and near the top: weak across proteins, good within a pool. The subtitle of panel B says that `ligand_iptm` has the "lowest regret of the 6 scores shown". This is a statement about these six scores only. Of these, `ligand_iptm` has the lowest top-1 regret (0.339 Å). It also has the most accurate picks at `step_scale` 1.2 of all 12 rows of `t7` (18 of 30). Two scores that are not shown have a lower top-1 regret: the 6-feature model under LOPO (0.264 Å) and the peer pocket RMSD (0.279 Å).
- **fig6.** Each dot or triangle is one of the 300 bound samples. Horizontal: disagreement among the 5 samples of its input (`peer_pocket_rmsd_median`). Vertical: its true pocket error. Teal dot: accurate. Red dot: wrong without a clash. Purple triangle: severe clash. Amber triangle: milder clash and wrong. The blue square is not a sample, and the two axis labels do not describe it. It stands for the Cohort B target `PPARG`. Its horizontal position is the `holo_self_floor` of `PPARG`, 3.05 Å: how much the Cohort B predictions of `PPARG` with a ligand differ from each other. Its vertical position is the size of `med_delta_toward_xtal`, which is −5.89 Å in the table and is drawn at 5.89. That column says by how much the predicted pocket gets nearer to the crystal when the ligand is added. For `PPARG` it is negative: the pocket gets farther away. It is a change between two errors, not a pocket error. Wrong pockets at the far left are the cases in which the samples agree and are all wrong. The regime labels are descriptive.

## 7. Tests

- Purpose: check the code and a selection of the numbers in the tables.
- Make target: `make test`. Command: `python -m unittest discover -s tests -v`. Run `make all` first, because the tests read `results/`.
- Files:
  - `tests/test_clash_features.py`: (1) the leakage audit of the source: `clash_features.py` may import only the standard library, `gemmi`, `numpy`, `pandas` and `scipy`, and its text must not contain the names of the reference folder, the label tables or the label columns; (2) every feature of a trained warning score is a column of `t6` and no label column, and the scores that need no training can be computed from `t6` alone; (3) a unit test of the Kabsch alignment and of the van der Waals overlap on made-up coordinates; (4) a parity test: four feature columns of `t6` equal the values that the upstream study computed itself (`data/cohort_a/features_bound.csv`).
  - `tests/test_file_access.py`: records the files that the code opens while it runs. (1) The feature code, run on a copy of two inputs in an otherwise empty directory, opens files only in that directory and gives the same rows as `t6`. (2) Building `t1` opens no Cohort A input and building `t2` opens no Cohort B input. Limit: the `.cif` files are read inside the compiled library `gemmi`, which the record does not see; the import list in (1) above covers that side.
  - `tests/test_results.py`: selected numbers of `t1`, `t5`, `t7`, `t8`, `t9`, `t10` and the out-of-fold predictions, and that the `cohort` column of `t1` and `t2` names one cohort.
  - `tests/test_claims.py`: the claim checker of step 9 on small made-up texts (an empty row selection, two swapped numbers, a minus sign, an unrecorded document value), and the number of known differences in `claims.yaml`.
  - `tests/test_inputs.py`: the files under `data/` are exactly those of `data/MANIFEST.sha256` (none changed, missing or extra); all 11 table files and 12 figure files exist and are not empty.
- Consequence of the leakage audit: do not write the forbidden names into `clash_features.py`, not even in a comment. The test lists them. The word "structures" is one of them (it is the name of the upstream folder of crystal files); write "predicted models" or "samples" instead. The failure message names the word and the line.

## 8. Check reproducibility

- Purpose: confirm that a run reproduces the committed outputs byte for byte.
- Make target: `make check-reproducible`. Command: `python -m combined_study.check_reproducible`. With `--results-dir DIR` it checks the tables and figures in `DIR` (the `--out-dir` of run_all). With `--write` it rewrites the manifest.
- `make check-reproducible` only hashes the files that are in `results/`. It cannot tell whether they were rebuilt, so it passes on a fresh clone. `make reproduce` (`python -m combined_study.check_reproducible --rebuild`) runs the whole pipeline into an empty temporary directory, checks the files written there and deletes the directory. Use it to confirm that every file is really regenerated.
- Exception to "byte for byte": `t6` and `bound300_oof_predictions.csv` are written with all digits of their floating-point numbers. The last digits depend on the OpenBLAS kernel that numpy selects for the CPU (differences of about 1e-14 were seen with the Sandybridge and Nehalem kernels; Haswell and Zen match the manifest). If one of these two files differs in bytes, the check compares it number by number with the committed copy and prints `NUMERICALLY EQUAL, bytes differ` instead of failing. The other 15 files must match exactly. The LOFO rows of `t7` and `t10` and fig5 rest on scores with near-ties below 1e-9, so an untested kernel could in principle change them; this was not observed.
- Modules: `combined_study/check_reproducible.py`, `combined_study/checksums.py`.
- Inputs: `results/MANIFEST.sha256` and the files it lists: every `results/tables/*.csv` and every `results/figures/*.svg`. PNG files are not listed.
- Output: lines `DIFFERS`, `MISSING`, `NOT IN MANIFEST` or `NUMERICALLY EQUAL, bytes differ` per file, and a summary. Exit status 1 on any difference. `sha256sum -c results/MANIFEST.sha256` also works.
- To change: if you change the code on purpose so that an output changes, run `make all`, look at the difference, and only then rewrite the manifest with `--write` and commit it together with the changed results. REPORT.md, the hand-written texts and `claims.yaml` may need the same update. This holds for a reworded hand-written text too: it changes the bytes of the table or figure it is written into. When only a text is meant to change, compare the old and the new file and confirm that nothing else differs (for a table every other cell, for a figure every tag that is not a text).

## 9. Verify quoted numbers

- Purpose: check that numbers quoted in README.md, GLOSSARY.md and REPORT.md, and numbers typed by hand into table notes and figure texts, still equal the table values they were copied from.
- Make target: `make verify`. It runs the unit tests first and then `python -m combined_study.check_report_claims`. `make verify-strict` does the same with `--strict`.
- Module: `combined_study/check_report_claims.py`; the list of checked numbers is `combined_study/claims.yaml`.
- Inputs: `claims.yaml`, and the documents and CSV files named in it. The CSV files under `results/` exist after `make all`. Some claims read an input table under `data/` instead, for example the three upstream tables in `data/cohort_a/upstream_summaries/`. The document of a claim is usually a Markdown file or a Python source file. For a number that the code fills into a hand-written note or figure text, it is the written table or figure under `results/`, because the number does not stand in the source file.
- Output: a report on the claims that ends with a one-line summary; exit status 1 if a claim fails.
- What and why: each claim names a document, a snippet of text that must occur in it, a table cell (or a count, sum or mean over rows), and the value as the document prints it. The claim fails if the text was changed or if the table no longer gives that value. A claim marked `known_difference` records a place where a document and its table disagree, with both numbers (`expect` from the table, `document_says` from the document); it is printed on every run and does not fail. With `--strict` it does fail, which is the setting for a release. At present no claim is marked this way, so `make verify-strict` passes. Three guards keep a claim from passing by accident: a count or sum over no rows is an error unless the claim says `allow_empty`; `before` fixes the text that must stand directly in front of the number; and a table value that is not negative is not accepted behind a minus sign. This is a partial check. It covers the numbers listed in `claims.yaml`, not every number, and it says nothing about wording or interpretation. The docstring of the module describes the format of a claim.

## Trying a change without touching `results/`

```bash
python -m combined_study.run_all --out-dir /tmp/try                  # all steps, outputs in /tmp/try
python -m combined_study.check_reproducible --results-dir /tmp/try   # compare with the committed checksums
python -m combined_study.run_all --only features,evaluate --out-dir /tmp/try   # only some steps
```

A refactoring that should not change any number must leave every file identical. Things that change output bytes without looking like it: the order of random-number draws, the order of floating-point operations, the order of rows and columns, and the sort used for ties.

## Adding a new feature or warning score

1. Compute the feature in `clash_features.py` from the predicted `.cif` and confidence file only, and add it to the row built in `featurize_job`. The leakage audit (step 7) must still pass.
2. In `warning_evaluation.py`, add a feature list next to `ML4_FEATURES`, an entry in `TRAINED_SCORES` (score column, features, `"protein"` for LOPO or `"superfamily"` for LOFO), and an entry in `WARNING_METHODS` (the row of `t7`). For a score that needs no training, add a column in `add_training_free_scores` and an entry in `WARNING_METHODS`.
3. To compare it with another score, add a pair to `PAIRED_AUROC_CONTRASTS` in `robustness.py`.
4. Run `make all`. What to expect afterwards:
   - `make check-reproducible` reports `DIFFERS` for `t7` and `bound300_oof_predictions.csv` (a new row and a new column), for `t6` if you added a feature column, and for `t10` if you added a contrast.
   - The unit tests still pass, unless you changed a number they check. `make verify` fails on the count claims: "12 warning scores" in README.md and GLOSSARY.md, the row count of `t7`, and the row count of `t10` if you added a contrast. The messages name the claim and the new value.
   - fig5 does not change. It plots a fixed list of scores: `FIG5_SCORE_ROWS` and `FIG5_SCATTER_POINTS` in `figures.py`. Add your score to these lists to see it in the figure.
5. When the change is intended, update on purpose: the manifest (`python -m combined_study.check_reproducible --write`, step 8), the counts in README.md and GLOSSARY.md, and the matching entries of `claims.yaml`.
