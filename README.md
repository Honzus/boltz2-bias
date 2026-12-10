# Sensitivity without switching: a combined study of Boltz-2 pocket predictions

This repository combines two earlier studies of the protein structure predictor Boltz-2 and
adds a new analysis on top of them. It rebuilds ten tables and six figures from input files
stored in `data/`. You do not need biology knowledge. Terms are defined in
[docs/GLOSSARY.md](docs/GLOSSARY.md) and in section 9 below. The full technical report is
[REPORT.md](REPORT.md).

## 1. What this project is

### The question

Boltz-2 is a neural network that predicts the 3D shape of a protein together with a small
molecule (a ligand) bound to it. The ligand sits in a cavity of the protein called the pocket.
Many pockets are flexible: the same protein can have one pocket shape when it is empty, another
with ligand A, and another with ligand B.

We ask two things:

1. When the ligand is swapped, does Boltz-2 change the pocket to the shape that belongs to the
   new ligand, or does it predict one pocket shape whatever ligand it gets?
2. Can a wrong pocket be flagged at prediction time, using only what Boltz-2 outputs and never
   the experimental answer?

### The two cohorts

The data come from two sibling studies. This repository calls them Cohort A and Cohort B.
Their repositories are named here by the folder name of the local checkout: `ml-project2-2`
for Cohort A (its remote is <https://github.com/Honzus/ml-project2-new>, so the remote has
another name) and `ml-project2` for Cohort B (<https://github.com/floribau/ml-project2>). The
commit that each input file was copied from is recorded in `data/cohort_a/SOURCE.md` and
`data/cohort_b/SOURCE.md`.

- **Cohort A** (from the repository `ml-project2-2`) is a controlled experiment on 15 proteins.
  Each protein has three experimental (X-ray crystal) structures with the same sequence: one
  without a ligand (apo), one with ligand A and one with ligand B. The pocket differs by at
  least 2.0 Å between apo and A, and between A and B. Boltz-2 was run on all 45 inputs, 5
  samples each, under two sampler settings ("arms"): `step_scale` 1.5 (the default) and 1.2.
  That gives 450 predicted structures. The upstream study also scored every prediction against
  the crystals. This repository works with the 300 ligand-bound predictions (15 proteins x 2
  ligands x 2 arms x 5 samples) and with those scores. These two arms are the original
  experiment. Both use random seed 0 and an MSA of 256 sequences (an MSA, multiple sequence
  alignment, is a list of related protein sequences that Boltz-2 reads as extra input). The
  upstream study later grew to 8 arms and 1,800 predicted structures. The six later arms are
  not analysed here (see "What the Cohort A study added afterwards" below).
- **Cohort B** (from the repository `ml-project2`) is a population-scale benchmark: 25 protein
  targets with many crystal structures each (3,508 PDB entries, 5,714 protein-ligand units).
  The entry count is the sum of the per-target counts, so an entry used by two targets is
  counted twice.
  It was analysed upstream in four stages. Stage 1 measures how much crystal pockets differ
  between ligands, compared with the experimental noise. It sorts the targets into 8 primary
  (the pocket clearly moves), 6 secondary (it moves, with a caveat) and 11 control (not above
  the noise). Stage 2 tests a baseline flexibility predictor. Stage 3 compares Boltz-2 with the
  crystals. Stage 4 holds follow-up experiments: ablation runs (Boltz-2 run again with one
  input or setting changed) and synthetic counterfactual complexes (a protein paired with a
  ligand that was changed on purpose). REPORT.md gives their counts. This repository reads only
  the finished summary tables of that study.

Four proteins occur in both cohorts (`GRIA2`, `MAPK14`, `EGFR`, `HSP90AA1`).

### What this repository adds

- Clash and ligand-spread features for the 300 ligand-bound Cohort A predictions, computed
  from the predicted structures alone (table `t6`).
- An evaluation of 12 warning scores under leave-one-protein-out (LOPO) and
  leave-one-superfamily-out (LOFO) cross-validation (`t7`), and a sorting of the 60 pools of 5
  samples into four outcome types (`t8`).
- Two robustness tables (`t9`, `t10`).
- Five cross-study tables that put the two cohorts side by side (`t1` to `t5`).
- Six figures.

Two rules hold everywhere. The upstream repositories are never modified: this repository
works on its own copy of their files in `data/`. And the two cohorts are never pooled into one
number, because they measure different things (see section 10).

### Headline findings

Each finding is given with the caveat that REPORT.md attaches to it. Full numbers and tests
are in [REPORT.md](REPORT.md).

- **Residue-level sensitivity, but little switching between pocket shapes.** In the 8 primary
  targets of Cohort B, the per-residue movement that Boltz-2 predicts correlates with the
  movement seen in crystals, after crystal softness and disorder are regressed out (partial
  Spearman ρ = 0.468, positive in 8/8 targets, p = 0.0039). That p-value equals 1/256, the
  smallest value an 8-target sign-flip test can return. At the level of whole targets the
  result is not significant: 5/8 primary targets pass against 3/11 controls (Fisher p = 0.144).
  In Cohort A, the top-ranked predictions (rank 0) place both ligands nearer their own crystal
  in 3/15 proteins at `step_scale` 1.5 and in 2/15 at 1.2. In 10 and 12 of 15 proteins both
  land nearer the same crystal. Picking the best of 5 samples with the crystal answer (an
  oracle) gives 4/15 and 5/15. This happens although nearly all reference structures were
  released before Boltz-2's training cutoff (REPORT.md gives the count). Overlap with the
  training set was checked by release date only; ligand-level overlap was not checked.
- **Lower `step_scale` widens the spread of the samples and does not change accuracy.** From
  1.5 to 1.2 the mean pocket spread among the samples of an input grows by +38% (0.971 Å to
  1.339 Å). It is higher in 12/15 proteins. The paired Wilcoxon test gives p = 0.026
  unadjusted. REPORT.md adds that the upstream study ran several pre-specified paired tests
  and that this p-value is above 0.05 after the Holm adjustment for them. Three proteins drive
  the mean gain (`MET`, `MAP4K4`, `AURKA`); REPORT.md notes that the median per-protein spread
  is unchanged. Rank-0 accuracy is 16/30 bound inputs in both arms. Picking the sample with
  the highest `ligand_iptm` at `step_scale` 1.2 gives 18/30. That is the best of the six
  selector x arm combinations, and REPORT.md reports that a sign test against rank 0 is far
  from significant. It should be read as an observed maximum, not a validated improvement.
  All predictions analysed here use random seed 0. The +38% is measured with the peer pocket
  RMSD (`peer_pocket_rmsd_median`): for each bound sample, the median pocket RMSD to the other
  4 samples of its input, after alignment on the Cα atoms outside the pocket. The upstream
  study later added a second seed and reports a second measure of spread: the mean pairwise
  pocket RMSD of the 5 samples of an input after alignment on the rigid core, over all 45
  inputs. On the same two arms that measure rises from 0.832 Å to 1.108 Å (+33%). Averaged
  over both MSA depths (256 and 32 sequences) it rises by +26.0% with seed 0 and by +21.1%
  with seed 1. With seed 1 the peer measure itself does not rise (1.248 Å at `step_scale` 1.5
  and 1.200 Å at 1.2, with 256-sequence MSAs). So the wider spread is seen on the
  core-aligned measure in both seeds, and the size of +38% is a seed-0 result.
- **Most misses are sampling failures, not selection failures.** In each arm, 10/30 bound
  inputs have no sample within 2 Å of their crystal. Most of these inputs fail in both arms.
  The upstream study lists the 9 inputs that fail in both arms. In the six arms that it added
  later, 6 of them have no accurate sample in any arm, and 3 get at least one accurate sample
  (`GRIN1_B`, `FGFR1_B`, `CSNK2A1_A`).
  No selection rule can repair such an input, so the oracle reaches only 20/30 where rank 0
  reaches 16/30. The count depends on the cut-off: 8 of the 20 pools without an accurate
  sample (10 per arm) have a best sample at 2.0–2.5 Å, and across cut-offs from 1.5 to 3.0 Å
  rank-0 accuracy moves from 13 to 22 of 30 (`t9`).
- **No tested score is distinguishably better than Boltz-2's own `confidence_score`.** That
  score is one number that Boltz-2 writes out with every sample. Its pooled AUROC is 0.811
  over the 300 bound samples, of which 133 are errors. The 4-feature logistic regression of
  the upstream study reaches 0.743 under LOPO, and `confidence_score` beats it (paired
  difference +0.068 [+0.018, +0.123]). Adding the clash and ligand-spread features gives 0.791.
  That is not distinguishable from `confidence_score` alone (−0.020 [−0.067, +0.035]). A rule
  that ranks severe clashes first and then low confidence has the highest pooled AUROC in the
  table (0.828). But the paired difference is +0.017 [0.000, +0.055], and it vanishes when the
  protein `GRIN1` is removed (0.804 against 0.803): the gain is one protein. The 10 samples
  with a severe clash are all pocket errors, but they come from two inputs (`GRIN1_B`: 9,
  `CDK2_A`: 1), and the 0.25 Å cut-off was chosen on the same data. This is two events, not a
  precision estimate (`t10`). At equal effort, 31 of the 60 warnings issued by
  `confidence_score` hit a wrong pocket. To read that number: the model with the clash and
  ligand-spread features hits 32, the 4-feature model and the clash rule hit 31 each, at most
  47 of the 60 warnings can hit (some proteins have fewer than 2 wrong samples in an arm),
  and warnings placed at random would hit about 27 (60 x 133/300). The values of each score
  are in `t7`, the paired differences in `t10`. In short, on the measures of flagging (pooled
  AUROC, AUPRC, equal-effort hits, within-protein AUROC) only two scores are ahead of
  `confidence_score` anywhere in `t7`: the clash rule has the highest pooled AUROC, and the
  model with the clash and ligand-spread features has one more hit at equal effort.
  `t10` tests the AUROC differences only, and it does not separate either score from
  `confidence_score`: the interval of the clash rule starts at 0.000, and the interval of the
  larger model contains zero. No paired test was run on the hit counts. Their intervals in
  `t7` are wide and overlap: 0.30 to 0.73 of the 60 warnings for `confidence_score`, and
  0.30 to 0.77 for the larger model. All of these are scores for flagging or picking one
  structure. The upstream study later tested another use of the 5 samples, keeping two of
  them. It was not evaluated in this repository (see "What the Cohort A study added
  afterwards" below).
- **Holding out a whole superfamily lowers every learned model.** Under LOFO the learned
  models drop to AUROC 0.53–0.59. The kinase fold is 180 of the 300 rows, so the model for that
  fold is fit on 120 rows from 6 proteins. REPORT.md reads this primarily as a statement about
  training-set size and intercept shift, not as evidence of a general cross-superfamily effect.
- **`ligand_iptm` is a weak flag across proteins and a useful selector within a pool.** It has
  the lowest pooled AUROC in `t7` (0.527), yet the best within-pool selection at `step_scale`
  1.2 (18/30, with the caveat above).
- **Some wrong pockets are not flagged by anything tested.** `t8` sorts the 60 pools into
  descriptive categories: rank 0 accurate (32), selection miss (8), no accurate sample with a
  steric clash (5), and no accurate sample without a clash (15). None of the six features
  tested flags the clash-free pools. Whether other prediction-time signals could flag them was
  not tested. The categories are labels for what was observed, not validated detectors.
- **The Cohort B Stage 4 ablation and counterfactual results are exploratory.** Upstream, the
  pre-registered tests H-Ctx-1 and H-Init-1 were not confirmed, and H-Prior was falsified on
  its pre-registered targets. The runs use a single seed and at most 24 units per target. The
  upstream provenance record is incomplete (REPORT.md section 7). REPORT.md therefore reports
  these results as hypotheses. Two examples:
  - On the target `BACE1`, the ratio `Sr` (predicted pocket difference between ligands, divided
    by the crystal difference) stays at 0.43–0.51 across MSA depths, recycle counts, potentials
    on or off, and a 15-sample oracle. This is a stable observation on one target. It is
    consistent with, but does not prove, an origin in the model weights.
  - One suite of the counterfactual complexes replaces the true ligand by foreign ligands of
    matched size (decoys). `ligand_iptm` separates the true ligand from the decoys on four
    targets (AUROC 0.92–1.00; 0.75 on `MAPK1`; 10 decoys per target). Yet the median decoy
    score is still 0.945–0.964, and the predicted pocket still deforms by 91–212% of the
    displacement seen with the true ligand (on `BACE1`, `MAPK1`, `DOT1L` and `PPARG`; not on
    `GRIA2`). A cut-off of 0.98 rejects 95% of decoys, but it was selected on the same 136
    complexes it is scored on, with no held-out targets.

### What the Cohort A study added afterwards

This repository analyses the two original arms of the Cohort A study: random seed 0,
256-sequence MSAs, `step_scale` 1.5 and 1.2. The upstream study later grew to 8 arms: 2 seeds
x 2 MSA depths (256 and 32 sequences) x 2 `step_scale` values, which gives 1,800 predicted
structures. The six later arms are not analysed here. Three summary tables of the whole
upstream study are stored in `data/cohort_a/upstream_summaries/`, so that the upstream numbers
quoted in this file can be checked with `make verify`. No table or figure of this repository
is computed from them.

What the upstream tables show for the 8 arms:

- **Lower `step_scale` widens the spread in both seeds.** The upstream study measures spread
  as the mean pairwise pocket RMSD of the 5 samples of an input, after alignment on the rigid
  core, over all 45 inputs. Averaged over both MSA depths, this spread is +26.0% higher at
  `step_scale` 1.2 than at 1.5 with seed 0, and +21.1% higher with seed 1.
- **Accuracy does not rise.** Summed over the four arms with the same `step_scale`, rank 0 is
  accurate for 65 of 120 bound inputs at 1.5 and for 64 of 120 at 1.2. Summed over the four
  arms with the same MSA depth, it is accurate for 66 of 120 with 256 sequences and for 63 of
  120 with 32 sequences.
- **Most inputs that fail here also fail in the later arms.** 9 bound inputs have no accurate
  sample in both arms used here. 6 of them have no accurate sample in any of the 8 arms. The
  other 3 get at least one accurate sample in a later arm.
- **Keeping two structures instead of one.** The upstream study tested a rule that keeps two
  of the 5 samples: rank 0, plus the sample whose predicted pocket differs most from rank 0.
  Over the 8 arms, at least one of the two is accurate for 158 of 240 bound inputs. The rank-0
  structure alone gives 129, but that compares two tries with one. An average random pair
  gives 151.6, and the two most confident samples give 146. For both of these comparisons
  the upstream 95% interval of the difference reaches zero, so a gain over them is not
  established. The best of all 5 samples, picked with the crystal answer, gives 167. The rule
  does not say which of its two structures is the accurate one. It was not evaluated in this
  repository.

The tables and figures of this repository still use only the two original arms, that is 300
ligand-bound predictions. They remain valid for three reasons. First, their input files have
not changed: a new copy from the current upstream commit gave the same bytes for every file
(`data/MANIFEST.sha256`). Second, every Cohort A number here is a statement about these two
arms, and the text says so. Third, the later arms add evidence next to these numbers; they do
not replace any of them. What the later arms do change is how far three statements reach: the
size of the spread gain (+38%) is a seed-0 result, "fails in both arms" does not mean "fails
in every run", and run-to-run variation is measured upstream, not here.

The upstream repository has also taken over the two added features of this repository, the
clash feature and the ligand-spread feature, together with the 5-feature and 6-feature
logistic regressions. It recomputes them with its own code: see its REPORT.md, section 5,
subsection "Supplementary: Two Extra Features From the Predicted Ligand (ML5 and ML6)", and
its output files `results/supplementary/pose_features_*.csv` and
`results/supplementary/pose_features_summary.json` (written by `make pose_features`). The
upstream report states that its point values equal those of this repository to the four
decimals printed, and that its bootstrap intervals differ in the second or third decimal
because it uses another random seed for the bootstrap.

## 2. Quickstart

No GPU is needed. All Boltz-2 predictions that the analysis reads are already in `data/`.

Use Python 3.12. The Makefile runs the command `python` (`PY ?= python`), so the virtual
environment must be active when you call `make`, or you must pass `PY=`.

Python 3.13 does not work, because the pinned packages have no builds for it:
`pip install -r requirements.txt` stops with "No matching distribution found for
gemmi==0.6.5" (`numpy==1.26.4` and `scipy==1.13.1` fail the same way). Versions older than
3.12 were not tested. If the command `python3.12` does not exist on your machine, create an
environment that has it, for example with conda, and skip the `venv` line below:

```bash
conda create -n boltz-study python=3.12 && conda activate boltz-study
```

With uv, `uv venv --python 3.12 .venv && source .venv/bin/activate` replaces the `venv` line,
and `uv pip install -r requirements.txt` replaces the `pip` line.

```bash
git clone <repository-url> && cd <repository-directory>
python3.12 -m venv .venv && source .venv/bin/activate   # `python` now means .venv/bin/python
pip install -r requirements.txt
make all                  # check the inputs, then rebuild tables t1..t10 and figures fig1..fig6
make check-reproducible   # compare the rebuilt tables and SVG figures with results/MANIFEST.sha256
make reproduce            # optional, stronger: rebuild into an empty temporary directory and compare that
make test                 # unit tests
# Without activating the venv:  make PY=.venv/bin/python all
```

- `make all` regenerates everything under `results/` from `data/`. It takes about 2 minutes on
  a CPU. It first checks the input files against `data/MANIFEST.sha256` and stops if one
  differs.
- `make check-reproducible` regenerates nothing. Run it after `make all`. It prints any file
  that differs from the committed checksums. It only hashes the files that are in `results/`,
  so on a fresh clone it passes even before `make all` has run.
- `make reproduce` is the check that the pipeline really regenerates every file. It runs all
  steps into an empty temporary directory, compares the files written there with the committed
  checksums, and deletes the directory. `results/` is not touched. It takes as long as
  `make all`.
- `make test` reads the tables in `results/`, so run it after `make all`. `make verify` runs
  the same tests and then checks the numbers quoted in this file, in the glossary and in
  REPORT.md against the tables (section 8).
- PNG copies of the figures need the system tool `rsvg-convert` (package `librsvg`; it cannot
  be installed with pip). Without it only the SVG figures are written. REPORT.md shows the PNG
  copies and `make test` requires that they exist. The PNG files are committed. Without
  `rsvg-convert` they stay in place, and they remain correct as long as the SVG files do not
  change. After you change a figure you need `rsvg-convert` to refresh its PNG; without it the
  pipeline prints a warning that names the PNG that is now out of date.
- `make help` lists all targets. `make check-inputs` verifies `data/` on its own. `make clean`
  removes the `__pycache__` directories. Use `make PY=/path/to/python all` to pick an
  interpreter.
- Each pipeline step has its own target. The Makefile does not enforce the order, so use this
  one: `make features`, `make evaluate`, `make robustness`, `make tables`, `make figures`. The
  message "... not found. Run the step '...' first" means an earlier step has not run.

To try a change without touching `results/`, write into another directory and compare it with
the committed checksums:

```bash
python -m combined_study.run_all --out-dir /tmp/try
python -m combined_study.check_reproducible --results-dir /tmp/try
```

## 3. Pipeline

```
 data/cohort_a/   Cohort A: score tables, 300 predicted structures + confidence files
 data/cohort_b/   Cohort B: 22 finished summary tables
        |
        v   (first step of make all)   combined_study.run_all            -> nothing written
   inputs: stop if a file under data/ differs from data/MANIFEST.sha256
        |
        v   make features              combined_study.clash_features     -> results/tables/t6
   10 features per bound sample, from the predicted structure alone (no crystal information)
        |
        v   make evaluate              combined_study.warning_evaluation -> t7, t8,
   12 warning scores, LOPO and LOFO cross-validation, outcome types        bound300_oof_predictions.csv
        |
        v   make robustness            combined_study.robustness         -> t9, t10
   other cut-offs, paired AUROC differences, the comparison without GRIN1
        |
        v   make tables                combined_study.cross_study_tables -> t1, t2, t3, t4, t5
   Cohort A and Cohort B side by side, never pooled
        |
        v   make figures               combined_study.figures (+ svg)    -> results/figures/fig1..fig6
   hand-written SVG; PNG copies if rsvg-convert is installed
        |
        v   make check-reproducible    combined_study.check_reproducible    (checks results/)
        v   make reproduce             the same check on a rebuild in an empty temporary directory
        v   make test                  tests/test_*.py
        v   make verify                tests + combined_study.check_report_claims
                                       (checks numbers quoted in README.md, docs/GLOSSARY.md and
                                        REPORT.md, and numbers typed into the code)
```

`make all` runs the steps inputs, features, evaluate, robustness, tables and figures in one
Python process (`python -m combined_study.run_all`). It does not run `check-reproducible`,
`reproduce`, `test` or `verify`. A longer description of every step is in [docs/PIPELINE.md](docs/PIPELINE.md).

## 4. The inputs in `data/`

This repository does not run Boltz-2 and does not read crystal structures. Both happened in
the upstream studies. The inputs here are their outputs, copied into `data/` so that a clone
of this repository is enough to rebuild everything.

| Path | Content |
|---|---|
| `data/cohort_a/scores/scores_scale15.csv`, `scores_scale12.csv` | One row per predicted structure (225 per arm). Boltz confidence values and the distance (RMSD) of the predicted pocket from each crystal. These distances are the ground-truth labels of this study |
| `data/cohort_a/predictions/<arm>/<PROTEIN>_<A or B>/` | The predicted structures of the ligand-bound inputs (mmCIF files) and Boltz's confidence files (JSON): 600 files |
| `data/cohort_a/cases.csv` | One row per protein (15 rows): the three crystal structures, the two ligands, the pocket residues |
| `data/cohort_a/master_comparison_table.csv` | Upstream's comparison of ways to choose one of the 5 samples (8 rows) |
| `data/cohort_a/features_bound.csv` | Upstream's own four features of the 300 bound predictions. Read only by a test, which checks that this repository computes the same values |
| `data/cohort_a/reference_origins.csv`, `heldout_risk_scores.csv` | Kept as a record. No code reads them |
| `data/cohort_a/upstream_summaries/*.csv` | Three summary tables of all 8 arms of the upstream Cohort A study. No pipeline step reads them. Only the claim checker reads them, to check the upstream numbers quoted in the documents (section 8) |
| `data/cohort_b/tables/stage*.csv` | The 22 summary tables of Cohort B, one or more per stage. Five of them are kept as a record only |
| `data/cohort_a/SOURCE.md`, `data/cohort_b/SOURCE.md` | Where every file comes from: upstream repository, commit, original path |
| `data/MANIFEST.sha256` | SHA-256 checksum of every file under `data/` |

How they were obtained:

- `python -m combined_study.sync_inputs` copies the files from checkouts of the two upstream
  repositories. Its `PATH_MAP` lists every upstream path and its local path. You do not need to
  run it to reproduce the study. It has no make target.
- The two `SOURCE.md` files record the upstream repository, the commit and the date of the
  copy. The Cohort A file also lists what was left out (for example the apo predictions and
  the crystal structures).
- The Cohort B tables are not committed in their upstream repository. They existed only as
  files in a working tree, so `data/cohort_b/tables/` is their only versioned copy. See
  `data/cohort_b/SOURCE.md` and the provenance disclosure in REPORT.md section 7.

## 5. Repository layout

| Path | Contents |
|---|---|
| `README.md` | This file |
| `REPORT.md` | The full technical report with every result and its caveats |
| `Makefile` | One target per pipeline step (`make help`) |
| `requirements.txt` | Pinned Python packages |
| `.gitattributes`, `.gitignore` | Git settings: no line-ending conversion (the checksums depend on exact bytes); files git ignores |
| `docs/GLOSSARY.md` | Every domain term in plain words |
| `docs/PIPELINE.md` | Every pipeline step: command, module, inputs, outputs, what it computes and why. Its last section says how to add a feature or a warning score |
| `data/` | The inputs (section 4) |
| `combined_study/__init__.py` | Marks `combined_study/` as a Python package and names its pipeline modules |
| `combined_study/run_all.py` | Entry point. Runs the pipeline steps in order; `--only STEP[,STEP]` runs single steps, `--out-dir DIR` writes somewhere other than `results/` |
| `combined_study/config.py` | Paths inside the repository, the superfamily of each Cohort A protein, the four shared proteins |
| `combined_study/loading.py` | Shared helpers: read the Cohort A score tables, read one Cohort B table, pick the lowest-risk sample of an input |
| `combined_study/clash_features.py` | Features from the predicted structures alone (`t6`) |
| `combined_study/warning_evaluation.py` | Warning scores, LOPO and LOFO cross-validation, outcome types (`t7`, `t8`) |
| `combined_study/robustness.py` | Robustness tables (`t9`, `t10`) |
| `combined_study/cross_study_tables.py` | Cross-study tables (`t1` to `t5`) |
| `combined_study/figures.py`, `svg.py` | The six figures and the SVG drawing helpers |
| `combined_study/sync_inputs.py` | Maintainer script that copies the inputs from the upstream repositories into `data/` |
| `combined_study/check_reproducible.py`, `checksums.py` | Checksum comparison of results and inputs |
| `combined_study/check_report_claims.py`, `claims.yaml` | The claim checker and its list of checked numbers (section 8) |
| `tests/` | `test_clash_features.py` (leakage audit of the source, geometry unit test, parity with upstream features), `test_file_access.py` (which files the feature code and the builders of `t1` and `t2` open), `test_results.py` (selected numbers in the tables), `test_inputs.py` (input checksums, all output files present), `test_claims.py` (the claim checker and the number of known differences) |
| `results/tables/` | The generated tables `t1` to `t10` and `bound300_oof_predictions.csv` |
| `results/figures/` | The generated figures `fig1` to `fig6` as `.svg` and `.png` |
| `results/MANIFEST.sha256` | SHA-256 checksum of every table CSV and figure SVG |

## 6. Where to start reading the code

1. `combined_study/run_all.py`: the six steps and which table each one writes. Short.
2. `combined_study/config.py` and `combined_study/loading.py`: where the files are, the lists
   of proteins, and the three shared helpers.
3. `combined_study/clash_features.py`: how one predicted structure becomes one row of
   features. Its docstring explains the geometry terms.
4. `combined_study/warning_evaluation.py`: the logistic regression, the cross-validation, the
   measures in `t7`, and the four outcome types in `t8`. This is the main machine-learning
   part.
5. `combined_study/robustness.py`: the cut-off sweeps and the paired bootstrap.
6. `combined_study/cross_study_tables.py`: how the Cohort B summary tables are selected and
   joined. Many cells are sentences written by hand; they are collected in one block.
7. `combined_study/figures.py`, then `combined_study/svg.py`: one function per figure panel.
8. `tests/test_clash_features.py` and `tests/test_file_access.py`: the two leakage tests show
   what "zero leakage" means in code.

To add a feature to the warning model, or a new warning score, and evaluate it, follow the
section "Adding a new feature or warning score" at the end of
[docs/PIPELINE.md](docs/PIPELINE.md).

## 7. The tables and figures

Tables are in `results/tables/`. The file names and column names are kept from the first
version of the study. Some contain the words `causal`, `localization`, `wall`, `paradox`,
`duality` or `simpson`. These words are historical labels, not claims. For example, `t4` and
fig3 have `causal` in their names, but REPORT.md says that these exploratory experiments do
not locate a cause. The same holds for the titles printed inside the figures.

| File | Rows | Content |
|---|---|---|
| `t1_benchmark_grounding_and_controls.csv` | 3 | Cohort B, one row per tier: number of targets and the main result of each upstream stage |
| `t2_matched_triple_master_and_sde.csv` | 8 | Cohort A: ways to pick one of the 5 samples (rank 0, highest `ligand_iptm`, lowest model risk, crystal oracle) in each arm, plus per-arm spread, error rate, clash counts and misses |
| `t3_bridge_targets_reconciliation.csv` | 9 | The 4 proteins that are in both cohorts and 5 more Cohort B targets: the numbers of both cohorts side by side, with a note |
| `t4_causal_trunk_and_oracle_wall.csv` | 11 | One row per intervention (a changed setting or input of Boltz-2): before, after, upper bound, comment. Exploratory |
| `t5_counterfactuals_and_physics_duality.csv` | 16 | Cohort B tests with artificially changed ligands, two filters built on them, and the Cohort A clash counts. Exploratory |
| `t6_bound300_physics_features.csv` | 300 | One row per ligand-bound Cohort A sample: the features computed from the prediction alone |
| `t7_selective_prediction_lopo_lofo.csv` | 12 | One row per warning score: pooled AUROC with interval, AUPRC, Brier score, equal-effort warnings, within-protein and within-pool measures |
| `t8_collapse_regime_taxonomy.csv` | 60 | One row per pool of 5 samples: its outcome type and summary numbers |
| `t9_threshold_sensitivity.csv` | 12 | The accuracy counts of each arm, repeated for six cut-offs on the pocket error |
| `t10_paired_auroc_deltas.csv` | 14 | Paired AUROC differences with bootstrap intervals, the clash comparison without `GRIN1`, and a sweep of the severe-clash cut-off |
| `bound300_oof_predictions.csv` | 300 | One row per sample: features, labels and all 12 warning scores. Later steps read it |

Figures are in `results/figures/`, each as `.svg` and `.png`.

| File | Content |
|---|---|
| `fig1_study_architecture_and_paradox` | The two cohorts; per-residue agreement in Cohort B; two-ligand outcomes in Cohort A |
| `fig2_matched_triple_sde_and_support` | Ways to pick one of 5 samples; rank-0 error and best-of-5 error of every bound input |
| `fig3_causal_trunk_localization_and_oracle_wall` | Three Cohort B experiments that change the input or the settings of Boltz-2 (exploratory) |
| `fig4_counterfactuals_and_clash_ejection_duality` | Cohort B tests with foreign ligands; clashing and ejected ligands (exploratory) |
| `fig5_selective_prediction_lopo_lofo_simpson` | How well each warning score finds wrong pockets; ranking across proteins against ranking within one pool |
| `fig6_three_regime_uq_and_collapse_taxonomy` | All 300 bound samples: agreement among the samples of an input against the true pocket error |

[docs/PIPELINE.md](docs/PIPELINE.md) says how to read each figure.

Three texts inside the generated files need a warning:

- The subtitle of panel B of fig4 begins with "Hypothesis (not tested)". It names one possible
  cause, a stiff backbone prior, for both the steric overlap and the ejected ligands. No
  experiment in this repository tests it.
- "Regime 1" and "Regime 2" in fig4 mean potentials off and potentials on. They are not
  related to Regimes I, II, IIIa and IIIb in fig6 and REPORT.md.
- The column `regime` of `t8` uses other names. `Compressive_Collapse_0of5` is Regime IIIa and
  `Permissive_Collapse_0of5` is Regime IIIb. Regimes I and II have no value in `t8`.

## 8. Reproducibility guarantees and their limits

What is checked:

- `results/MANIFEST.sha256` holds the SHA-256 checksum of every table CSV and figure SVG (17
  files). `make check-reproducible` fails if any of them differs by one byte, is missing, or is
  not listed. There is one exception for two files, described under "What is not covered".
  `make reproduce` runs the same comparison on a rebuild in an empty directory.
- `data/MANIFEST.sha256` holds the checksum of every input file under `data/`.
  `make check-inputs` compares them, and `make all` does the same before it computes anything.
  Both stop on a changed file, a missing file, and a file under `data/` that the manifest does
  not list.
- `make test` runs the unit tests. They include two leakage tests of `clash_features.py` (a
  scan of its source, and a record of the files it opens when it runs), a test that the
  builder of `t1` opens only Cohort B inputs and the builder of `t2` only Cohort A inputs, a
  check that four feature columns equal the upstream values, and checks of selected numbers in
  the tables.
- `make verify` runs the unit tests and then the claim checker
  `combined_study/check_report_claims.py`. Each entry of `combined_study/claims.yaml` names a
  document (`README.md`, `docs/GLOSSARY.md`, `docs/PIPELINE.md`, `REPORT.md`,
  `data/cohort_a/SOURCE.md`, a Python source file, or a written table or figure under
  `results/`), a snippet
  of text in it, and the table cell that the number in the snippet must equal. This ties
  quoted numbers, and numbers typed by hand into table notes and figure texts, to the tables.
  The numbers quoted about the later arms of the upstream Cohort A study are checked in the
  same way, against the three tables in `data/cohort_a/upstream_summaries/`.
  It is a partial check: it covers the numbers listed in `claims.yaml`, not every number in
  REPORT.md, and it says nothing about wording or interpretation. Where a document and its
  table disagree, the claim is marked `known_difference` and printed on every run instead of
  being hidden. Such a claim records both numbers: the one in the table and the one the
  document prints. `make verify` does not fail on these claims; `make verify-strict` does, and
  is meant for a release. `tests/test_claims.py` fixes their number, so a new one cannot be
  added unnoticed. At present there is no known difference. The last 8 were in sentences typed
  by hand into generated files (notes in `t3` and `t4`, labels in fig1 and fig6). They were
  corrected in one deliberate change of these files: only text changed, no computed or plotted
  value, and `results/MANIFEST.sha256` was rewritten for the files concerned (`t3`, `t4`, `t8`,
  fig1, fig2, fig4, fig5 and fig6). Where it was possible, the code now fills such a number in
  from the table instead of holding a typed copy.

What is not covered:

- PNG figures are excluded from the manifest. Their bytes depend on the local `rsvg-convert`
  version. The SVG files they are rendered from are checked.
- The Boltz-2 predictions are inputs. This repository does not rerun Boltz-2, so it cannot
  confirm them. The same holds for the pocket errors in the Cohort A score tables, which the
  upstream study computed from the crystal structures.
- The Cohort B tables cannot be retrieved from the upstream git history (section 4). The
  checksums show that the copy here has not changed. They say nothing about how the tables
  were made.
- Some cells of `t3`, `t4`, `t5` and some figure texts are sentences written by hand. The
  numbers inside them are typed, not computed. They are collected in blocks named
  "HAND-WRITTEN TEXT THAT CONTAINS NUMBERS" in `cross_study_tables.py` and `figures.py`, with a
  comment that says where each number can be looked up.
- Numbers that REPORT.md takes from the upstream reports and that no file in this repository
  holds cannot be checked here: for example the release dates of the crystal structures, the
  numbers of GPU jobs and counterfactual complexes, and several p-values. The header of
  `combined_study/claims.yaml` lists them.
- The checksums were made with the package versions in `requirements.txt`. Other versions may
  give different bytes.
- Two tables are not byte-identical on every CPU. `t6` and `bound300_oof_predictions.csv` are
  written with all digits of their floating-point numbers, and the last digits depend on the
  linear-algebra kernel (OpenBLAS) that numpy selects for the CPU. Tested on one machine by
  forcing the kernel with `OPENBLAS_CORETYPE`: Haswell (the kernel the checksums were made
  with) and Zen give identical bytes; Sandybridge and Nehalem change these two files by about
  1e-14 and no other file. `make check-reproducible` and `make reproduce` then compare the two
  files number by number with the committed copy, print "NUMERICALLY EQUAL, bytes differ" and
  do not fail. The other 15 files must match byte for byte.
- Open point: the LOFO rows of `t7` and `t10`, and fig5, are computed from scores in which some
  pairs of samples are closer than 1e-9. Rank statistics depend on the order of such near-ties.
  On a kernel that was not tested (AVX-512, Apple Silicon) these rows could therefore in
  principle change. This was not observed on the four kernels tested.
- The `.gitattributes` file tells git not to convert line endings, so a checkout has the
  committed bytes on every platform. Whether a rebuild on native Windows writes the same line
  endings was not tested.

## 9. Key definitions

- **Pocket**: the cavity of the protein where a ligand binds. In the features of this
  repository: the residues with an atom within 5 Å of the ligand.
- **Apo / holo**: the protein without a ligand / with a ligand. `A` and `B` are the two holo
  inputs of a Cohort A protein.
- **Crystal structure**: a 3D structure measured by experiment. Here it is the ground truth.
- **RMSD**: root-mean-square distance between matching atoms of two structures, in Å. One Å is
  0.1 nanometre.
- **Pocket error** (`own_pocket_rmsd`): the RMSD between the pocket of a prediction and the
  pocket of its own crystal, after the rigid part of the protein has been aligned. Above 2.0 Å
  the prediction counts as an error (`wrong_pocket` = 1); otherwise it is accurate.
- **Sample, rank 0, pool, arm**: Boltz-2 draws 5 samples per input. Rank 0 is the one it is
  most confident about. A pool is the 5 samples of one input in one arm. An arm is one sampler
  setting: `scale15` (`step_scale` 1.5) or `scale12` (1.2).
- **`both_own` / `both_same`**: per protein, the pick for ligand A and the pick for ligand B
  are each nearer their own crystal (`both_own`), or both are nearer the same crystal
  (`both_same`). `both_same` means one pocket shape was predicted for both ligands.
- **Usable selector / crystal oracle**: a usable selector picks one of the 5 samples from
  prediction-time outputs only. The oracle picks the sample closest to the crystal. It cannot
  be used in practice; it shows whether a good sample existed at all.
- **Sampling failure / selection failure**: none of the 5 samples is accurate (also "support
  failure", "0/5") / an accurate sample exists but was not picked. `t8` and the summary that
  `make all` prints use four names for the pools: `Rank0_Accurate`, `Selection_Miss`, and for
  a sampling failure `Compressive_Collapse_0of5` (at least one sample has a steric clash) or
  `Permissive_Collapse_0of5` (no sample has one).
- **`confidence_score`, `ligand_iptm`, pLDDT**: confidence values that Boltz-2 reports for its
  own prediction: overall, for the protein-ligand interface, and per residue.
- **Steric clash**: protein and ligand atoms placed closer than real atoms can be. The rule
  used here comes from the PoseBusters checks. A "severe" clash has an overlap of at least
  0.25 Å.
- **Zero leakage**: a feature is computed from the prediction alone, never from the crystal or
  from a label. Two tests check this for `clash_features.py`. One scans its source: it may
  import only the standard library and four packages (`gemmi`, `numpy`, `pandas`, `scipy`),
  and its text must not contain the names of the label files and label columns. A scan cannot
  detect a label that is read through a name built at run time. The other test therefore runs
  the feature code on a copy of some predictions and fails if it opens a file anywhere else.
- **LOPO / LOFO**: leave-one-protein-out and leave-one-superfamily-out cross-validation. All
  samples of one protein (or of one group of related proteins) are held out together.
- **AUROC**: the probability that a wrong pocket gets a higher warning score than an accurate
  one. 0.5 is chance, 1.0 is perfect. "Pooled" means over all 300 samples at once.
- **Equal-effort warnings**: every score flags the 2 riskiest of the 10 samples of each
  protein in each arm, 60 warnings in total, and is judged by how many hit a wrong pocket.
- **Noise floor, S/F** (Cohort B): how much the pocket differs between crystals that hold the
  same ligand (F), and the difference between crystals with different ligands divided by it.
- **Exploratory**: a result observed after the data were in, without a test fixed in advance.
  It can suggest a hypothesis. It is not a confirmed finding.

More terms: [docs/GLOSSARY.md](docs/GLOSSARY.md). Step-by-step pipeline:
[docs/PIPELINE.md](docs/PIPELINE.md).

## 10. Limitations

The full discussion is in [REPORT.md](REPORT.md) section 7. That section also has a table of
practical recommendations and says for each how strong its evidence is. In short:

- **The two cohorts are never pooled.** Cohort A measures the pocket error of the Cα atoms
  against paired crystals, with inference potentials off. Cohort B measures heavy-atom
  differences relative to a noise floor, with potentials on. No number is averaged over both.
- **Cohort A is small and selected.** Its 15 proteins were chosen because their pockets move
  by at least 2.0 Å, and 9/15 are protein kinases. Differences of 1 or 2 proteins are reported
  as descriptive, not as statistically significant.
- **Training-set overlap.** Nearly all Cohort A reference structures were released before
  Boltz-2's training cutoff (REPORT.md gives the count). The proteins that pass cannot be
  claimed as generalization to unseen data. Overlap was checked by release date only.
- **One random seed in this repository.** Every Boltz-2 run analysed here uses seed 0, so
  this repository does not measure run-to-run variation. The Cohort A study later added a
  second seed. With seed 1 and the same 256-sequence MSAs, rank 0 is accurate for 18 of 30
  bound inputs at `step_scale` 1.5 and for 16 at 1.2 (seed 0: 16 and 16). The best of 5
  samples is accurate for 22 and 23 (seed 0: 20 and 20). The upstream report states that the
  seed-1 runs used a different GPU model, so the effect of the seed cannot be separated from
  the hardware.
- **Thresholds chosen on the same data.** The 0.25 Å severe-clash cut-off and the 0.98
  `ligand_iptm` cut-off were chosen on the data they are scored on.
- **Cohort B provenance.** An upstream audit found that the Cohort B pipeline was changed and
  re-run without a dated record, and that its Stage 3 and Stage 4 are not committed. Its
  pre-registered Stage 4 tests were not confirmed or were falsified. All Cohort B Stage 4
  numbers are exploratory re-analysis.
- **Crystals are static.** Crystal structures show that the pocket differs between ligands.
  They cannot show whether the ligand pushed the pocket into shape (induced fit) or bound a
  shape that already occurred (conformational selection). In 9/15 Cohort A proteins the apo
  and B crystals are within 1.1 Å of each other (a tenth, `REN`, is at 1.105 Å). For these
  proteins an apo-like prediction scores as an accurate B pocket. The threshold-free two-ligand comparison is the discriminating test, not
  the accuracy count.
