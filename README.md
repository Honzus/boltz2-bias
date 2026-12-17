# Predicting Protein-Pocket Flexibility with Boltz-2

CS-433 Machine Learning, EPFL (Autumn 2026) — Daniel Seidel, Florian Bauer, and Jan Richtr.

## Overview

A protein binding pocket is not a rigid mold: the same protein can adopt one pocket shape with ligand A and a different shape with ligand B. **Boltz-2** is an open-source co-folding model that predicts the 3D structure of a protein–ligand complex in a single pass. We ask whether Boltz-2 adapts its predicted binding pocket when given two different ligands, as seen in experimental crystal structures.

**Headline findings** across a curated benchmark of **15 proteins** (45 experimental structures: apo, ligand A, ligand B; 8 sampling runs × 45 inputs × 5 samples = **1,800 predicted structures**):

- **Single-structure bias:** In every one of the 8 sampling runs, **10 to 12 of the 15 proteins** receive the same pocket conformation for both ligands (`pocket_study/results/msa_grid/grid_master_table.csv`). Only 3 of 15 proteins adapt to both ligands under default settings.
- **Broader sampling does not fix it:** Lowering `step_scale` (1.5 → 1.2) significantly increases pocket spread (+17% to +33%, all four Holm-corrected *p* < 0.05), but bound accuracy changes by at most 2 of 30 inputs. Reducing MSA depth (256 → 32) tends to hurt accuracy.
- **Error-warning models do not beat Boltz-2's own confidence:** Reference-free L2 logistic regression trained on Boltz-2 outputs (4–6 features, leave-one-protein-out CV) achieves AUROC **0.74–0.79** vs. **0.81** for Boltz-2's raw confidence score, and drops to **0.53–0.59** when an entire protein family is held out (`pocket_study/results/supplementary/pose_features_model_comparison.csv`).
- **Keeping two diverse predictions helps, up to a generation ceiling:** Selecting the top-confidence sample plus the sibling with the largest pocket RMSD raises bound accuracy across all 8 runs from **129/240** to **158/240** (per-protein Wilcoxon *p* = 0.011), closing **76%** of the gap to the **167/240** best-of-5 oracle ceiling (`pocket_study/results/selection_top2/top2_pooled_tests.csv`). The remaining 73/240 inputs are generation failures where none of the 5 samples is accurate.

---

## Quickstart (CPU only, ~2 minutes)

### 1. Create a Python 3.12 environment and install dependencies

Use **Python 3.12** (pinned wheels for `numpy==1.26.4`, `scipy==1.13.1`, and `gemmi==0.6.5` target Python 3.12). Everything needed for `pocket_study/`, `cross_study/`, `figures/`, and `notebooks/` is consolidated in the single root [requirements.txt](requirements.txt):

```bash
git clone https://github.com/Honzus/boltz2-bias.git
cd boltz2-bias

# Option A: standard venv + pip
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Option B: uv (faster)
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

> **Note:** A **Unix-like system (Linux or macOS; or WSL on Windows)** with `bash` and `make` is required to run the `Makefile` targets, shell launchers, and notebooks end-to-end. The root [Makefile](Makefile) automatically uses `./.venv/bin/python` when present (otherwise `python` on `PATH`); override the interpreter with `make PY=/path/to/python <target>`.

### 2. Reproduce every step end-to-end via the three notebooks

The fastest way to inspect and reproduce every stage of the project — from raw PDB crystals, MSA subsampling, Boltz-2 inputs/predictions, and structure scoring through sampling-grid analyses, logistic-regression warning models, Top-2 selection, and standalone model inference — is to run the three self-contained notebooks in [`notebooks/`](notebooks/):

```bash
# Run all three notebooks non-interactively (fast mode; ~20 s on CPU)
make notebooks

# Or open them interactively in JupyterLab
.venv/bin/jupyter lab notebooks/
```

- [`notebooks/00_data_prep_and_predictions.ipynb`](notebooks/00_data_prep_and_predictions.ipynb): Stage 1 PDB screen walkthrough (with optional `RUN_SCREEN=1`), live crystal-geometry verification of the 15 benchmark proteins & 45 `.cif.gz` crystals, deterministic 32-sequence MSA subsampling & YAML input verification, Boltz-2 8-arm inference commands (dry-run + optional `RUN_BOLTZ=1` GPU switch), and live structure scoring (`score_samples.py`).
- [`notebooks/01_benchmark_and_sampling.ipynb`](notebooks/01_benchmark_and_sampling.ipynb): benchmark overview & release-date audit, default run & single-structure bias, 8-run sampling grid (`step_scale` × MSA depth × seed), statistical tests (Wilcoxon & McNemar), and cutoff sensitivity.
- [`notebooks/02_warning_model_and_selection.ipynb`](notebooks/02_warning_model_and_selection.ipynb): Top-2 diversity selection (Table 6, Figure 9), confidence vs. pocket error (Figure 7 top), reference-free LOPO/LOSO logistic-regression warning models & ablations/collinearity/calibration (Table 7, Figure 7 bottom), and final `.joblib` model export + standalone inference demo.

To recompute every score table, feature table, LOPO/LOSO model, and selection summary directly from the 1,800 predicted structures and assert agreement with the committed results:

```bash
make notebooks-full   # sets NB_RECOMPUTE=1 (takes several minutes on CPU)
```

### 3. Rebuild all tables & figures from the command line

```bash
make help                # list all Makefile targets
make figures             # redraw the 8 main figures in figures/ (PNG needs rsvg-convert)
make all                 # rebuild pocket_study/, cross_study/, and figures/ (~15 minutes on CPU)
make check-reproducible  # verify every generated output matches its SHA-256 manifest
```

---

## Repository Map

```text
.
├── README.md                    This guide (single global documentation file)
├── LICENSE                      MIT license (code & text)
├── Makefile                     Top-level entry point for notebooks, pipelines, figures, and checksums
├── requirements.txt             Single consolidated Python 3.12 environment (analysis + notebooks)
├── requirements-gpu.txt         Optional GPU add-on (boltz, torch, pytorch-lightning) to re-run Boltz-2
│
├── notebooks/                   End-to-end reproducible notebooks (data prep -> analysis -> ML & selection)
│   ├── 00_data_prep_and_predictions.ipynb
│   ├── 01_benchmark_and_sampling.ipynb
│   ├── 02_warning_model_and_selection.ipynb
│   └── nb_helpers.py            Shared path, display, recompute, and table-equality helpers
│
├── figures/                     Main study figures (SVG & PNG) + 30 crystal/prediction renders
│   ├── make_figures.py          Standalone generator for fig_*.svg and fig_*.png
│   ├── fig_*.{svg,png}          The 8 main figures (task, flexibility, benchmark, preference, grid, confidence, warning, selection)
│   └── *_exp.png / *_pred.png   Per-protein experimental vs. predicted pocket renders (15 proteins)
│
├── pocket_study/                PRIMARY STUDY: 15 proteins, 8 sampling arms, 1,800 Boltz-2 predictions
│   ├── Makefile                 Step-by-step targets (features, train, analyze, supplementary, grid_analyze, select_top2, figures)
│   ├── analysis/                Scoring, benchmark tables, 8-run grid, Top-2 evaluation, statistics, figure scripts
│   │   └── supplementary/       Bootstrap CIs, paired tests, calibration, LOSO, collinearity, geometry, pathology, PDB dates, pose features
│   ├── pocket_warning/          Zero-leakage warning model (features.py, pose_features.py, train_eval.py, predict.py) & Top-2 rules
│   ├── data/                    cases.csv, jobs.csv, reference_origins.csv, cases/ (core/pocket residue lists), structures/ (45 PDBs), scores/, baseline/
│   ├── sampling/                45 Boltz-2 YAML inputs, msa/ (15 × 256-seq MSAs), msa32_seed0/, msa32_seed1/
│   ├── inference/               run_boltz.sh (GPU/SLURM launcher), cpu_predict.py (Apple Silicon wrapper), logs/
│   ├── runs/                    All 1,800 committed Boltz-2 predicted structures (.cif) and confidence JSONs (8 arms)
│   ├── results/                 Committed CSV/JSON outputs, saved model joblib, study figures (results/figures/), provenance/, MANIFEST.sha256
│   └── docs/inspect_examples.pml  Optional PyMOL visualization script for case studies
│
├── cross_study/                 SUPPLEMENTARY COMBINED STUDY: Cohort A (15 proteins) alongside Cohort B (25-target PDB benchmark)
│   ├── Makefile                 Pipeline targets (all, features, evaluate, robustness, tables, figures, check-inputs, reproduce)
│   ├── combined_study/          Self-contained pipeline (clash features, LOPO/LOFO warning evaluation, tables t1..t10, figures fig1..fig6)
│   ├── data/                    Self-contained copies of Cohort A (600 seed-0 predictions + tables) & Cohort B tables + MANIFEST.sha256
│   └── results/                 Generated tables (results/tables/t1..t10), figures (results/figures/fig1..fig6), MANIFEST.sha256
│
└── screen_study/                PRELIMINARY PDB SCREEN (Stage 1): 33 candidate pockets screened across X-ray PDB structures
    ├── pyproject.toml & uv.lock Separate uv environment (requires numpy>=2.2, pandas>=3.1, gemmi>=0.7)
    ├── src/inducedfit/          Induced-fit screen library (alignment, noise floors, pocket/volume/contact metrics, verdict rules)
    ├── scripts/                 Stage 1 pipeline runners and table/figure builders (rerun_stage1.sh, final_verdicts.py, etc.)
    ├── slurm/                   SLURM job array template for cluster execution
    ├── data/ref/                Small reference inputs (LIT-PCBA template ligands, BioLiP/PLINDER artifact lists, KinConfBench, UniProt sequences)
    └── results/                 Committed Stage 1 outputs: tables/ (20 CSVs incl. stage1_verdicts.csv), fig/ (5 PNGs), gallery/stage1_examples.csv
```

---

## Key Concepts & Metrics

| Term | Definition |
|---|---|
| **Pocket & rigid core** | The *pocket* is the set of protein residues within 5 Å of either bound ligand in the experimental structures. The *rigid core* is the subset of residues that do not move between the apo, A, and B crystals; structures are superposed on the core before measuring pocket RMSD. |
| **Pocket error & correctness** | Cα RMSD (in Å) between a predicted pocket and its own reference crystal after core alignment. A prediction is **correct** if its pocket error is **≤ 2.0 Å**. |
| **Two-ligand preference** | For a protein, we check whether its ligand-A prediction is closer to crystal A and its ligand-B prediction is closer to crystal B: **own** (adapts to each ligand), **same** (both predictions are closer to the same crystal → *single-structure bias*), or **neither** (swapped or tied). |
| **Sampling arms** | Eight Boltz-2 runs crossing **seed** (0, 1) × **MSA depth** (256, 32) × **`step_scale`** (1.5 default, 1.2 broader exploration): `scale15`, `scale12`, `msa32_scale15`, `msa32_scale12`, `seed1_msa256_scale15`, `seed1_msa256_scale12`, `seed1_msa32_scale15`, `seed1_msa32_scale12`. |
| **Spread** | Mean pairwise Cα pocket RMSD across the 10 pairs among an input's 5 samples, averaged over all 45 inputs. |
| **Selection vs. generation failure** | An input where top-confidence is wrong (> 2.0 Å) is a **selection failure** if at least one of the 5 samples is correct (recoverable by better ranking), or a **generation failure** if all 5 samples are wrong (unrecoverable even by best-of-5 oracle). |
| **Zero-leakage warning model** | L2-regularised logistic regression (`C = 1`, standardized features) predicting whether a bound sample has pocket error > 2.0 Å using only reference-free features (`confidence_score`, `ligand_iptm`, `local_pocket_plddt`, `peer_pocket_rmsd_median`; 5- and 6-feature variants add `max_vdw_overlap_A` steric clash and `peer_ligand_rmsd_median_A`). |
| **LOPO / LOSO (LOFO)** | **Leave-one-protein-out** cross-validation holds out all 20 bound predictions of one protein at a time; **leave-one-superfamily-out** (called LOFO in `cross_study/`) holds out an entire structural family (e.g., all 9 kinases) at once. |
| **Top-2 diversity selection** | Reference-free rule (`conf1_plus_max_pocket_diff`) that keeps the top-confidence sample plus whichever of the other 4 samples has the largest pocket RMSD to it; an input succeeds if either kept sample is ≤ 2.0 Å. |

---

## Where Each Result Comes From

| Study Item | Notebook | Committed Output File(s) | Generating Code |
|---|---|---|---|
| Preliminary PDB screen (33 pockets, 25 analysable, 8/6/11) | NB 0, NB 1 | `screen_study/results/tables/stage1_verdicts.csv`, `set1_litpcba_runs.csv`, `set2_literature_runs.csv`, `screen_study/results/fig/*.png` | `screen_study/scripts/rerun_stage1.sh`, `final_verdicts.py` |
| Crystal-geometry verification (45 PDBs), 32-seq MSA subsampling, Boltz-2 8-arm inference & structure scoring (1,800 predictions) | NB 0 | `pocket_study/data/cases.csv`, `sampling/msa32_seed{0,1}/`, `results/msa_grid/msa_subsample_overlap.csv`, `runs/*/`, `data/scores/scores_*.csv` | `pocket_study/analysis/crystal_geometry.py`, `prepare_msa_subsamples.py`, `inference/run_boltz.sh`, `analysis/score_samples.py` |
| Task & flexibility schematics (Figure 1, Figure 2) | NB 1 | `figures/fig_task.{svg,png}`, `figures/fig_flexibility.{svg,png}` | `figures/make_figures.py` |
| 15-protein benchmark (Table 1, Figure 3) | NB 0, NB 1 | `pocket_study/data/cases.csv`, `pocket_study/results/supplementary/j_pdb_entry_metadata.csv`, `figures/fig_benchmark.{svg,png}` | `pocket_study/analysis/crystal_geometry.py`, `figures/make_figures.py` |
| Default & `step_scale=1.2` results (Table 2, Table 4, Figure 6) | NB 1 | `pocket_study/results/benchmark/master_comparison_table.csv`, `protein_by_protein_comparison.csv`, `figures/fig_preference.{svg,png}` | `pocket_study/analysis/analyze_benchmark.py`, `figures/make_figures.py` |
| 8-run sampling grid (Figure 5, Table 3, persistent misses, seed agreement, compute) | NB 1 | `pocket_study/results/msa_grid/grid_master_table.csv`, `grid_persistent_misses_audit.csv`, `grid_summary.json`, `pocket_study/results/provenance/grid_run_timing.csv`, `figures/fig_grid.{svg,png}` | `pocket_study/analysis/analyze_msa_grid.py`, `figures/make_figures.py` |
| Spread/accuracy tests & cutoff sweep (Table 5, Appendix F: 1.5/2.0/2.5 Å) | NB 1 | `pocket_study/results/msa_grid/grid_statistical_tests.csv`, `pocket_study/results/supplementary/g_cutoff_sweep.csv` | `pocket_study/analysis/analyze_msa_grid.py`, `pocket_study/analysis/supplementary/geometry.py` |
| Top-2 diversity selection (Table 6, Figure 9) | NB 2 | `pocket_study/results/selection_top2/top2_selection_summary.csv`, `top2_pooled_tests.csv`, `figures/fig_selection.{svg,png}` | `pocket_study/analysis/select_top2.py`, `pocket_study/pocket_warning/top2_selector.py` |
| Confidence vs. error (Figure 7 top) | NB 2 | `pocket_study/data/scores/scores_scale15.csv`, `scores_scale12.csv`, `figures/fig_confidence.{svg,png}` | `pocket_study/analysis/score_samples.py`, `figures/make_figures.py` |
| Error-warning models, ablations/VIF/calibration & standalone `.joblib` inference (Table 7, Figure 7 bottom) | NB 2 | `pocket_study/results/supplementary/pose_features_model_comparison.csv`, `pose_features_paired_auroc.csv`, `pose_features_clash_rule_checks.csv`, `a_bootstrap_ci.csv`, `f_feature_correlation.csv`, `d_calibration_ece.csv`, `pocket_study/results/pocket_warning/warning_comparison_summary.csv`, `final_model_summary.json`, `pocket_warning_model.joblib`, `figures/fig_warning.{svg,png}` | `pocket_study/pocket_warning/features.py`, `train_eval.py`, `predict.py`, `pocket_study/analysis/supplementary/{pose_features,ablations,collinearity,calibration}.py` |
| Combined Cohort A + B synthesis (tables `t1..t10`, `fig1..fig6`) | — | `cross_study/results/tables/t*.csv`, `cross_study/results/figures/fig*.{svg,png}` | `cross_study/combined_study/run_all.py` |

---

## Running Individual Components

### Primary Study (`pocket_study/`)

Run the entire CPU analysis pipeline (~9 minutes) or individual stages:

```bash
make pocket                          # full pocket_study pipeline
make -C pocket_study PY=$PWD/.venv/bin/python help
make -C pocket_study PY=$PWD/.venv/bin/python score   # optional: re-score all 1,800 structures in runs/ against crystals
```

**Applying the pretrained warning model** (`pocket_study/results/pocket_warning/pocket_warning_model.joblib`, a scikit-learn 1.6.1 `StandardScaler` + L2 `LogisticRegression` pipeline on the 4 base features) to any directory of Boltz-2 outputs:

```bash
cd pocket_study
PYTHONPATH=. ../.venv/bin/python -m pocket_warning.predict \
    --model results/pocket_warning/pocket_warning_model.joblib \
    --run-dir runs/scale15 --arm scale15 --output /tmp/risk.csv
```

Optional flags: `--protein-chain` (default `A`), `--ligand-chain` (default `B`). The output CSV includes `predicted_error_risk` plus diagnostic flags (`flag_incomplete_features`, `flag_out_of_training_range`, `flag_peer_count_differs`).

### Combined Study (`cross_study/`)

Rebuilds tables `t1..t10` and figures `fig1..fig6` from its self-contained `cross_study/data/` (~2 minutes):

```bash
make cross       # verifies data/MANIFEST.sha256, then rebuilds cross_study/results/
make reproduce   # rebuilds into a temp dir and verifies against results/MANIFEST.sha256 without touching results/
```

**Cohort B Stage 2–4 provenance:** `cross_study/data/cohort_b/tables/` holds 22 frozen summary CSVs (`stage1_verdicts.csv`, `stage2_primary.csv`, 5 `stage3_*.csv`, and 15 `stage4_*.csv`) vendored via `cross_study/combined_study/sync_inputs.py` on 2026-12-10 from the teammate repository [`https://github.com/floribau/ml-project2`](https://github.com/floribau/ml-project2) (branch `stage3`, working tree at commit `cb58844f9ad8f47c761cd387de35386b65b043df`). Only Stage 1 code is included in `screen_study/` here; Stages 2–4 (Flexpert-3D vs. crystallographic B-factor baseline, Boltz-2 population evaluation, and exploratory mitigations) were run in `floribau/ml-project2`, and `cross_study/data/cohort_b/tables/` (guarded by `cross_study/data/MANIFEST.sha256`) is the frozen versioned snapshot of those tables.

### Main Figures (`figures/`)

Redraws all 8 main SVG figures (and PNG copies when `rsvg-convert` is installed; skipped with a warning otherwise) into [`figures/`](figures/):

```bash
make figures
# or directly:
.venv/bin/python figures/make_figures.py
```

The 30 per-protein structure comparison panels (`figures/*_exp.png`, `figures/*_pred.png`) are static PyMOL renders comparing experimental reference pockets against top-confidence Boltz-2 predictions (companion PyMOL session script: `pocket_study/docs/inspect_examples.pml`).

### Preliminary PDB Screen (`screen_study/` — separate `uv` environment)

`screen_study/` requires newer library versions (`numpy>=2.2`, `pandas>=3.1`, `gemmi>=0.7`, `biotite`, `plip`, `pykvfinder`, `matplotlib`) that conflict with the pinned `pocket_study`/`cross_study` environment. It manages its own isolated environment via `uv`:

```bash
cd screen_study
uv sync
```

All Stage 1 output tables (`screen_study/results/tables/`), figures (`screen_study/results/fig/`), and gallery metadata (`screen_study/results/gallery/stage1_examples.csv`) are committed. Re-running Stage 1 from raw crystal structures does **not** require the gated Hugging Face snapshot (`https://huggingface.co/datasets/Honzus24/inducedfit-stage1`, which archives an earlier ~4.7 GB cluster run): `screen_study/scripts/prefetch_entries.py` (invoked automatically by `rerun_stage1.sh` via `run_set1_litpcba.sh` and `run_set2_literature.sh`) downloads all required updated mmCIF files directly from public RCSB Search/GraphQL and PDBe APIs into `$IFIT/raw/`:

```bash
export IFIT=/path/to/data/tree

# Example: prefetch & run a single target from scratch
uv run python scripts/prefetch_entries.py --name EXP_MAPK1 --uniprot P28482 \
    --ref-mol2 data/ref/litpcba_ligands/MAPK1/4qte_ligand.mol2 --cache-dir "$IFIT/raw" --log-dir "$IFIT/logs"
bash scripts/run_expansion.sh EXP_MAPK1 P28482 --ref-mol2 data/ref/litpcba_ligands/MAPK1/4qte_ligand.mol2

# Or re-run all 33 targets and rebuild Stage 1 tables & figures (~67 min sequential)
bash scripts/rerun_stage1.sh --workers 8
```

### Optional: Re-running Boltz-2 GPU Inference

All 1,800 Boltz-2 predictions are committed under `pocket_study/runs/` (GPU inference is not bit-reproducible across GPU models/drivers, so the committed runs serve as the reference). When re-running GPU inference, `boltz predict --model boltz2` (Boltz-2 v2.2.1) automatically downloads the pretrained model weights to `~/.boltz` (or `$BOLTZ_CACHE`) on first run:

```bash
.venv/bin/pip install -r requirements.txt -r requirements-gpu.txt
cd pocket_study
DRY_RUN=1 bash inference/run_boltz.sh all   # inspect commands without running
bash inference/run_boltz.sh scale15         # run one arm (or `all` for all 8 arms; also SLURM-ready via `sbatch`)
```

---

## Reproducibility, Data Provenance & System Requirements

- **SHA-256 verification:** `make check-reproducible` compares all generated CSV/JSON/SVG/joblib files of `pocket_study/` and `cross_study/` against `pocket_study/results/MANIFEST.sha256` and `cross_study/results/MANIFEST.sha256` (PNGs are excluded because `rsvg-convert` output bytes vary slightly by version). `cross_study/data/MANIFEST.sha256` guards all 632 input files of the combined study.
- **Benchmark definitions & MSAs:** The 15 proteins, 45 experimental PDB structures (`pocket_study/data/structures/`), and fixed residue masks (`pocket_study/data/cases/moving/*.json`, defining `core_positions` for Kabsch alignment and `pocket_positions` within 5 Å of either ligand) came from the CS-433 course assignment packet (4 proteins from `screen_study/` — EGFR, GRIA2, HSP90AA1, MAPK14 — and 11 added via supervisor-assisted PDB mining; per-structure origins in `pocket_study/data/reference_origins.csv`). Of the 15 full 256-sequence alignments (`pocket_study/sampling/msa/*.a3m`), 12 came from the assignment pilot (`pocket_study/data/baseline/`) and 3 (`GRIA2`, `HSP90AA1`, `MAPK14`) were built with the ColabFold MMseqs2 server (`pocket_study/sampling/msa_manifest.csv`); the 32-sequence subsamples (`msa32_seed0/`, `msa32_seed1/`) are generated deterministically by `pocket_study/analysis/prepare_msa_subsamples.py`.
- **Frozen cluster artifacts:** `pocket_study/runs/` (1,800 structures; `.npz` distance arrays are gitignored as the analysis never reads them) and `pocket_study/results/provenance/` (original cluster timing, GPU, and environment logs) are frozen reference snapshots.
- **Offline PDB metadata cache:** Release dates and resolutions for the 45 reference PDB entries are cached in `pocket_study/results/supplementary/pdb_raw/`, so the entire analysis runs offline once packages are installed.

| Resource | Requirement |
|---|---|
| **OS** | Unix-like system required (Linux or macOS; WSL on Windows) with `bash` and `make` |
| **Python** | 3.12 (tested with 3.12.12) |
| **RAM** | 8 GB |
| **Disk** | ~1 GB for repository + ~0.6 GB for `.venv` |
| **`rsvg-convert`** | Optional — needed only for PNG figure rendering (`librsvg2-bin` on Debian/Ubuntu, `librsvg2-tools` on Fedora/RHEL, `librsvg` via Homebrew); SVG figures and notebooks run without it |
| **`uv`** | Only needed if working inside `screen_study/` |
| **GPU** | Only needed if re-running Boltz-2 inference (`requirements-gpu.txt`) |

---

## Data, Software & License

- **Code and documentation:** MIT License ([LICENSE](LICENSE)).
- **Models, methods & visualization tools:**
  - **Boltz-2 (v2.2.1):** Passaro et al., "Boltz-2: Towards Accurate and Efficient Binding Affinity Prediction", *bioRxiv* 2025, [10.1101/2025.06.14.659707](https://doi.org/10.1101/2025.06.14.659707) (MIT, <https://github.com/jwohlwend/boltz>).
  - **PoseBusters clash criterion:** Buttenschoen, Morris & Deane, "PoseBusters: AI-based docking methods fail to generate physically valid poses or generalise to novel sequences", *Chemical Science* 15:3130–3139, 2024, [10.1039/D3SC04185A](https://doi.org/10.1039/D3SC04185A).
  - **Bondi van der Waals radii:** Bondi, "van der Waals Volumes and Radii", *J. Phys. Chem.* 68(3):441–451, 1964, [10.1021/j100785a001](https://doi.org/10.1021/j100785a001) (used for steric-clash overlap in `pocket_study/pocket_warning/pose_features.py` and `cross_study/combined_study/clash_features.py`).
  - **ColabFold / MMseqs2:** Mirdita et al., *Nature Methods* 19:679–682, 2022, [10.1038/s41592-022-01488-1](https://doi.org/10.1038/s41592-022-01488-1); Steinegger & Söding, *Nature Biotechnology* 35:1026–1028, 2017, [10.1038/nbt.3988](https://doi.org/10.1038/nbt.3988).
  - **PyMOL:** Schrödinger, LLC, *The PyMOL Molecular Graphics System* (<https://pymol.org>; open-source <https://github.com/schrodinger/pymol-open-source>), used for `figures/*_{exp,pred}.png` renders and `pocket_study/docs/inspect_examples.pml`.
- **External datasets & reference lists:**
  - **Protein Data Bank (RCSB / PDBe):** Berman et al., *Nucleic Acids Research* 28:235–242, 2000, [10.1093/nar/28.1.235](https://doi.org/10.1093/nar/28.1.235) (CC0 1.0, <https://www.wwpdb.org/about/usage-policies>).
  - **LIT-PCBA:** Tran-Nguyen, Jacquemard & Rognan, "LIT-PCBA: An Unbiased Data Set for Machine Learning and Virtual Screening", *J. Chem. Inf. Model.* 60:4263–4273, 2020, [10.1021/acs.jcim.0c00155](https://doi.org/10.1021/acs.jcim.0c00155) (<https://drugdesign.unistra.fr/LIT-PCBA/>).
  - **BioLiP:** Yang, Roy & Zhang, *Nucleic Acids Research* 41:D1096–D1103, 2013, [10.1093/nar/gks966](https://doi.org/10.1093/nar/gks966) (<https://zhanggroup.org/BioLiP/>).
  - **PLINDER:** Durairaj et al., *bioRxiv* 2024, [10.1101/2024.07.17.603955](https://doi.org/10.1101/2024.07.17.603955) (<https://github.com/plinder-org/plinder>, Apache-2.0).
  - **KinConfBench:** <https://github.com/THGLab/KinConfBench> (commit `d9bde663`; UC Regents research and not-for-profit use).
  - **UniProt:** The UniProt Consortium, *Nucleic Acids Research* 51:D523–D531, 2023, [10.1093/nar/gkac1052](https://doi.org/10.1093/nar/gkac1052) (<https://www.uniprot.org/>, CC BY 4.0).
- **Scientific Python stack & system tools:**
  - **GEMMI:** Wojdyr, *Journal of Open Source Software* 7:4200, 2022, [10.21105/joss.04200](https://doi.org/10.21105/joss.04200).
  - **NumPy:** Harris et al., *Nature* 585:357–362, 2020, [10.1038/s41586-020-2649-2](https://doi.org/10.1038/s41586-020-2649-2).
  - **SciPy:** Virtanen et al., *Nature Methods* 17:261–272, 2020, [10.1038/s41592-019-0686-2](https://doi.org/10.1038/s41592-019-0686-2).
  - **pandas:** McKinney, *Proc. 9th Python in Science Conf.*, 56–61, 2010, [10.25080/Majora-92bf1922-00a](https://doi.org/10.25080/Majora-92bf1922-00a).
  - **scikit-learn:** Pedregosa et al., *JMLR* 12:2825–2830, 2011.
  - **Biopython:** Cock et al., *Bioinformatics* 25:1422–1423, 2009, [10.1093/bioinformatics/btp163](https://doi.org/10.1093/bioinformatics/btp163).
  - **RDKit:** <https://www.rdkit.org>; **PyTorch:** <https://pytorch.org>; **Jupyter:** <https://jupyter.org>; **librsvg (`rsvg-convert`):** <https://gitlab.gnome.org/GNOME/librsvg>.
  - **`screen_study/` packages:** **Biotite** (Kunzmann & Hamacher, *BMC Bioinformatics* 19:346, 2018, [10.1186/s12859-018-2367-z](https://doi.org/10.1186/s12859-018-2367-z)), **Matplotlib** (Hunter, *CISE* 9:90–95, 2007, [10.1109/MCSE.2007.55](https://doi.org/10.1109/MCSE.2007.55)), **PLIP** (Adasme et al., *NAR* 49:W530–W534, 2021, [10.1093/nar/gkab294](https://doi.org/10.1093/nar/gkab294)), and **pyKVFinder** (Guerra et al., *BMC Bioinformatics* 22:607, 2021, [10.1186/s12859-021-04519-4](https://doi.org/10.1186/s12859-021-04519-4)).
