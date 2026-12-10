# Sensitivity Without Switching (`ml-project-combined`)

Unified, reproducible study combining:
- **Cohort A (Main Experimental Spine, copied from `ml-project2-2` into `data/cohort_a/`):** 15 sequence-identical moving-pocket triples (`apo`, `holo A`, `holo B`, $\Delta \ge 2.0\text{ Å}$ Cα; 45 X-ray crystals, 44/45 pre-cutoff), 450 controlled NVIDIA H200 Boltz-2 diffusion draws (`step_scale` `1.5` vs. `1.2` $\times$ 5 samples), and 300-sample LOPO/LOFO selective-prediction evaluation.
- **Cohort B (Population Grounding, Exploratory Stage 4 Ablations & Counterfactuals, copied from `ml-project2` into `data/cohort_b/`):** 25 tiered targets across 3,507 PDB entries (5,714 units, same-ligand & same-space-group noise floors, Stage 2 Flexpert-3D vs. B-factor baseline, Stage 3 per-residue partial $\rho$, 1,495 Stage 4 ablation GPU jobs (exploratory: upstream pre-registered tests H-Ctx-1/H-Init-1 not confirmed, H-Prior falsified; see REPORT.md §7), and 559 synthetic counterfactual complexes).
- **New Zero-Leakage Physical Bridge (`combined_study/`):** AST-verified zero-leakage PoseBusters Bondi van der Waals steric-clash and peer ligand-pose dispersion extractor over all 300 Cohort A bound mmCIFs, unified 15-fold LOPO & 6-fold Leave-One-Superfamily-Out (LOFO) selective UQ benchmarks, Cohort A/B reconciliation tables (`t1`–`t8`) plus robustness tables `t9` (accuracy cut-off sensitivity) and `t10` (paired protein-clustered AUROC differences, severe-clash threshold sweep), and six publication-grade vector SVG + 240-DPI PNG figures.

## Start Reading
- **[`REPORT_PLAIN.md`](REPORT_PLAIN.md)** — Plain-English report (revised 2026-12-07).
- **[`REPORT.md`](REPORT.md)** — Unified technical report (methods, tables, literature, caveats and a provenance disclosure for Cohort B). Revised 2026-12-07 after an internal referee review.
- **[`EXPLAINER.md`](EXPLAINER.md)** — Short 5-minute executive summary companion.

## Repository Map
| Path | Role |
|---|---|
| `data/cohort_a/`, `data/cohort_b/` | Input data copied from the two upstream repositories (Cohort A: 7 tables and 600 predicted-structure files; Cohort B: 22 tables). Each has a `SOURCE.md` stating where every file comes from |
| `data/MANIFEST.sha256` | SHA-256 checksums of every input file (`make check-inputs`) |
| `combined_study/config.py` | Repo-relative paths (`data/`, `results/`), 6-superfamily & 4-bridge-target registries |
| `combined_study/clash_features.py` | Zero-leakage extractor for internal + PoseBusters steric clash + peer ligand RMSD features (AST-audited: zero crystal/label imports) |
| `combined_study/warning_evaluation.py` | 15-fold LOPO & 6-fold LOFO evaluation, 5,000-replicate protein-clustered bootstraps, Simpson's paradox hierarchy, Compressive-vs.-Permissive taxonomy (`t7`, `t8`) |
| `combined_study/robustness.py` | Robustness tables `t9` (accuracy cut-off sensitivity) and `t10` (paired AUROC differences, severe-clash threshold sweep) |
| `combined_study/cross_study_tables.py` | Strict non-pooling cross-study tables (`t1`–`t5`) bridging Cohort A and Cohort B |
| `combined_study/loading.py` | Shared helpers: read the Cohort A score tables, read one Cohort B table, pick the lowest-risk sample of an input |
| `combined_study/figures.py` | Cohesive vector SVG + 240-DPI PNG generator for Figures 1–6 |
| `combined_study/svg.py` | Drawing helpers used by `figures.py`: colour palette, text escaping, SVG header, and saving SVG + PNG |
| `combined_study/sync_inputs.py` | Maintainer script that copies the inputs from checkouts of the upstream repositories into `data/` (not needed to reproduce the study) |
| `combined_study/check_reproducible.py`, `checksums.py` | Checksum comparison of results (`make check-reproducible`) and inputs (`make check-inputs`) |
| `combined_study/run_all.py` | Single deterministic entrypoint rebuilding tables `t1`–`t10` and `fig1`–`fig6` (`make all`, i.e. `python -m combined_study.run_all`); `--only STEP[,STEP]` runs single steps and `--out-dir DIR` writes somewhere other than `results/` |
| `tests/test_clash_features.py`, `test_results.py`, `test_inputs.py` | Automated `unittest` suite: AST zero-leakage audit, Kabsch/vdW unit test and feature parity check; numbers in the committed tables; input checksums and completeness of the deliverables |
| `results/MANIFEST.sha256` | SHA-256 checksums of every table CSV and figure SVG (`make check-reproducible`) |
| `results/tables/t1..t10.csv` | All 10 study tables (+ `bound300_oof_predictions.csv`) |
| `results/figures/fig1..fig6.{svg,png}` | All 6 publication figures |

## What the data support (short version)
- Boltz-2 at default settings places both ligands nearer their own crystal in 3/15 proteins (rank 0) and 4–5/15 under a crystal oracle, although 44/45 reference structures pre-date its training cutoff.
- 10/30 bound inputs per arm have no sample within 2 Å of the crystal; 8 of these 20 pools have a best sample at 2.0–2.5 Å (`t9`).
- Boltz `confidence_score` is the best error flag tested (pooled AUROC 0.81); no learned model or physics gate is distinguishable from it (`t10`).
- Lower `step_scale` widens ensemble spread (12/15 proteins; Holm-adjusted p = 0.10) without changing accuracy.
- Cohort B Stage 4 ablation and counterfactual results are exploratory; the upstream repository's pre-registered tests were not confirmed and its provenance record is incomplete (REPORT.md §7).

## Non-Destructive & Protocol Separation Rules
1. The upstream repositories `ml-project2-2` and `ml-project2` are **never modified**; this repository works on its own copy of their files in `data/`.
2. Cohort A (Cα matched-triple RMSD, `potentials OFF`) and Cohort B (heavy-atom P2P `S/F`, crystal-PCA, `potentials ON/OFF`) are **never pooled** into a single averaged metric.

## Reproduce Everything Offline (~2 min on CPU)
Needs Python 3.12 with the packages in `requirements.txt` (`pip install -r requirements.txt`) and, for the PNG copies of the figures, the system tool `rsvg-convert` (package `librsvg`); without it only the SVG figures are written. Run from the repository root:
```bash
make all                 # rebuild tables t1..t10 and figures fig1..fig6 in results/ from data/
make test                # unit tests
make check-reproducible  # tables and SVG figures are byte-identical to results/MANIFEST.sha256
```
`make help` lists all targets; `make check-inputs` verifies `data/`; `make PY=/path/to/python all` selects another interpreter.

Each pipeline step also has its own target, in this order: `make features`, `make evaluate`, `make robustness`, `make tables`, `make figures`. To try a change without touching `results/`, write into another directory and compare it with the published checksums:
```bash
python -m combined_study.run_all --out-dir /tmp/try
python -m combined_study.check_reproducible --results-dir /tmp/try
```
