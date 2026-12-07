# Sensitivity Without Switching (`ml-project-combined`)

Unified, reproducible study combining:
- **Cohort A (Main Experimental Spine, read-only from `../ml-project2-2`):** 15 sequence-identical moving-pocket triples (`apo`, `holo A`, `holo B`, $\Delta \ge 2.0\text{ Å}$ Cα; 45 X-ray crystals, 44/45 pre-cutoff), 450 controlled NVIDIA H200 Boltz-2 diffusion draws (`step_scale` `1.5` vs. `1.2` $\times$ 5 samples), and 300-sample LOPO/LOFO selective-prediction evaluation.
- **Cohort B (Population Grounding, Exploratory Stage 4 Ablations & Counterfactuals, read-only from `../ml-project2`):** 25 tiered targets across 3,507 PDB entries (5,714 units, same-ligand & same-space-group noise floors, Stage 2 Flexpert-3D vs. B-factor baseline, Stage 3 per-residue partial $\rho$, 1,495 Stage 4 ablation GPU jobs (exploratory: upstream pre-registered tests H-Ctx-1/H-Init-1 not confirmed, H-Prior falsified; see REPORT.md §7), and 559 synthetic counterfactual complexes).
- **New Zero-Leakage Physical Bridge (`src/combined_study/`):** AST-verified zero-leakage PoseBusters Bondi van der Waals steric-clash and peer ligand-pose dispersion extractor over all 300 Cohort A bound mmCIFs, unified 15-fold LOPO & 6-fold Leave-One-Superfamily-Out (LOFO) selective UQ benchmarks, Cohort A/B reconciliation tables (`t1`–`t8`) plus robustness tables `t9` (accuracy cut-off sensitivity) and `t10` (paired protein-clustered AUROC differences, severe-clash threshold sweep), and six publication-grade vector SVG + 240-DPI PNG figures.

## Start Reading
- **[`REPORT_PLAIN.md`](REPORT_PLAIN.md)** — Plain-English report (revised 2026-12-07).
- **[`REPORT.md`](REPORT.md)** — Unified technical report (methods, tables, literature, caveats and a provenance disclosure for Cohort B). Revised 2026-12-07 after an internal referee review.
- **[`EXPLAINER.md`](EXPLAINER.md)** — Short 5-minute executive summary companion.

## Repository Map
| Path | Role |
|---|---|
| `src/combined_study/config.py` | Path resolution (`ML_PROJ2_TRIPLES`, `ML_PROJ2_ENSEMBLE`), 6-superfamily & 4-bridge-target registries, SHA-256 upstream provenance manifest |
| `src/combined_study/physics_audit.py` | Zero-leakage extractor for internal + PoseBusters steric clash + peer ligand RMSD features (AST-audited: zero crystal/label imports) |
| `src/combined_study/selective_uq.py` | 15-fold LOPO & 6-fold LOFO evaluation, 5,000-replicate protein-clustered bootstraps, Simpson's paradox hierarchy, Compressive-vs.-Permissive taxonomy |
| `src/combined_study/harmonize.py` | Strict non-pooling cross-study tables (`t1`–`t5`) bridging Cohort A and Cohort B |
| `src/combined_study/figures.py` | Cohesive vector SVG + 240-DPI PNG generator for Figures 1–6 |
| `scripts/run_all.py` | Single deterministic entrypoint rebuilding manifest, tables `t1`–`t10`, and `fig1`–`fig6` |
| `tests/test_combined_study.py` | Automated `unittest` suite (AST zero-leakage audit, Kabsch/vdW unit tests, exact cross-repo parity checks, completeness checks) |
| `results/provenance_manifest.json` | SHA-256 checksums and row counts of all 29 upstream CSVs from `ml-project2-2` and `ml-project2` |
| `results/tables/t1..t10.csv` | All 10 study tables (+ `bound300_oof_predictions.csv`) |
| `results/figures/fig1..fig6.{svg,png}` | All 6 publication figures |
| `cohort_a_triples/` | Packaged Cohort A (`ml-project2-2`) code, reports, audit, crystal structures, inputs/MSAs, trained `pocket_warning_model.joblib`, and scored results (399 MB raw `runs/` & binary `.pse` sessions excluded) |

## What the data support (short version)
- Boltz-2 at default settings places both ligands nearer their own crystal in 3/15 proteins (rank 0) and 4–5/15 under a crystal oracle, although 44/45 reference structures pre-date its training cutoff.
- 10/30 bound inputs per arm have no sample within 2 Å of the crystal; 8 of these 20 pools have a best sample at 2.0–2.5 Å (`t9`).
- Boltz `confidence_score` is the best error flag tested (pooled AUROC 0.81); no learned model or physics gate is distinguishable from it (`t10`).
- Lower `step_scale` widens ensemble spread (12/15 proteins; Holm-adjusted p = 0.10) without changing accuracy.
- Cohort B Stage 4 ablation and counterfactual results are exploratory; the upstream repository's pre-registered tests were not confirmed and its provenance record is incomplete (REPORT.md §7).

## Non-Destructive & Protocol Separation Rules
1. Upstream directories `../ml-project2-2` and `../ml-project2` are **never modified**.
2. Cohort A (Cα matched-triple RMSD, `potentials OFF`) and Cohort B (heavy-atom P2P `S/F`, crystal-PCA, `potentials ON/OFF`) are **never pooled** into a single averaged metric.

## Reproduce Everything Offline (~1 min on CPU)
```bash
PYTHONPATH=/home/richtj28/ml-project-combined/src /home/richtj28/boltz-env/bin/python /home/richtj28/ml-project-combined/scripts/run_all.py
PYTHONPATH=/home/richtj28/ml-project-combined/src /home/richtj28/boltz-env/bin/python -m unittest discover -s /home/richtj28/ml-project-combined/tests -v
```
