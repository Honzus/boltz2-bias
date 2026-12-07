"""Apply the audited corrections to the narrative documents.

Reads the pre-audit copies (REPORT.orig.md, report_2.orig.md, PRESENTATION_OUTLINE.orig.md,
scripts/inspect_examples.pml.orig), applies each replacement exactly once, writes the
corrected documents and records every before/after pair in audit/change_log.json, which
AUDIT.md §6 renders. Re-running is idempotent because it always starts from the .orig files.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

E: list[tuple[str, str, str, str, str]] = []  # (doc, finding_id, reason, old, new)


def edit(doc: str, finding: str, reason: str, old: str, new: str) -> None:
    E.append((doc, finding, reason, old, new))


# ------------------------------------------------------------------ REPORT.md
R = "REPORT.md"
edit(R, "P6d", "Attribution counts cite reference_origins.csv: 8 crystal files came from the student deposit; the 4 original proteins contribute 12 references, 4 of which were mined.",
     "Four proteins originated from our initial screen (`EGFR`, `GRIA2`, `HSP90AA1`, `MAPK14`; 8 of 45 references) and eleven were added via instructor-assisted PDB mining (37 of 45 references).",
     "Four proteins originated from our initial screen (`EGFR`, `GRIA2`, `HSP90AA1`, `MAPK14`) and eleven were added via instructor-assisted PDB mining. Of the 45 reference coordinate files, 8 (EGFR apo/A, GRIA2 A/B, HSP90AA1 A/B, MAPK14 A/B) were already in the student deposit and 37 were supplied by PDB mining, including 4 references for the original proteins (`reference_origins.csv`; tabulated in `results/supplementary/supplementary_summary.json`, section k).")

edit(R, "P1/P6b", "Diversity claim: report Holm-adjusted p, name the metric, and add the core-frame robustness check (section g).",
     "3. **Softer diffusion (`step_scale = 1.2`) significantly boosts conformational diversity (+38.0%) with an exploration–precision trade-off:** Lowering `step_scale` from `1.5` to `1.2` raises mean intra-ensemble pocket RMSD from **0.971 Å → 1.339 Å** (higher in `12 / 15` proteins; paired Wilcoxon $p = 0.026$),",
     "3. **Softer diffusion (`step_scale = 1.2`) widens conformational diversity (+38.0%) with an exploration–precision trade-off:** Lowering `step_scale` from `1.5` to `1.2` raises the mean peer pocket RMSD of the bound ensembles (the `peer_pocket_rmsd_median` feature, non-pocket superposition) from **0.971 Å → 1.339 Å** (higher in `12 / 15` proteins; paired Wilcoxon on per-protein means $p = 0.026$ unadjusted, Holm-adjusted $p = 0.10$ across the four pre-specified paired tests). A core-frame diversity metric that superposes on the rigid crystal core and includes the apo ensembles rises by 27% (0.79 → 1.00 Å; higher in `13 / 15` proteins; $p = 0.007$; `results/supplementary/g_core_frame_diversity.csv`), so the direction is robust to the alignment choice,")

edit(R, "P1", "State that the diversity increase is the only arm effect with unadjusted p < 0.05 and that it does not survive Holm adjustment on the primary metric.",
     "At $N = 15$ proteins, the diversity increase is statistically significant whereas the accuracy and oracle-apo gains are modest descriptive differences; across all 150 bound draws, the raw error rate rises slightly (`43.3% → 45.3%`).",
     "At $N = 15$ proteins, the diversity increase is the only arm effect with an unadjusted $p < 0.05$ (it does not survive Holm adjustment on the primary metric), whereas the accuracy and oracle-apo gains are modest descriptive differences; across all 150 bound draws, the raw error rate rises slightly (`43.3% → 45.3%`; per-protein Wilcoxon $p = 0.46$). All tests are in `results/supplementary/b_paired_tests.csv`.")

edit(R, "P1/P3", "Executive summary item 4: reproducible CI, the REN change is not robust to the tie rule, honest within-protein AUROC rounding, corrected pLDDT/consensus ranges.",
     "directionally beats `ligand_iptm` (**25 / 60**, $p = 0.157$) and `local_pocket_plddt` alone (**24 / 60**, $p = 0.131$), and improves two-ligand selection on `scale12` by restoring **Renin (`REN`)** from `A/A` to `A/B` via peer consensus. However, **`confidence_score` alone achieves significantly higher pooled AUROC (`0.811` vs. `0.743`; $\\Delta = +0.068$, 95% CI `[+0.019, +0.122]`)**—driven by between-protein baseline confidence ($\\rho = -0.851$) and LOPO fold-intercept variance—while **within-protein** macro-AUROC is virtually identical (`0.607` vs. `0.607`). *No* internal uncertainty signal detects **overconfident consensus collapse** (e.g., `HSP90AA1_B`, `PYL2_B`, `CSNK2A1_A`, `AURKA_B`), where all 5 draws lock onto the same wrong pocket with high `pLDDT` (`88–98`) and tight core consensus.",
     "directionally beats `ligand_iptm` (**25 / 60**; exact McNemar on errors caught $p = 0.38$) and `local_pocket_plddt` alone (**24 / 60**; $p = 0.34$), and changes one two-ligand outcome on `scale12` (**Renin (`REN`)** from `A/A` to `A/B` via peer consensus). That single change is not robust: the baseline's `A/A` label rests on a `0.008 Å` difference between the two crystal distances of the rank-0 `REN_B` model, and with any tie band of `0.01 Å` or wider the baseline becomes `neither` and the ML selection no longer gains a protein (`results/supplementary/g_tie_band_sensitivity.csv`). **`confidence_score` alone achieves higher pooled AUROC (`0.811` vs. `0.743`; $\\Delta = +0.068$, protein-clustered bootstrap 95% CI `[+0.017, +0.125]`)**—driven by between-protein baseline confidence ($\\rho = -0.851$) and LOPO fold-intercept variance—while **within-protein** macro-AUROC is virtually identical (`0.6065` vs. `0.6074`). *No* internal uncertainty signal detects **overconfident consensus collapse** (e.g., `HSP90AA1_B`, `PYL2_B`, `CSNK2A1_A`, `AURKA_B`), where all 10 draws across both arms miss the crystal while reporting local pocket `pLDDT` of `91–98` (`HSP90AA1_B` `97.4–97.8`, `PYL2_B` `93.6–94.8`, `CSNK2A1_A` `91.4–94.6`) and, for three of the four, tight ensembles (`AURKA_B` is the exception: local pLDDT `82–89` and peer RMSD `0.8–1.2 Å`, so it is confidently wrong but not tightly clustered).")

edit(R, "P5", "Timing/hardware claims now point at SLURM accounting and file timestamps; driver version marked unverifiable; MSA provenance and the Python-version source corrected; hparams use_templates flag explained.",
     "- **Timing, provenance & parity audit:** Day 1 single-protein timing on Aurora A (`3` states × `5` samples) completed in **43s** of GPU inference. Full execution completed in **500s** (`scale15`, 225 scored samples) and **489s** (`scale12`, 225 scored samples), **0** failed examples. Direct audit of `runs/{scale15,scale12}/boltz_results_inputs/lightning_logs/version_0/hparams.yaml` and `processed/manifest.json` confirms exact arm-to-arm parity (`step_scale: 1.5` vs. `1.2` is the sole differing parameter; zero templates; zero constraints; 15/15 MSA SHA-256 hashes verified; monotonic `rank 0..4` sorting by `confidence_score` across all 90 groups). *(Note: `Python 3.12.12` was used in `/home/richtj28/boltz-env` rather than the brief's suggested 3.11; all 45 reference structures are verified X-ray diffraction entries with resolution `1.20–3.31 Å`, median `2.10 Å`.)*",
     "- **Timing, provenance & parity audit (`results/provenance/`):** SLURM accounting (`sacct_jobs.txt`) records the Day 1 timing job (`boltz_time_aurka`, node `h200-02`, 4 min 42 s wall including model loading) and the production job (`boltz_450_arms`, node `h200-02`, 16 min 44 s wall for both arms, exit code 0, 1 GPU, 8 CPUs, 64 GB). File timestamps (`run_timing_from_mtimes.csv`) bracket the per-arm inference at **≈492 s** (`scale15`) and **≈480 s** (`scale12`) from the processed manifest to the last written confidence file; 225 CIFs and 225 confidence JSONs per arm, **0** failed inputs (`file_inventory.csv`). The GPU driver version is not verifiable from this repository (no GPU is visible from the login node; `nvidia_smi_h200-02.txt`). The two `hparams.yaml` files differ only in `step_scale: 1.5` vs. `1.2` (`hparams_diff.txt`); `processed/manifest.json` shows 0 inputs with templates, constraints or affinity requests (the `use_templates: true` entry in `hparams.yaml` is an architecture flag of the Boltz-2 checkpoint, not evidence that templates were supplied). All 15 MSA SHA-256 hashes and sequence counts match `sampling/msa_manifest.csv` (`msa_manifest_check.csv`); 12 alignments are the local pilot alignments and 3 (`GRIA2`, `HSP90AA1`, `MAPK14`) are new ColabFold alignments, as the manifest records, and every input of a protein uses the same alignment in both arms. `confidence_score` is non-increasing in `rank 0..4` in all 90 groups (`pocket_warning/test_pipeline.py`). *(Notes: `Python 3.12.12` was used rather than the 3.11 suggested in `sampling/README.md`; package versions are in `pip_freeze.txt` and `environment.json`. All 45 reference structures are X-ray diffraction entries with resolution `1.20–3.31 Å`, median `2.10 Å`, per the RCSB metadata in `results/supplementary/j_pdb_entry_metadata.csv`.)*")

edit(R, "P1", "Cutoff sweep and frame check now cite the supplementary tables that compute them.",
     "sweeping the cutoff (`1.5 / 2.0 / 2.5 Å`) shifts rank-0 bound accuracy from `13–14 → 16 → 21 / 30` (oracle `16–17 → 20 → 24 / 30`), while the two-ligand `nearer_holo` preference metric is completely threshold-free. *(Geometric sanity check: `score_samples.py` aligns onto `crystals[\"A\"]`'s core frame; direct superposition onto each model's own crystal differs by `≤ 0.0015 Å` across all 450 predictions with zero label or `nearer_holo` flips.)*",
     "sweeping the cutoff (`1.5 / 2.0 / 2.5 Å`) shifts rank-0 bound accuracy from `13–14 → 16 → 21 / 30` (oracle `16–17 → 20 → 24 / 30`; `results/supplementary/g_cutoff_sweep.csv`), while the two-ligand `nearer_holo` preference metric is threshold-free but, as the Renin case shows, can hinge on sub-0.01 Å differences (`g_narrow_nearer_holo_margins.csv` lists the three bound models whose two crystal distances differ by less than 0.1 Å). *(Geometric sanity check: `score_samples.py` aligns onto `crystals[\"A\"]`'s core frame; direct superposition onto each model's own crystal differs by `≤ 0.0015 Å` across all 450 predictions with zero label or `nearer_holo` flips; `g_reference_frame_check.csv`.)*")

edit(R, "P4", "The unit tests did not check the 300 production rows; the new pipeline tests do.",
     "- **Strict zero-leakage verification:** Unit tests (`pocket_warning/test_features.py`) audit the AST of `features.py` to guarantee zero crystal imports, verify Kabsch SE(3) invariance and synthetic 5-peer RMSD exactness, and confirm all **300** bound rows extracted with **`0` empty pockets** and **`0` incomplete features**.",
     "- **Strict zero-leakage verification:** Unit tests (`pocket_warning/test_features.py`) audit the AST of `features.py` for crystal imports and crystal-derived identifiers (a token-level guard, not a proof), verify Kabsch SE(3) invariance and synthetic 5-peer RMSD exactness, and exercise the extractor on the 30 pilot models. The production facts—**300** bound rows, **`0` empty pockets**, **`0` incomplete features**, 5 models per input, one-to-one join with the scorer labels—are asserted in `pocket_warning/test_pipeline.py` (and enforced at training time in `train_eval.py`).")

edit(R, "P3", "Per-protein audit: McNemar p-values replace unreproducible values.",
     "achieves significantly higher pooled AUROC (`0.811` vs. `0.743`; $\\Delta = +0.068$, protein-clustered 95% CI `[+0.019, +0.122]`).",
     "achieves higher pooled AUROC (`0.811` vs. `0.743`; $\\Delta = +0.068$, protein-clustered bootstrap 95% CI `[+0.017, +0.125]`, $B = 5{,}000$, seed `20251206`).")

edit(R, "P3", "Selection bullet: the REN two-ligand change is a single, tie-rule-dependent protein.",
     "and achieves **+1 two-ligand win** on `scale12` (`REN` restored from `A/A` to `A/B`).",
     "and changes one two-ligand outcome on `scale12` (`REN` from `A/A` to `A/B`); this is not a robust win, because the baseline's `A/A` depends on a `0.008 Å` margin (see §4 and `results/supplementary/g_tie_band_sensitivity.csv`).")

edit(R, "P1", "VIF rounded from the computed 2.755.",
     "its strong collinearity with `confidence_score` ($r = +0.795$, `VIF = 2.76` vs. `3.11` for `confidence_score`)",
     "its strong collinearity with `confidence_score` ($r = +0.795$, `VIF = 2.75` vs. `3.11` for `confidence_score`; `results/supplementary/f_feature_correlation.csv`)")

edit(R, "P1", "Statistics table: reproducible bootstrap CIs (seeded), ml_risk Spearman filled in, within-protein AUROC at 4 dp.",
     """| **Pooled OOF AUROC** (95% protein-clustered CI) | 0.743 `[0.544, 0.894]` | **0.811** `[0.635, 0.923]` | 0.527 `[0.342, 0.711]` | 0.714 `[0.552, 0.845]` |
| **Combined Precision@2** (95% protein-clustered CI) | **51.7%** `[28.3, 75.0]` | **51.7%** `[30.0, 73.3]` | 41.7% `[20.0, 66.7]` | 40.0% `[18.3, 63.3]` |
| **Between-protein Spearman $\\rho$** (vs. protein error rate) | — | **−0.851** | −0.378 | −0.707 |
| **Macro Within-Protein AUROC** (13 mixed-class proteins) | 0.607 | **0.607** | 0.469 | 0.526 |""",
     """| **Pooled OOF AUROC** (95% protein-clustered CI) | 0.743 `[0.542, 0.896]` | **0.811** `[0.637, 0.925]` | 0.527 `[0.336, 0.706]` | 0.714 `[0.549, 0.844]` |
| **Combined Precision@2** (95% protein-clustered CI) | **51.7%** `[30.0, 75.0]` | **51.7%** `[30.0, 73.3]` | 41.7% `[18.3, 65.0]` | 40.0% `[18.3, 61.7]` |
| **Between-protein Spearman $\\rho$** (raw score vs. protein error rate) | +0.731 | **−0.851** | −0.378 | −0.707 |
| **Macro Within-Protein AUROC** (13 mixed-class proteins) | 0.6065 | **0.6074** | 0.469 | 0.526 |""")

edit(R, "P1", "Header of the statistics section: name the script, seed and multiplicity policy.",
     "Because the 300 ligand-bound draws are clustered within **15 independent proteins**, we audited all ML and benchmark comparisons using **protein-clustered bootstrap 95% confidence intervals** ($B = 5{,}000$ protein resamples), paired protein-level tests, hierarchical discrimination decomposition, and superfamily-level CV:",
     "Because the 300 ligand-bound draws are clustered within **15 independent proteins**, we audited all ML and benchmark comparisons using **protein-clustered bootstrap 95% confidence intervals** ($B = 5{,}000$ protein resamples of the out-of-fold rows, seed `20251206`, no refitting), paired protein-level tests (Holm-adjusted across the four pre-specified arm/selector comparisons), hierarchical discrimination decomposition, and superfamily-level CV. Every value below is produced by `scripts/supplementary/run_all.py` and stored in `results/supplementary/supplementary_summary.json`:")

edit(R, "P1", "Within-protein tie wording, ECE binning stated, arm-specific AUROC at 4 dp.",
     "Inside individual proteins, `ml_risk` (`0.607`) and `confidence_score` (`0.607`) tie. Post-hoc ablations show two additive sources of the `-0.068` pooled AUROC drop: (i) fold-to-fold intercept/scale variance alone drops even a *univariate* `confidence_score` LOPO logistic regression from `0.811 → 0.783`, and (ii) fitting 3 additional correlated/noisy weights on 14 training proteins adds variance (`0.783 → 0.743`; calibration: OOF `Brier = 0.1991` vs. climatology `0.2468`, Brier Skill Score `0.193`, 5-bin `ECE = 0.086`, calibration slope `0.776`). Arm-specific LOPO models perform virtually identically (`scale15` AUROC `0.730`, `scale12` `0.741`), ruling out severe arm-level covariate shift.",
     "Inside individual proteins, `ml_risk` (`0.6065`) and `confidence_score` (`0.6074`) are indistinguishable. Post-hoc ablations show two additive sources of the `-0.068` pooled AUROC drop: (i) fold-to-fold intercept/scale variance alone drops even a *univariate* `confidence_score` LOPO logistic regression from `0.811 → 0.783`, and (ii) fitting 3 additional correlated/noisy weights on 14 training proteins adds variance (`0.783 → 0.743`; calibration: OOF `Brier = 0.1991` vs. climatology `0.2468`, Brier Skill Score `0.193`, `ECE = 0.086` with 5 equal-width probability bins (`0.131` with 10 equal-width bins, `0.12` with 5 quantile bins), calibration slope `0.776`). Arm-specific LOPO models perform virtually identically (`scale15` AUROC `0.730`, `scale12` `0.7405`), ruling out severe arm-level covariate shift.")

edit(R, "P1", "LOSO grouping is now an explicit table.",
     "- **Superfamily-level generalization (6-fold Leave-One-Superfamily-Out CV):** Holding out all 9 protein kinases as a single group (and both iGluRs together)",
     "- **Superfamily-level generalization (6-fold Leave-One-Superfamily-Out CV; grouping in `results/supplementary/e_superfamily_groups.csv`):** Holding out all 9 protein kinases as a single group (and both iGluRs together)")

edit(R, "P2", "Case study 1: corrected per-input ranges; rigid-core peer RMSD now computed (section g).",
     "In `HSP90AA1_B`, all 10 draws miss crystal B by `3.18–3.31 Å` (`scale15` mean `3.25 Å`, collapsing onto crystal A) while reporting `confidence = 0.923–0.936`, `ligand_iptm = 0.994–0.996`, `local_pocket_plddt = 97.4–97.8`, and tight pocket consensus (`scale12` peer RMSD `0.37–0.49 Å`; `scale15` `0.34–1.11 Å`, with `rank 4` inflated from `0.18 Å` rigid-core RMSD by non-pocket loop movement). In `AURKA_B`, all 10 draws miss by **9.2–10.1 Å** with `ligand_iptm = 0.981–0.984`.",
     "In `HSP90AA1_B`, all 10 draws miss crystal B by `3.18–3.31 Å` (`scale15` mean `3.25 Å`, collapsing onto crystal A) while reporting `confidence = 0.923–0.936`, `ligand_iptm = 0.994–0.996`, `local_pocket_plddt = 97.4–97.8`, and tight pocket consensus (`scale12` peer RMSD `0.37–0.49 Å`; `scale15` `0.34–1.11 Å`, where the non-pocket superposition inflates `rank 4`; after rigid-core superposition the peer RMSD is `0.14–0.20 Å` on the union predicted pocket and `0.18–0.23 Å` on the crystal pocket mask; `results/supplementary/g_core_frame_diversity.csv`). `PYL2_B` (`local_pocket_plddt` `93.6–94.8`, peer RMSD `0.27–0.57 Å`) and `CSNK2A1_A` (`91.4–94.6`, `0.33–0.87 Å`) behave the same way. In `AURKA_B`, all 10 draws miss by **9.2–10.1 Å** with `ligand_iptm = 0.981–0.984`, but its ensembles are *not* tight (`local_pocket_plddt` `82.2–88.7`, peer RMSD `0.83–1.21 Å`): it is a confident miss rather than a consensus collapse.")

edit(R, "P1", "Pose pathology numbers: state which Jaccard definition is quoted and cite the table.",
     "Across all 300 bound predictions, mean predicted-vs-crystal 5 Å pocket Jaccard overlap is `0.740` (`0.759` accurate vs. `0.716` wrong), and all 30 SMILES match crystal/predicted heavy-atom counts cleanly.",
     "Across all 300 bound predictions, the mean Jaccard overlap between the predicted 5 Å contact residues and the benchmark pocket mask (residues within 5 Å of either ligand) is `0.740` (`0.759` accurate vs. `0.716` wrong); against each ligand's own crystal contacts it is `0.818` (`0.890` vs. `0.727`). All 30 input SMILES match the predicted and crystal ligand heavy-atom counts (`results/supplementary/h_pose_pathology.csv`).")

edit(R, "P1", "Sequence-identity claim corrected: the kinases share ~40% identity, which strengthens, not weakens, the fold-dominance caveat.",
     "although all pairwise global sequence identities are `< 22%` (max `21.5%`, `EGFR–MET`), kinase fold dominance shapes both the structural findings and cross-superfamily ML calibration (LOFO AUROC `0.554`).",
     "the nine kinase constructs are homologous at the sequence level (global BLOSUM62 alignments: up to `42%` identity over aligned columns, `35%` over the full alignment length, `FGFR1–MET`; `EGFR–MET` `41%`; all kinase–kinase pairs `26–42%` over aligned columns; the two iGluR domains `GRIA2–GRIN1` `35%` over aligned columns and `29%` over the alignment length; every other pair involving a non-kinase `≤ 19%` over the alignment length; `results/supplementary/i_pairwise_sequence_identity.csv`), so the 15 proteins are not 15 independent folds, and kinase fold dominance shapes both the structural findings and cross-superfamily ML calibration (leave-one-superfamily-out AUROC `0.554`).")

edit(R, "P1", "PDB date audit now computed from RCSB metadata; cutoff cited; year range corrected.",
     "Auditing PDB deposition, release, and diffraction dates across all 45 crystals shows **44 / 45 structures (97.8%)** predate Boltz-2's official June 1, 2023 PDB training cutoff (1989–April 2023; only `EGFR_B` `37NA`, collected Dec 2025, is post-cutoff).",
     "Auditing PDB deposition and release dates across all 45 crystals (RCSB Data API, cached in `results/supplementary/pdb_raw/`, table `j_pdb_entry_metadata.csv`) shows **44 / 45 structures (97.8%)** were released before Boltz-2's PDB training cutoff of 2023-06-01 [1] (deposited 1992–May 2022, released 1994–April 2023; only `EGFR_B` `37NA`, collected 2025-12-03, deposited 2026-07-28 and released 2026-12-02, is post-cutoff).")

edit(R, "P8", "Add the eligibility-margin, apo≈B confound, post-hoc selector and multiplicity caveats.",
     "- **Non-pocket peer alignment sensitivity:** Following `sampling/pocket_warning.md`, `peer_pocket_rmsd_median` superposes all common non-pocket Cα atoms. Compared to rigid-core superposition ($r = 0.991$, Spearman $\\rho = 0.798$), mobile non-pocket tails/loops can inflate peer RMSD by up to `0.83–1.02 Å` on `TNKS2_B` and `HSP90AA1`.",
     "- **Non-pocket peer alignment sensitivity:** Following `sampling/pocket_warning.md`, `peer_pocket_rmsd_median` superposes all common non-pocket Cα atoms. Compared to rigid-core superposition on the same union pocket ($r = 0.991$, Spearman $\\rho = 0.798$), mobile non-pocket tails/loops inflate the peer RMSD by up to `0.79–1.02 Å` on `TNKS2_B` and `HSP90AA1` (`results/supplementary/g_core_frame_diversity.csv`).\n- **Benchmark eligibility margins and the apo ≈ B confound:** `TNKS2` (apo–A `2.05 Å`, A–B `2.06 Å`) and `REN` (`2.18 / 2.14 Å`) clear the `2.0 Å` eligibility rule by less than `0.2 Å`, and the rule does not constrain apo–B, which is below `1.1 Å` in 9 / 15 triples (`g_crystal_eligibility_margins.csv`). An apo-like prediction therefore scores as an accurate B pocket for those proteins; the `nearer_holo` metric, not the accuracy count, is the discriminating test.\n- **Post-hoc selector choice and multiplicity:** The `ligand_iptm`-at-`scale12` result (`18 / 30`) is the best of six prescribed selector × arm combinations and should be read as an observed maximum, not a pre-registered comparison; the sign test ($p = 0.50$) and the Holm-adjusted paired tests (`b_paired_tests.csv`) do not separate it from `rank 0`. The pooled-AUROC gap between `confidence_score` and `ml_risk` is the only comparison whose protein-clustered interval excludes zero, and percentile intervals from 15 clusters are approximate.")

edit(R, "P1", "Reproduction block lists provenance, supplementary statistics, tests and the claim checker.",
     """  ```bash
  PYTHONPATH=. python pocket_warning/test_features.py
  PYTHONPATH=. python -m pocket_warning.features --arm-dir scale15=runs/scale15 --arm-dir scale12=runs/scale12 --cases-csv cases.csv --output results/features_bound.csv
  PYTHONPATH=. python -m pocket_warning.train_eval --features results/features_bound.csv --scores scores_scale15.csv scores_scale12.csv --out-dir results/pocket_warning
  PYTHONPATH=. python scripts/analyze_benchmark.py --scale15 scores_scale15.csv --scale12 scores_scale12.csv --heldout-ml results/pocket_warning/heldout_risk_scores.csv --out-dir results/benchmark
  python scripts/make_figures.py
  ```""",
     """  ```bash
  PYTHONPATH=. python pocket_warning/test_features.py
  PYTHONPATH=. python -m pocket_warning.features --arm-dir scale15=runs/scale15 --arm-dir scale12=runs/scale12 --cases-csv cases.csv --output results/features_bound.csv
  PYTHONPATH=. python -m pocket_warning.train_eval --features results/features_bound.csv --scores scores_scale15.csv scores_scale12.csv --out-dir results/pocket_warning
  PYTHONPATH=. python scripts/analyze_benchmark.py --scale15 scores_scale15.csv --scale12 scores_scale12.csv --heldout-ml results/pocket_warning/heldout_risk_scores.csv --out-dir results/benchmark
  python scripts/collect_provenance.py                       # results/provenance/
  PYTHONPATH=. python -m scripts.supplementary.run_all       # results/supplementary/ (add --offline to skip RCSB)
  PYTHONPATH=. python scripts/make_figures.py
  PYTHONPATH=. python pocket_warning/test_pipeline.py
  PYTHONPATH=. python scripts/check_report_claims.py         # every number in this report vs. its source table
  ```
  `make all` runs the same sequence; `AUDIT.md` documents the audit that produced this version of the report.""")

edit(R, "P1", "Reference 1 now points at the peer-reviewed Boltz-2 text that states the cutoff.",
     "1. Passaro, S. et al. *Boltz-2: Towards Accurate and Efficient Binding Affinity Prediction.* bioRxiv (2025).",
     "1. Passaro, S. et al. *Boltz-2: Towards Accurate and Efficient Binding Affinity Prediction.* bioRxiv (2025); PMC12262699. States that the structural training data comprise PDB entries released before 2023-06-01.")

edit(R, "P1", "Top-1 regret quoted at 4 dp because two values sit at a rounding half-point.",
     "| **Within-Input Mean Top-1 Regret vs. Oracle (Å)** | 0.368 | 0.361 | **0.339** | 0.457 |",
     "| **Within-Input Mean Top-1 Regret vs. Oracle (Å)** | 0.3675 | 0.3613 | **0.3386** | 0.4569 |")

edit(R, "P1", "scale12 Boltz-confidence AUROC is 0.80649 (rounds to 0.806, not 0.807).",
     "| `scale12` | Boltz Confidence (lowest) | 30 | **16** | 14 | 53.3% | 64.0% | **0.807** | **0.774** |",
     "| `scale12` | Boltz Confidence (lowest) | 30 | **16** | 14 | 53.3% | 64.0% | **0.806** | **0.774** |")

edit(R, "P5", "Driver version could not be verified from any artifact; sacct confirms only the node.",
     "(`h200-02`, driver `580.95.05`, `Python 3.12.12`,",
     "(`h200-02` per `sacct`; driver version not verifiable from the repository, see `results/provenance/nvidia_smi_h200-02.txt`; `Python 3.12.12`,")

# ------------------------------------------------------------------ report_2.md
R2 = "report_2.md"
edit(R2, "P1", "Lay report: diversity sentence carries the multiplicity caveat and the robustness check.",
     "it widened conformational diversity by **38%** (average disagreement among the 5 sketches jumped from `0.97 Å` to `1.34 Å`, rising in `12` of `15` proteins—a statistically reliable increase, $p = 0.026$).",
     "it widened conformational diversity by **38%** (average disagreement among the 5 sketches jumped from `0.97 Å` to `1.34 Å`, rising in `12` of `15` proteins; $p = 0.026$ before, and $p = 0.10$ after, correcting for the four comparisons we tested. Measured instead against the rigid protein core and including the empty-pocket sketches, diversity rises in `13` of `15` proteins, $p = 0.007$, so the direction is solid even if the exact size is not).")

edit(R2, "P1/P3", "Lay report: CI from the seeded bootstrap; Renin rescue marked as tie-rule dependent.",
     "but Boltz's single overall confidence score wins cleanly on global ranking (`0.811` vs. `0.743`, protein-clustered 95% CI on the gap `[+0.019, +0.122]`).**",
     "but Boltz's single overall confidence score wins on global ranking (`0.811` vs. `0.743`, protein-clustered 95% CI on the gap `[+0.017, +0.125]`).**")
edit(R2, "P3", "Lay report: Renin selection win is not robust.",
     "and scored one modest two-drug win on `step_scale = 1.2` by rescuing **Renin** (lifting `both own` from `2/15` to `3/15`, a single-protein gain that is illustrative rather than statistically conclusive at $N = 15$).",
     "and changed one two-drug outcome on `step_scale = 1.2` by rescuing **Renin** (lifting `both own` from `2/15` to `3/15`). We do not count this as a win: Boltz's top pick for Renin's Ligand B sits `1.321 Å` from crystal A and `1.329 Å` from crystal B, a difference of less than one hundredth of an Ångström, so whether the baseline is scored as \"wrong crystal\" or as a tie depends on a rounding choice.")
edit(R2, "P3", "Lay report Story 2: state the fragility explicitly.",
     "Our warning model penalized the lone outlier and switched to sketch #2 (`0.61 Å` error), rescuing Renin's two-drug prediction!",
     "Our warning model penalized the lone outlier and switched to the second-ranked sketch (`0.61 Å` error), which clearly sits in the B pocket. (One honest footnote: the outlier itself was almost exactly halfway between the two crystals—`1.321 Å` from A versus `1.329 Å` from B—so the baseline's \"wrong crystal\" verdict is a coin-flip, and the rescue is best read as an illustration of peer consensus rather than a measured improvement.)")
edit(R2, "P2", "Lay report Story 1: computed ranges; AURKA is not a tight ensemble; rigid-core agreement corrected.",
     "a local pocket confidence of **97.4–97.8 out of 100**, and in the softer `1.2` setting all five sketches agree within **0.4–0.5 Å** (with core-aligned pocket agreement under `0.3 Å` in both settings)!",
     "a local pocket confidence of **97.4–97.8 out of 100**, and in the softer `1.2` setting all five sketches agree within **0.4–0.5 Å** (measured against the rigid protein core, the five sketches agree to within `0.14–0.24 Å` in both settings)! PYL2 and CK2α behave the same way. Aurora A's Ligand B is a different kind of failure: all ten sketches are wrong by more than 9 Å, yet they are *not* tightly clustered (sketch-to-sketch disagreement `0.8–1.2 Å`, local pocket confidence `82–89`), so it is a confident miss rather than an echo chamber.")
edit(R2, "P8", "Lay report closing caveats: diversity is not multiplicity-robust; kinases are homologous.",
     "large effects like the `+38%` wider diversity at `step_scale = 1.2` and Boltz confidence's global AUROC advantage are statistically solid, whereas 1- or 2-case differences",
     "Boltz confidence's global AUROC advantage is the one comparison whose confidence interval excludes zero; the `+38%` wider diversity at `step_scale = 1.2` is consistent in direction (12–13 of 15 proteins) but does not survive a correction for the four comparisons we ran; and 1- or 2-case differences")
edit(R2, "P8", "Lay report: kinase homology.",
     "**9 of the 15** belong to a single protein family (**protein kinases**).",
     "**9 of the 15** belong to a single protein family (**protein kinases**, which share up to about 40% sequence identity with one another).")

# ------------------------------------------------------------------ PRESENTATION_OUTLINE.md
P = "PRESENTATION_OUTLINE.md"
edit(P, "P5", "Slide 3: provenance-backed run description.",
     "on one **NVIDIA H200** GPU (`Boltz 2.2.1`, `seed = 0`, `200` steps, `3` recycles, identical `256`-seq MSAs, no templates, potentials **off**, `0` failures).",
     "on one **NVIDIA H200** GPU node (`h200-02`, SLURM job `329935`, 16 min 44 s wall for both arms; `Boltz 2.2.1`, `seed = 0`, `200` steps, `3` recycles, identical `256`-seq MSAs, no templates, potentials **off**, `0` failures; `results/provenance/`).")
edit(P, "P1", "Slide 3: diversity claim with robustness check.",
     "Lowering `step_scale` softens diffusion sharpness to encourage conformational exploration (+38% higher peer pocket RMSD: `0.97 Å → 1.34 Å`).",
     "Lowering `step_scale` softens diffusion sharpness to encourage conformational exploration (+38% higher peer pocket RMSD: `0.97 Å → 1.34 Å`, 12/15 proteins, $p = 0.026$ unadjusted / `0.10` Holm; core-frame metric incl. apo +27%, 13/15 proteins, $p = 0.007$).")
edit(P, "P1", "Slide 7: VIF value.",
     "`local_pocket_plddt` acts as a collinear suppressor ($r = +0.795$ with confidence).",
     "`local_pocket_plddt` acts as a collinear suppressor ($r = +0.795$ with confidence, `VIF = 2.75`).")
edit(P, "P2", "Slide 8: computed ranges; AURKA_B is not tight.",
     "1. **Overconfident Collapse (`HSP90AA1_B`, `PYL2_B`, `AURKA_B`):** 5/5 wrong (`3.26–9.65 Å`), yet `pLDDT 88–98`, `ipTM 0.98–0.995`, `peer RMSD < 0.6 Å`. *A tightly agreeing ensemble can still be wrong.*",
     "1. **Overconfident Collapse (`HSP90AA1_B`, `PYL2_B`; contrast `AURKA_B`):** 10/10 wrong across both arms (`HSP90AA1_B` `3.18–3.31 Å`, `PYL2_B` `3.13–3.35 Å`), yet local pocket `pLDDT 93.6–97.8`, `ipTM 0.976–0.996`, `peer RMSD ≤ 0.57 Å`. *A tightly agreeing ensemble can still be wrong.* `AURKA_B` is wrong by `9.2–10.1 Å` with `ipTM 0.98` but is **not** tight (peer RMSD `0.8–1.2 Å`, pLDDT `82–89`): a confident miss, not consensus collapse.")
edit(P, "P3", "Slide 8: Renin is tie-rule dependent.",
     "2. **ML Risk Win (`REN_B`, `scale12`):** Drops outlier `rank 0` (`peer RMSD 1.23 Å`, `1.33 Å` error) in favor of tight consensus `rank 1` (`peer RMSD 0.24 Å`, `0.61 Å` error), restoring `REN` to `A/B`.",
     "2. **Peer-consensus pick (`REN_B`, `scale12`):** Drops outlier `rank 0` (`peer RMSD 1.23 Å`, `1.33 Å` error) in favor of tight consensus `rank 1` (`peer RMSD 0.24 Å`, `0.61 Å` error). Caveat to say aloud: `rank 0` is `1.321 Å` from crystal A and `1.329 Å` from B, so the baseline's `A/A` is a `0.008 Å` call; with any tie band ≥ `0.01 Å` the baseline is a tie and ML gains no protein.")
edit(P, "P8", "Slide 9: honest statistics line.",
     "- **Benchmark scope:** 15 deliberately selected moving-pocket proteins—results characterize difficult conformational switches, not average rigid-pocket PDB performance.",
     "- **Benchmark scope:** 15 deliberately selected moving-pocket proteins (9 homologous kinases, up to ~40% identity)—results characterize difficult conformational switches, not average rigid-pocket PDB performance.\n- **Statistics at N = 15:** only the confidence-vs-ML pooled AUROC gap has a protein-clustered CI excluding zero; the diversity increase is consistent in direction but not multiplicity-robust; `18/30` vs `16/30` and the Renin change are descriptive. All numbers: `results/supplementary/`.")

# ------------------------------------------------------------------ inspect_examples.pml
PML = "scripts/inspect_examples.pml"
edit(PML, "P7", "Repository-relative instructions and computed rigid-core numbers.",
     "# Run from /home/richtj28/ml-project2-2:  pymol scripts/inspect_examples.pml",
     "# Run from the repository root:  pymol scripts/inspect_examples.pml")
edit(PML, "P1", "Rigid-core peer RMSD values from results/supplementary/g_core_frame_diversity.csv.",
     "# ipTM 0.994-0.996; rigid-core peer RMSD 0.18-0.25 A, all-nonpocket peer RMSD 0.34-1.11 A; scale12 0.37-0.49 A)",
     "# ipTM 0.994-0.996; rigid-core peer RMSD 0.14-0.20 A on the union predicted pocket (0.18-0.23 A on the crystal pocket mask),\n# all-nonpocket peer RMSD 0.34-1.11 A; scale12 0.37-0.49 A; see results/supplementary/g_core_frame_diversity.csv)")


def main() -> None:
    sources = {R: "REPORT.orig.md", R2: "report_2.orig.md", P: "PRESENTATION_OUTLINE.orig.md", PML: "scripts/inspect_examples.pml.orig"}
    texts = {doc: (ROOT / src).read_text() for doc, src in sources.items()}
    log = []
    for i, (doc, finding, reason, old, new) in enumerate(E, 1):
        n = texts[doc].count(old)
        if n != 1:
            raise SystemExit(f"edit {i} ({doc}, {finding}): expected exactly one occurrence, found {n}:\n{old[:120]}")
        texts[doc] = texts[doc].replace(old, new)
        log.append({"id": f"C{i:02d}", "document": doc, "finding": finding, "reason": reason, "before": old, "after": new})
    for doc, text in texts.items():
        (ROOT / doc).write_text(text)
    (ROOT / "audit" / "change_log.json").write_text(json.dumps(log, indent=2, ensure_ascii=False) + "\n")
    print(f"Applied {len(log)} corrections to {len(texts)} documents; change log at audit/change_log.json")


if __name__ == "__main__":
    main()
