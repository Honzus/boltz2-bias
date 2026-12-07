# Can Boltz-2 Find the Right Protein Pocket When the Ligand Changes?

**Protein Pocket Benchmark — Controlled Multi-Sample Diffusion Study & Zero-Leakage Pocket-Error Warning Model**

---

## 1. Executive Summary

When two different small-molecule ligands bind the same protein and induce a measurable conformational rearrangement ($\ge 2.0\text{ Å}$ pocket backbone shift), does **Boltz-2** adapt its predicted binding pocket to each ligand—or does it collapse onto one preferred shape (**single-structure bias**)?

Building on a one-sample pilot where **13 of 15** proteins collapsed both bound predictions toward the same experimental crystal, we executed a strictly controlled **450-prediction experiment** (`15 proteins × 3 states × 2 step scales × 5 diffusion samples`) on a single **NVIDIA H200** GPU (`Boltz 2.2.1`, `seed = 0`, `200` diffusion steps, `3` recycles, `256`-sequence fixed MSAs, no templates, inference potentials **off**; `0` failed jobs) and trained a zero-leakage **Leave-One-Protein-Out (LOPO)** pocket-error warning classifier on all **300 ligand-bound samples**.

Our four main findings on this 15-protein benchmark:

1. **Single-structure bias persists under multi-sample diffusion:** Selecting the highest-confidence sample (`rank 0`), only **3 / 15** proteins at `step_scale = 1.5` (`GRIA2`, `NTRK2`, `REN`) and **2 / 15** at `step_scale = 1.2` (`GRIA2`, `NTRK2`) place both ligands closer to their own experimental crystal.
2. **Sampling failure dominates over selection failure:** Even a retrospective **crystal oracle** (best of 5 by true RMSD) recovers only **20 / 30** ligand-bound pockets in each arm (**10 / 30** bound inputs have *0 of 5* accurate samples) and at most **5 / 15** two-ligand pairs (`scale12`).
3. **Softer diffusion (`step_scale = 1.2`) widens conformational diversity (+38.0%) with an exploration–precision trade-off:** Lowering `step_scale` from `1.5` to `1.2` raises the mean peer pocket RMSD of the bound ensembles (the `peer_pocket_rmsd_median` feature, non-pocket superposition) from **0.971 Å → 1.339 Å** (higher in `12 / 15` proteins; paired Wilcoxon on per-protein means $p = 0.026$ unadjusted, Holm-adjusted $p = 0.10$ across the four pre-specified paired tests). A core-frame diversity metric that superposes on the rigid crystal core and includes the apo ensembles rises by 27% (0.79 → 1.00 Å; higher in `13 / 15` proteins; $p = 0.007$; `results/supplementary/g_core_frame_diversity.csv`), so the direction is robust to the alignment choice, unlocks two additional **apo** pockets under the oracle (**9/15 → 11/15**, exact McNemar $p = 0.500$), and enables **highest `ligand_iptm`** to reach the highest observed usable bound accuracy (**18 / 30** vs. **16 / 30** for `rank 0`, sign test $p = 0.500$; median pocket RMSD **1.084 Å** vs. **1.647 Å**, Wilcoxon $p = 0.639$). At $N = 15$ proteins, the diversity increase is the only arm effect with an unadjusted $p < 0.05$ (it does not survive Holm adjustment on the primary metric), whereas the accuracy and oracle-apo gains are modest descriptive differences; across all 150 bound draws, the raw error rate rises slightly (`43.3% → 45.3%`; per-protein Wilcoxon $p = 0.46$). All tests are in `results/supplementary/b_paired_tests.csv`.
4. **Honest held-out evaluation of the pocket-error warning model:** Under strict LOPO cross-validation, our 4-feature L2 logistic regression (`C = 1.0`) **ties Boltz's `confidence_score`** at equal review effort (**31 / 60** warnings catch real errors; **29** false alarms; `51.7%` Precision@2, protein-clustered 95% CI `[28.3%, 75.0%]`; **66.0%** of the 47 oracle-catchable errors), directionally beats `ligand_iptm` (**25 / 60**; exact McNemar on errors caught $p = 0.38$) and `local_pocket_plddt` alone (**24 / 60**; $p = 0.34$), and changes one two-ligand outcome on `scale12` (**Renin (`REN`)** from `A/A` to `A/B` via peer consensus). That single change is not robust: the baseline's `A/A` label rests on a `0.008 Å` difference between the two crystal distances of the rank-0 `REN_B` model, and with any tie band of `0.01 Å` or wider the baseline becomes `neither` and the ML selection no longer gains a protein (`results/supplementary/g_tie_band_sensitivity.csv`). **`confidence_score` alone achieves higher pooled AUROC (`0.811` vs. `0.743`; $\Delta = +0.068$, protein-clustered bootstrap 95% CI `[+0.017, +0.125]`)**—driven by between-protein baseline confidence ($\rho = -0.851$) and LOPO fold-intercept variance—while **within-protein** macro-AUROC is virtually identical (`0.6065` vs. `0.6074`). *No* internal uncertainty signal detects **overconfident consensus collapse** (e.g., `HSP90AA1_B`, `PYL2_B`, `CSNK2A1_A`, `AURKA_B`), where all 10 draws across both arms miss the crystal while reporting local pocket `pLDDT` of `91–98` (`HSP90AA1_B` `97.4–97.8`, `PYL2_B` `93.6–94.8`, `CSNK2A1_A` `91.4–94.6`) and, for three of the four, tight ensembles (`AURKA_B` is the exception: local pLDDT `82–89` and peer RMSD `0.8–1.2 Å`, so it is confidently wrong but not tightly clustered).

---

## 2. Dataset, Attribution & Pilot Motivation

### Dataset Explanation
> *"We first collected experimental protein–ligand structures and ran an initial prediction benchmark. After consultation with our instructor, we simplified the design to one fixed sequence and three structures per protein. We kept four proteins from our original work. Our instructor helped mine the Protein Data Bank for eleven more. We then compared the empty pocket (apo), the pocket with ligand A and the same pocket with ligand B for each of the 15 proteins."*

- **Benchmark composition:** 15 deliberately selected proteins (`cases.csv`) × 3 experimental states (`apo`, `holo A`, `holo B`) = **45 crystal structures** (`structures/*.cif.gz`, `reference_origins.csv`). Four proteins originated from our initial screen (`EGFR`, `GRIA2`, `HSP90AA1`, `MAPK14`) and eleven were added via instructor-assisted PDB mining. Of the 45 reference coordinate files, 8 (EGFR apo/A, GRIA2 A/B, HSP90AA1 A/B, MAPK14 A/B) were already in the student deposit and 37 were supplied by PDB mining, including 4 references for the original proteins (`reference_origins.csv`; tabulated in `results/supplementary/supplementary_summary.json`, section k).
- **Geometry & accuracy definitions (`scripts/triple.py`, `scripts/score_samples.py`):**
  - All three structures per protein share the exact same construct sequence (`label_seq_id` verified residue-by-residue).
  - A rigid **core** ($\ge 20$ residues) is defined strictly disjoint from the **binding pocket** ($\ge 10$ residues, resolved residues within 5 Å of either bound ligand, $\ge 70\%$ shared crystal coverage).
  - Every benchmark protein has experimental pocket Cα RMSD $\ge 2.0\text{ Å}$ for both **apo vs. A** and **A vs. B** after Kabsch SVD superposition on the core.
  - **Pocket error (`own_pocket_rmsd`):** Cα RMSD over pocket residues between a predicted structure and its own crystal after core alignment. A pocket is **accurate** if $\le 2.0\text{ Å}$ (`wrong_pocket = 0`) and an **error** if $> 2.0\text{ Å}$ (`wrong_pocket = 1`).
  - **Two-ligand preference (`nearer_holo`):** For each protein, pairing selected A and B predictions, we count proteins where **both favor their own crystal** (`A→A, B→B`), **both favor the same crystal** (`A→A, B→A` or `A→B, B→B`), or **neither** (a swap `A→B, B→A` or a tie within $10^{-6}\text{ Å}$).
- **Why fresh uniform runs were needed:** The one-sample pilot (`baseline/pilot_scores.csv`: **8 / 15** apo accurate, **17 / 30** bound accurate, **2 / 15** both own vs. **13 / 15** both same) combined 11 archived student predictions (inference potentials ON, server holo MSAs, unrecorded step scale) with 34 local pilot runs (Boltz 2.2.1, `step_scale = 1.5`, potentials OFF, 256-seq MSA cap). All empirical claims below come strictly from the fresh, uniform 450-prediction runs.

---

## 3. Experimental Design & Reproducibility

Both arms ran sequentially on the **exact same physical NVIDIA H200 GPU** (`h200-02` per `sacct`; driver version not verifiable from the repository, see `results/provenance/nvidia_smi_h200-02.txt`; `Python 3.12.12`, `Boltz 2.2.1`, `PyTorch 2.15.0+cu132`, `gemmi 0.6.5`, `scikit-learn 1.6.1`) with identical fixed precomputed alignments (`sampling/msa/*.a3m`, $\le 256$ unique sequences, verified via `sampling/msa_manifest.csv`):

```bash
boltz predict sampling/inputs --model boltz2 --out_dir runs/scale15 --seed 0 --diffusion_samples 5 --step_scale 1.5 --sampling_steps 200 --recycling_steps 3 --max_msa_seqs 256 --max_parallel_samples 1
python scripts/score_samples.py runs/scale15 scores_scale15.csv --arm scale15

boltz predict sampling/inputs --model boltz2 --out_dir runs/scale12 --seed 0 --diffusion_samples 5 --step_scale 1.2 --sampling_steps 200 --recycling_steps 3 --max_msa_seqs 256 --max_parallel_samples 1
python scripts/score_samples.py runs/scale12 scores_scale12.csv --arm scale12
```

- **Timing, provenance & parity audit (`results/provenance/`):** SLURM accounting (`sacct_jobs.txt`) records the Day 1 timing job (`boltz_time_aurka`, node `h200-02`, 4 min 42 s wall including model loading) and the production job (`boltz_450_arms`, node `h200-02`, 16 min 44 s wall for both arms, exit code 0, 1 GPU, 8 CPUs, 64 GB). File timestamps (`run_timing_from_mtimes.csv`) bracket the per-arm inference at **≈492 s** (`scale15`) and **≈480 s** (`scale12`) from the processed manifest to the last written confidence file; 225 CIFs and 225 confidence JSONs per arm, **0** failed inputs (`file_inventory.csv`). The GPU driver version is not verifiable from this repository (no GPU is visible from the login node; `nvidia_smi_h200-02.txt`). The two `hparams.yaml` files differ only in `step_scale: 1.5` vs. `1.2` (`hparams_diff.txt`); `processed/manifest.json` shows 0 inputs with templates, constraints or affinity requests (the `use_templates: true` entry in `hparams.yaml` is an architecture flag of the Boltz-2 checkpoint, not evidence that templates were supplied). All 15 MSA SHA-256 hashes and sequence counts match `sampling/msa_manifest.csv` (`msa_manifest_check.csv`); 12 alignments are the local pilot alignments and 3 (`GRIA2`, `HSP90AA1`, `MAPK14`) are new ColabFold alignments, as the manifest records, and every input of a protein uses the same alignment in both arms. `confidence_score` is non-increasing in `rank 0..4` in all 90 groups (`pocket_warning/test_pipeline.py`). *(Notes: `Python 3.12.12` was used rather than the 3.11 suggested in `sampling/README.md`; package versions are in `pip_freeze.txt` and `environment.json`. All 45 reference structures are X-ray diffraction entries with resolution `1.20–3.31 Å`, median `2.10 Å`, per the RCSB metadata in `results/supplementary/j_pdb_entry_metadata.csv`.)*
- **Why compare `step_scale = 1.5` vs. `1.2`?** In Boltz-2's `AtomDiffusion.sample` Euler reverse-diffusion update (following AlphaFold3 Algorithm 18), coordinates evolve as $\mathbf{x}_t = \mathbf{x}_{\hat{t}} + \eta \, (\sigma_t - \hat{t}) \, (\mathbf{x}_{\hat{t}} - \hat{\mathbf{x}}_0(\mathbf{x}_{\hat{t}}, \hat{t})) / \hat{t}$, where $\eta = \texttt{step\_scale}$ and $\sigma_t - \hat{t} < 0$. Scaling the deterministic denoising drift $\eta > 1$ relative to the injected stochastic churn (`noise_scale = 1.003`, `gamma_0 = 0.8`) acts as an effective inverse-temperature / mode-sharpening factor; lowering `step_scale` from `1.5` to `1.2` relaxes mode concentration to test whether broader conformational sampling overcomes single-structure bias.

---

## 4. Master Comparison Results & Sampling Diagnostics

All usable selectors choose from the **exact same 5-sample pools** using one fixed tie-break rule (**smaller Boltz `rank`**). The retrospective crystal **Oracle (best of 5)** is kept separate as an upper bound measuring whether sampling succeeded.

![Figure 1. Multi-Sample Pocket Recovery and Two-Ligand State Discrimination](results/figures/fig1_master_comparison.png)

### Master Results Table (`results/benchmark/master_comparison_table.csv`)

| Category | Setting | Selection Rule | Apo Accurate ( / 15) | Bound Accurate ( / 30) | Both Own Ref ( / 15) | Both Same Ref ( / 15) | Swap / Tie ( / 15) | Bound Median RMSD (Å) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **Usable selector** | `scale15` | Highest Boltz confidence (`rank 0`) | 8 | 16 | 3 | 10 | 2 | 1.853 |
| **Usable selector** | `scale15` | Highest `ligand_iptm` *(bound only)* | N/A | 16 | 3 | 10 | 2 | 1.758 |
| **Usable selector** | `scale15` | Lowest held-out ML risk *(bound only)* | N/A | 16 | 3 | 10 | 2 | 1.853 |
| **Usable selector** | `scale12` | Highest Boltz confidence (`rank 0`) | **9** | 16 | 2 | 12 | 1 | 1.647 |
| **Usable selector** | `scale12` | Highest `ligand_iptm` *(bound only)* | N/A | **18** | **3** | 12 | **0** | **1.084** |
| **Usable selector** | `scale12` | Lowest held-out ML risk *(bound only)* | N/A | 16 | **3** | 11 | 1 | 1.647 |
| *Retrospective upper bound* | *`scale15`* | *Best of 5 by crystal error (oracle)* | *9* | *20* | *4* | *11* | *0* | *0.994* |
| *Retrospective upper bound* | *`scale12`* | *Best of 5 by crystal error (oracle)* | *11* | *20* | *5* | *10* | *0* | *0.992* |

### Sampling Failure vs. Selection Failure Across All 15 Proteins

![Figure 2. Per-Protein Sampling vs. Selection Landscape](results/figures/fig2_protein_landscape.png)

| Arm | State | Rank-0 Accurate | Selection Miss ($\ge 1/5$ accurate, rank 0 wrong) | Sampling Miss ($0/5$ accurate) |
|---|---|---:|---:|---:|
| `scale15` | `apo` (15) | 8 | 1 (`GRIA2`) | 6 |
| `scale15` | `A` (15) | 8 | 2 (`FGFR1`, `MAPK14`) | 5 |
| `scale15` | `B` (15) | 8 | 2 (`MAP4K4`, `MET`) | 5 |
| `scale12` | `apo` (15) | 9 | 2 (`AURKA`, `PYL2`) | 4 |
| `scale12` | `A` (15) | 8 | 3 (`MAP4K4`, `MAPK14`, `TNKS2`) | 4 |
| `scale12` | `B` (15) | 8 | 1 (`MAP4K4`) | 6 |

**Key structural insights:**
- **Sampling misses dominate:** Nine bound inputs fail `0/5` across *both* step scales (`AURKA_B` best `9.22 Å`, `EGFR_A` `3.34 Å`, `HSP90AA1_B` `3.18 Å`, `PYL2_B` `3.13 Å`, `MET_A` `3.43 Å`, `FGFR1_B` `2.59 Å`, `GRIN1_B` `2.33 Å`, `CSNK2A1_A` `2.09 Å`, `CDK2_A` `2.04 Å`).
- **Swaps explain the "neither" column:** At `rank 0`, `FGFR1` (`scale15`) and `MAP4K4` (both arms) literally **swapped** states (`A→B` and `B→A`). At `scale12`, `FGFR1_A` shifted onto crystal A (`0.55 Å`), and `MAP4K4` sampled *both* true pockets (`rank 3` at `0.96 Å` for A, `rank 4` at `1.69 Å` for B), allowing `ligand_iptm` to pick the accurate `MAP4K4_A` model and reach **18 / 30** bound accuracy.
- **Accuracy $\neq$ state discrimination, and threshold sensitivity:** In `TNKS2` (`scale15`), all 5 predictions of A (`1.94–1.99 Å`) and B (`0.31 Å`) pass the $\le 2.0\text{ Å}$ accuracy cutoff, yet all 10 remain closer to crystal B (`B/B`) because crystals A and B are only `2.06 Å` apart. Across all 300 bound draws, `19` samples sit within `±0.15 Å` of the `2.0 Å` cutoff (`TNKS2_A`, `CDK2_A`, `CSNK2A1_A`, `MAP4K4_B`); sweeping the cutoff (`1.5 / 2.0 / 2.5 Å`) shifts rank-0 bound accuracy from `13–14 → 16 → 21 / 30` (oracle `16–17 → 20 → 24 / 30`; `results/supplementary/g_cutoff_sweep.csv`), while the two-ligand `nearer_holo` preference metric is threshold-free but, as the Renin case shows, can hinge on sub-0.01 Å differences (`g_narrow_nearer_holo_margins.csv` lists the three bound models whose two crystal distances differ by less than 0.1 Å). *(Geometric sanity check: `score_samples.py` aligns onto `crystals["A"]`'s core frame; direct superposition onto each model's own crystal differs by `≤ 0.0015 Å` across all 450 predictions with zero label or `nearer_holo` flips; `g_reference_frame_check.csv`.)*

---

## 5. Pocket-Error Warning Model (Zero-Leakage LOPO Evaluation)

### Methodology & Leakage Safeguards
- **Four prediction-time features (`pocket_warning/features.py`):**
  1. `confidence_score` (from `confidence_*.json`)
  2. `ligand_iptm` (from `confidence_*.json`)
  3. `local_pocket_plddt`: mean Cα pLDDT (`_atom_site.B_iso_or_equiv`) over protein chain `A` residues with $\ge 1$ heavy atom within **5.0 Å** of a predicted ligand (`B`) heavy atom.
  4. `peer_pocket_rmsd_median`: median pairwise pocket Cα RMSD to the 4 peer samples of the same `(protein, ligand, arm)` using the **union** of the 5 peers' predicted 5 Å contact residues, aligned via Kabsch SVD on all common **non-pocket** Cα atoms.
- **Strict zero-leakage verification:** Unit tests (`pocket_warning/test_features.py`) audit the AST of `features.py` for crystal imports and crystal-derived identifiers (a token-level guard, not a proof), verify Kabsch SE(3) invariance and synthetic 5-peer RMSD exactness, and exercise the extractor on the 30 pilot models. The production facts—**300** bound rows, **`0` empty pockets**, **`0` incomplete features**, 5 models per input, one-to-one join with the scorer labels—are asserted in `pocket_warning/test_pipeline.py` (and enforced at training time in `train_eval.py`).
- **Cross-validation (`pocket_warning/train_eval.py`):** Fixed `Pipeline([StandardScaler(), LogisticRegression(penalty="l2", C=1.0)])` evaluated via 15-fold **Leave-One-Protein-Out (`LeaveOneGroupOut`)**. Every protein's 20 bound rows (2 ligands × 2 arms × 5 samples) are held out together; preprocessing is fit strictly inside each fold. The final standalone tool (`results/pocket_warning/pocket_warning_model.joblib`, CLI `pocket_warning/predict.py`) was fit on all 15 proteins only *after* out-of-fold evaluation finished.

![Figure 3. Pocket-Error Warning Performance (LOPO) and Learned Feature Weights](results/figures/fig3_warning_evaluation.png)

### Equal-Effort Warning Comparison (Top 2 of 10 Bound Models per Protein & Arm)

| Scope | Warning Method | Warnings | Errors Caught (TP) | False Alarms (FP) | Precision@2 | % of Oracle Max | Overall AUROC | Overall AUPRC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`scale15`** | ML Risk (4 features, LOPO) | 30 | **15** | 15 | 50.0% | 68.2% | 0.742 | 0.735 |
| `scale15` | Boltz Confidence (lowest) | 30 | **15** | 15 | 50.0% | 68.2% | **0.814** | **0.793** |
| `scale15` | Ligand ipTM (lowest) | 30 | 13 | 17 | 43.3% | 59.1% | 0.519 | 0.538 |
| `scale15` | Local Pocket pLDDT (lowest) | 30 | 12 | 18 | 40.0% | 54.5% | 0.720 | 0.684 |
| **`scale12`** | ML Risk (4 features, LOPO) | 30 | **16** | 14 | 53.3% | 64.0% | 0.744 | 0.726 |
| `scale12` | Boltz Confidence (lowest) | 30 | **16** | 14 | 53.3% | 64.0% | **0.806** | **0.774** |
| `scale12` | Ligand ipTM (lowest) | 30 | 12 | 18 | 40.0% | 48.0% | 0.535 | 0.568 |
| `scale12` | Local Pocket pLDDT (lowest) | 30 | 12 | 18 | 40.0% | 48.0% | 0.709 | 0.701 |
| **Combined** | **ML Risk (4 features, LOPO)** | **60** | **31** | **29** | **51.7%** | **66.0%** | **0.743** | **0.727** |
| **Combined** | **Boltz Confidence (lowest)** | **60** | **31** | **29** | **51.7%** | **66.0%** | **0.811** | **0.779** |
| Combined | Ligand ipTM (lowest) | 60 | 25 | 35 | 41.7% | 53.2% | 0.527 | 0.553 |
| Combined | Local Pocket pLDDT (lowest) | 60 | 24 | 36 | 40.0% | 51.1% | 0.714 | 0.693 |

- **Where Boltz wins vs. where ML Risk wins (per-protein audit):** Across the 30 `(protein, arm)` warning blocks, ML Risk and Boltz Confidence tie on **28/30** blocks (zero exact score ties occurred across any warning or selection group); **ML Risk wins** on `MAP4K4 (scale12)` (`2/2` vs. `1/2`), whereas **Boltz Confidence wins** on `HSP90AA1 (scale12)` (`1/2` vs. `0/2`) and achieves higher pooled AUROC (`0.811` vs. `0.743`; $\Delta = +0.068$, protein-clustered bootstrap 95% CI `[+0.017, +0.125]`, $B = 5{,}000$, seed `20251206`).
- **Structure selection (Best-of-5 Wins / Ties / Losses):** Against `Boltz confidence`, ML Risk selects a different sample on `14 / 60` bound inputs (`0 W / 60 T / 0 L` on binary $\le 2\text{ Å}$ accuracy; `7 W / 46 T / 7 L` on continuous RMSD, $\Delta = +0.006\text{ Å}$), and changes one two-ligand outcome on `scale12` (`REN` from `A/A` to `A/B`); this is not a robust win, because the baseline's `A/A` depends on a `0.008 Å` margin (see §4 and `results/supplementary/g_tie_band_sensitivity.csv`). Against `Ligand ipTM`, ML Risk records `0 W / 58 T / 2 L` on binary accuracy (`ligand_iptm` wins `MAP4K4_A` and `TNKS2_A` in `scale12`).
- **Feature weights & multicollinearity:** In the final 15-protein model (`final_model_summary.json`), `confidence_score` ($\beta = -1.475$; 15-fold LOPO mean `-1.47`, range `[-1.75, -1.30]`) dominates, while higher `peer_pocket_rmsd_median` raises risk ($\beta = +0.240$; LOPO mean `+0.24`, positive in 14/15 folds). Although `local_pocket_plddt` correlates *negatively* with error marginally ($r = -0.391$), its strong collinearity with `confidence_score` ($r = +0.795$, `VIF = 2.75` vs. `3.11` for `confidence_score`; `results/supplementary/f_feature_correlation.csv`) flips its partial weight positive ($\beta = +0.222$; LOPO mean `+0.21` in Figure 3B) as a classic multicollinearity suppressor. `ligand_iptm` carries near-zero global weight ($\beta = -0.049$; LOPO mean `-0.05`) because Boltz outputs `ligand_iptm ~ 0.98` even when the pocket backbone is wrong.

### Statistical Uncertainty, Discrimination Decomposition & Sensitivity Diagnostics ($N = 15$)

Because the 300 ligand-bound draws are clustered within **15 independent proteins**, we audited all ML and benchmark comparisons using **protein-clustered bootstrap 95% confidence intervals** ($B = 5{,}000$ protein resamples of the out-of-fold rows, seed `20251206`, no refitting), paired protein-level tests (Holm-adjusted across the four pre-specified arm/selector comparisons), hierarchical discrimination decomposition, and superfamily-level CV. Every value below is produced by `scripts/supplementary/run_all.py` and stored in `results/supplementary/supplementary_summary.json`:

| Metric / Diagnostic | `ml_risk` (LOPO) | `confidence_score` | `ligand_iptm` | `local_pocket_plddt` |
|---|---:|---:|---:|---:|
| **Pooled OOF AUROC** (95% protein-clustered CI) | 0.743 `[0.542, 0.896]` | **0.811** `[0.637, 0.925]` | 0.527 `[0.336, 0.706]` | 0.714 `[0.549, 0.844]` |
| **Combined Precision@2** (95% protein-clustered CI) | **51.7%** `[30.0, 75.0]` | **51.7%** `[30.0, 73.3]` | 41.7% `[18.3, 65.0]` | 40.0% `[18.3, 61.7]` |
| **Between-protein Spearman $\rho$** (raw score vs. protein error rate) | +0.731 | **−0.851** | −0.378 | −0.707 |
| **Macro Within-Protein AUROC** (13 mixed-class proteins) | 0.6065 | **0.6074** | 0.469 | 0.526 |
| **Within-Input Mean Spearman $\rho$** (5 draws vs. RMSD) | +0.088 | +0.040 | **+0.093** | +0.068 |
| **Within-Input Mean Top-1 Regret vs. Oracle (Å)** | 0.3675 | 0.3613 | **0.3386** | 0.4569 |

- **Why `confidence_score` beats `ml_risk` on pooled AUROC yet ties within-protein:** Pooled AUROC is dominated by *between-protein* separation (`confidence_score` $\rho = -0.851$). Inside individual proteins, `ml_risk` (`0.6065`) and `confidence_score` (`0.6074`) are indistinguishable. Post-hoc ablations show two additive sources of the `-0.068` pooled AUROC drop: (i) fold-to-fold intercept/scale variance alone drops even a *univariate* `confidence_score` LOPO logistic regression from `0.811 → 0.783`, and (ii) fitting 3 additional correlated/noisy weights on 14 training proteins adds variance (`0.783 → 0.743`; calibration: OOF `Brier = 0.1991` vs. climatology `0.2468`, Brier Skill Score `0.193`, `ECE = 0.086` with 5 equal-width probability bins (`0.131` with 10 equal-width bins, `0.12` with 5 quantile bins), calibration slope `0.776`). Arm-specific LOPO models perform virtually identically (`scale15` AUROC `0.730`, `scale12` `0.7405`), ruling out severe arm-level covariate shift.
- **Resolving the `ligand_iptm` Simpson's paradox:** Globally across proteins, `ligand_iptm` is saturated near `0.97–0.99` (`AUROC = 0.527`), yet *within* a 5-sample ligand pool it shows the highest mean Spearman correlation with pocket RMSD (`+0.093`) and lowest top-1 regret (`0.339 Å`), explaining how it simultaneously posts the weakest global warning AUROC and the best observed `scale12` bound selection (`18/30`, median `1.084 Å`).
- **Superfamily-level generalization (6-fold Leave-One-Superfamily-Out CV; grouping in `results/supplementary/e_superfamily_groups.csv`):** Holding out all 9 protein kinases as a single group (and both iGluRs together) preserves within-protein Precision@2 (`31/60 = 51.7%`), but **collapses pooled OOF AUROC from `0.743 → 0.554`** (`Brier = 0.292`, worse than base-rate climatology; held-out kinases AUROC `0.553`), demonstrating that global risk probabilities trained on 6 non-kinase folds do not calibrate across protein superfamilies.

---

## 6. Signature Case Studies & Why Uncertainty Warnings Have a Ceiling

![Figure 4. Confident Collapse vs. Peer Consensus](results/figures/fig4_confident_collapse_cases.png)

All three regimes can be rotated interactively in PyMOL using `pymol scripts/inspect_examples.pml`:

1. **Confident Consensus Collapse (`HSP90AA1_B`, `PYL2_B`, `CSNK2A1_A`, `AURKA_B`):** In `HSP90AA1_B`, all 10 draws miss crystal B by `3.18–3.31 Å` (`scale15` mean `3.25 Å`, collapsing onto crystal A) while reporting `confidence = 0.923–0.936`, `ligand_iptm = 0.994–0.996`, `local_pocket_plddt = 97.4–97.8`, and tight pocket consensus (`scale12` peer RMSD `0.37–0.49 Å`; `scale15` `0.34–1.11 Å`, where the non-pocket superposition inflates `rank 4`; after rigid-core superposition the peer RMSD is `0.14–0.20 Å` on the union predicted pocket and `0.18–0.23 Å` on the crystal pocket mask; `results/supplementary/g_core_frame_diversity.csv`). `PYL2_B` (`local_pocket_plddt` `93.6–94.8`, peer RMSD `0.27–0.57 Å`) and `CSNK2A1_A` (`91.4–94.6`, `0.33–0.87 Å`) behave the same way. In `AURKA_B`, all 10 draws miss by **9.2–10.1 Å** with `ligand_iptm = 0.981–0.984`, but its ensembles are *not* tight (`local_pocket_plddt` `82.2–88.7`, peer RMSD `0.83–1.21 Å`): it is a confident miss rather than a consensus collapse. *(Notably, in `AURKA_A` at `scale12`, `rank 2` actually jumped `9.74 Å` into the alternate DFG-out state—visible as an `11.27 Å` peer-RMSD outlier in Figure 4B—showing Boltz-2 can traverse the transition, yet failed to condition it on ligand B.)* *Takeaway:* Sampling variance detects in-basin noise, not epistemic mode collapse—a near-identical pocket across five samples can still be completely wrong.
2. **Biophysical Pose Pathology Behind Overconfident `ligand_iptm` (`GRIN1_B`, `CDK2_A`):** Across all 300 bound predictions, the mean Jaccard overlap between the predicted 5 Å contact residues and the benchmark pocket mask (residues within 5 Å of either ligand) is `0.740` (`0.759` accurate vs. `0.716` wrong); against each ligand's own crystal contacts it is `0.818` (`0.890` vs. `0.727`). All 30 input SMILES match the predicted and crystal ligand heavy-atom counts (`results/supplementary/h_pose_pathology.csv`). Yet **6 / 10 `GRIN1_B` draws exhibit severe protein–ligand steric clashes (`1.37–1.83 Å` minimum heavy-atom distance)**—caused by cramming bulky `DK1` into the collapsed glycine-bound `A` pocket—while still receiving `ligand_iptm = 0.928–0.978` and `confidence = 0.922–0.936`. Likewise, **10 / 10 `CDK2_A` draws displace the ligand centroid by `5.9–10.7 Å`** (pocket Jaccard `0.36–0.65`) while still reporting `ligand_iptm = 0.79–0.93`. External physics/clash checks (e.g., PoseBusters) are therefore essential complements to internal confidence scores.
3. **ML Risk Selection Win via Peer Consensus (`REN_B`, `scale12`):** `rank 0` (`confidence = 0.9715`) is an outlier (`peer RMSD = 1.23 Å`, `1.33 Å` from crystal B, nearer crystal A). Samples `rank 1–4` agree tightly (`peer RMSD = 0.22–0.27 Å`) in the true B basin (`0.47–0.73 Å`). Held-out ML Risk penalizes `rank 0`'s peer disagreement (`0.131` vs `0.113`) and picks `rank 1` (`0.61 Å`), restoring Renin from `A/A` to `A/B`.
4. **Minority-Mode Selection Miss (`MAPK14_A`, `scale15`):** Sampling found the true A pocket (`rank 2` at `0.66 Å`, `rank 4` at `0.98 Å`), yet because 3 samples (`rank 0, 1, 3`) collapsed into the wrong B pocket (`2.92–3.24 Å`, `pLDDT = 95.3`), the accurate minority cluster had *higher* peer RMSD (`1.74–1.94 Å`) and was rejected by both Boltz confidence and ML risk.

---

## 7. Paired Protein-by-Protein Results (All 15 Proteins)

| Protein | `scale15` Apo r0 / best (acc/5) | `scale15` A r0 / best (acc/5) | `scale15` B r0 / best (acc/5) | `scale15` A/B (r0 / ML) | `scale12` Apo r0 / best (acc/5) | `scale12` A r0 / best (acc/5) | `scale12` B r0 / best (acc/5) | `scale12` A/B (r0 / ML) |
|---|---:|---:|---:|:---:|---:|---:|---:|:---:|
| **AURKA** | 5.23 / 2.52 (0) | 0.91 / 0.64 (5) | 9.32 / 9.32 (0) | A/A · A/A | 5.04 / **1.69** (1) | 0.89 / 0.63 (4) | 9.65 / 9.22 (0) | A/A · A/A |
| **CDK2** | 1.14 / 0.93 (5) | 2.04 / 2.04 (0) | 0.63 / 0.63 (5) | B/B · B/B | 1.24 / 1.03 (5) | 2.27 / 2.27 (0) | 0.71 / 0.64 (5) | B/B · B/B |
| **CSNK2A1** | 1.44 / 1.44 (4) | 2.31 / 2.12 (0) | 0.65 / 0.65 (5) | B/B · B/B | 1.44 / 1.44 (4) | 2.32 / 2.09 (0) | 0.60 / 0.60 (5) | B/B · B/B |
| **EGFR** | 0.64 / 0.59 (5) | 3.42 / 3.34 (0) | 0.54 / 0.38 (5) | B/B · B/B | 0.68 / 0.56 (5) | 3.42 / 3.34 (0) | 0.46 / 0.42 (5) | B/B · B/B |
| **FGFR1** | 0.74 / 0.74 (5) | 2.31 / **0.39** (2) | 3.19 / 2.67 (0) | *B/A* · *B/A* | 1.28 / 0.89 (5) | **0.55** / 0.39 (3) | 3.01 / 2.59 (0) | A/A · A/A |
| **GRIA2** | 3.51 / **0.60** (3) | 0.32 / 0.32 (5) | 0.83 / 0.49 (5) | **A/B** · **A/B** | **0.76** / 0.76 (3) | 0.32 / 0.32 (5) | 0.96 / 0.53 (5) | **A/B** · **A/B** |
| **GRIN1** | 2.47 / 2.36 (0) | 0.20 / 0.20 (5) | 2.58 / 2.34 (0) | A/A · A/A | 2.38 / 2.26 (0) | 0.23 / 0.22 (5) | 2.63 / 2.33 (0) | A/A · A/A |
| **HSP90AA1** | 3.29 / 3.29 (0) | 0.29 / 0.24 (5) | 3.28 / 3.20 (0) | A/A · A/A | 3.27 / 3.26 (0) | 0.36 / 0.24 (5) | 3.31 / 3.18 (0) | A/A · A/A |
| **MAP4K4** | 6.03 / 3.16 (0) | 2.24 / 2.17 (0) | 4.17 / **1.96** (1) | *B/A* · *B/A* | 5.75 / 3.25 (0) | 2.43 / **0.96** (1) | 4.37 / **1.69** (1) | *B/A* · *B/A* |
| **MAPK14** | 1.06 / 0.96 (4) | 3.24 / **0.66** (2) | 0.71 / 0.61 (4) | B/B · B/B | 1.23 / 1.02 (4) | 3.17 / **1.03** (1) | 0.74 / 0.61 (5) | B/B · B/B |
| **MET** | 4.51 / 3.79 (0) | 3.43 / 3.43 (0) | 2.31 / **1.87** (1) | B/B · B/B | 4.56 / 3.81 (0) | 4.61 / 3.74 (0) | 2.27 / 2.27 (0) | B/B · B/B |
| **NTRK2** | 1.56 / 1.56 (4) | 1.67 / 1.33 (5) | 1.72 / 1.53 (5) | **A/B** · **A/B** | 1.56 / 1.56 (4) | 1.70 / 1.17 (4) | 1.60 / 1.57 (5) | **A/B** · **A/B** |
| **PYL2** | 2.84 / 2.84 (0) | 0.54 / 0.50 (5) | 3.18 / 3.18 (0) | A/A · A/A | 2.88 / **1.29** (1) | 0.54 / 0.54 (5) | 3.13 / 3.13 (0) | A/A · A/A |
| **REN** | 0.89 / 0.82 (5) | 0.61 / 0.61 (5) | 0.76 / 0.47 (5) | **A/B** · **A/B** | 0.87 / 0.81 (5) | 0.63 / 0.63 (5) | 1.33 / 0.47 (5) | A/A · **A/B** |
| **TNKS2** | 0.48 / 0.43 (5) | 1.99 / 1.94 (5) | 0.31 / 0.31 (5) | B/B · B/B | 0.55 / 0.51 (5) | 2.02 / **1.96** (3) | 0.37 / 0.31 (5) | B/B · B/B |

---

## 8. Limitations, Literature Context & Reproducibility Commands

- **Deliberate benchmark scope & fold composition:** These 15 proteins were deliberately selected for $\ge 2.0\text{ Å}$ pocket plasticity; findings describe this benchmark rather than all PDB complexes. **9 / 15 (60%)** targets are protein kinases (`AURKA`, `CDK2`, `CSNK2A1`, `EGFR`, `FGFR1`, `MAP4K4`, `MAPK14`, `MET`, `NTRK2`) and **2 / 15** are iGluR LBDs (`GRIA2`, `GRIN1`); the nine kinase constructs are homologous at the sequence level (global BLOSUM62 alignments: up to `42%` identity over aligned columns, `35%` over the full alignment length, `FGFR1–MET`; `EGFR–MET` `41%`; all kinase–kinase pairs `26–42%` over aligned columns; the two iGluR domains `GRIA2–GRIN1` `35%` over aligned columns and `29%` over the alignment length; every other pair involving a non-kinase `≤ 19%` over the alignment length; `results/supplementary/i_pairwise_sequence_identity.csv`), so the 15 proteins are not 15 independent folds, and kinase fold dominance shapes both the structural findings and cross-superfamily ML calibration (leave-one-superfamily-out AUROC `0.554`). Furthermore, `10 / 15` triples have `apo ≈ B (< 1.1 Å)`, yet Boltz-2 collapses toward apo-like `B` on some (`EGFR`, `CDK2`, `TNKS2`) and shifted holo-A on others (`AURKA`, `PYL2`, `HSP90AA1`), reflecting PDB/fold conformational priors rather than a simple apo preference.
- **Boltz-2 training-set temporal overlap (44 / 45 structures pre-cutoff):** Auditing PDB deposition and release dates across all 45 crystals (RCSB Data API, cached in `results/supplementary/pdb_raw/`, table `j_pdb_entry_metadata.csv`) shows **44 / 45 structures (97.8%)** were released before Boltz-2's PDB training cutoff of 2023-06-01 [1] (deposited 1992–May 2022, released 1994–April 2023; only `EGFR_B` `37NA`, collected 2025-12-03, deposited 2026-07-28 and released 2026-12-02, is post-cutoff). This sharpens interpretation in both directions: (i) severe single-structure collapse on 12–13/15 proteins occurs *despite* both holo conformations almost certainly appearing in training, whereas (ii) the 2–3 passing targets (`GRIA2`, `NTRK2`, `REN`) cannot be claimed as out-of-distribution generalization to unseen complexes.
- **Non-pocket peer alignment sensitivity:** Following `sampling/pocket_warning.md`, `peer_pocket_rmsd_median` superposes all common non-pocket Cα atoms. Compared to rigid-core superposition on the same union pocket ($r = 0.991$, Spearman $\rho = 0.798$), mobile non-pocket tails/loops inflate the peer RMSD by up to `0.79–1.02 Å` on `TNKS2_B` and `HSP90AA1` (`results/supplementary/g_core_frame_diversity.csv`).
- **Benchmark eligibility margins and the apo ≈ B confound:** `TNKS2` (apo–A `2.05 Å`, A–B `2.06 Å`) and `REN` (`2.18 / 2.14 Å`) clear the `2.0 Å` eligibility rule by less than `0.2 Å`, and the rule does not constrain apo–B, which is below `1.1 Å` in 9 / 15 triples (`g_crystal_eligibility_margins.csv`). An apo-like prediction therefore scores as an accurate B pocket for those proteins; the `nearer_holo` metric, not the accuracy count, is the discriminating test.
- **Post-hoc selector choice and multiplicity:** The `ligand_iptm`-at-`scale12` result (`18 / 30`) is the best of six prescribed selector × arm combinations and should be read as an observed maximum, not a pre-registered comparison; the sign test ($p = 0.50$) and the Holm-adjusted paired tests (`b_paired_tests.csv`) do not separate it from `rank 0`. The pooled-AUROC gap between `confidence_score` and `ml_risk` is the only comparison whose protein-clustered interval excludes zero, and percentile intervals from 15 clusters are approximate.
- **Reproduce all analyses & figures from scored CSVs:**
  ```bash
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
  `make all` runs the same sequence; `AUDIT.md` documents the audit that produced this version of the report.

### References
1. Passaro, S. et al. *Boltz-2: Towards Accurate and Efficient Binding Affinity Prediction.* bioRxiv (2025); PMC12262699. States that the structural training data comprise PDB entries released before 2023-06-01.
2. Abramson, J. et al. *Accurate structure prediction of biomolecular interactions with AlphaFold 3.* Nature 630, 493–500 (2024).
3. Buttenschoen, M., Morris, G. M. & Deane, C. M. *PoseBusters: AI-based docking methods fail to generate physically valid poses or generalise to novel sequences.* Chemical Science 15, 3130–3139 (2024).
4. Kabsch, W. *A solution for the best rotation to relate two sets of vectors.* Acta Crystallographica A32, 922–923 (1976).
5. Wayment-Steele, H. K. et al. *Predicting multiple conformations via sequence clustering and AlphaFold2.* Nature 625, 832–839 (2024).
6. Jing, B., Berger, B. & Jaakkola, T. *AlphaFold Meets Flow Matching for Generating Protein Ensembles.* ICML (2024).
7. Lewis, S. et al. *Scalable emulation of protein equilibrium ensembles with generative deep learning (BioEmu).* Science (2025).
