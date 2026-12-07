# Presentation Outline: Can Boltz-2 Find the Right Pocket When the Ligand Changes?

**Format:** 10 crisp slides (~10–12 minutes + Q&A), designed for clear, rigorous BioML storytelling.  
**Assets:** Figures in `results/figures/fig1–fig4.{png,svg}`, pilot gallery in `baseline/prediction_gallery.pdf`, interactive PyMOL session in `scripts/inspect_examples.pml`.

---

### Slide 1 — Title & Research Question
- **Title:** Can Boltz-2 Find the Right Pocket When the Ligand Changes?
- **Visual:** Side-by-side Aurora A crystal pockets (`3UNZ` vs. `3UO5`, **9.71 Å** apart) vs. pilot Boltz predictions (**0.90 Å** apart) from `baseline/prediction_gallery.pdf` (page 2).
- **Speaking point:** Many drug targets change shape when different ligands bind. Our project tests whether Boltz-2 adapts the binding pocket—or collapses onto one favorite conformation (**single-structure bias**)—and whether we can detect wrong pockets at prediction time without knowing the crystal structure.

### Slide 2 — The 15-Protein Moving-Pocket Benchmark
- **Visual:** Schematic of a matched triple (`apo`, `holo A`, `holo B`, identical construct sequence, rigid core alignment $\ge 20$ res, disjoint pocket $\ge 10$ res, $\ge 2.0\text{ Å}$ shifts for `apo–A` and `A–B`).
- **Required attribution note:** 4 proteins retained from our initial screen (`EGFR`, `GRIA2`, `HSP90AA1`, `MAPK14`) + 11 proteins added via instructor-assisted PDB mining = **45 experimental crystal structures**.
- **Pilot motivation:** In the mixed one-sample pilot, **13 / 15** proteins placed both bound predictions closer to the same crystal (only `GRIA2` and `REN` succeeded).

### Slide 3 — Two Decoupled BioML Questions & Controlled Experiment
- **Framework:** Separate **Sampling (Generation)** from **Scoring (Selection / Warning)**.
- **Factorial design:** `15 proteins × 3 states × 2 step scales (1.5 vs. 1.2) × 5 samples = 450 predictions` on one **NVIDIA H200** GPU node (`h200-02`, SLURM job `329935`, 16 min 44 s wall for both arms; `Boltz 2.2.1`, `seed = 0`, `200` steps, `3` recycles, identical `256`-seq MSAs, no templates, potentials **off**, `0` failures; `results/provenance/`).
- **Why `step_scale = 1.2` vs. `1.5`?** Lowering `step_scale` softens diffusion sharpness to encourage conformational exploration (+38% higher peer pocket RMSD: `0.97 Å → 1.34 Å`, 12/15 proteins, $p = 0.026$ unadjusted / `0.10` Holm; core-frame metric incl. apo +27%, 13/15 proteins, $p = 0.007$).

### Slide 4 — Master Comparison: Does Multi-Sample Diffusion Beat Single-Structure Bias?
- **Visual:** `results/figures/fig1_master_comparison.png`
- **Key numbers to point to:**
  - `rank 0` (`Boltz confidence`): **16 / 30** bound accurate in both arms; only **3 / 15** (`scale15`) and **2 / 15** (`scale12`) favor own crystal for both A & B.
  - **Best usable bound selector:** `scale12` + **Highest `ligand_iptm`** → **18 / 30** bound accurate, median pocket RMSD **1.08 Å** (vs. 1.65 Å for `rank 0`), `3 / 15` both own, `0` swaps.
  - **Crystal Oracle upper bound (kept separate):** Only **20 / 30** bound accurate and at most **5 / 15** `both_own` (`scale12`), while Apo Oracle jumps from `9/15 → 11/15`.

### Slide 5 — Sampling Failure vs. Selection Failure (Protein-by-Protein)
- **Visual:** `results/figures/fig2_protein_landscape.png`
- **Key message:** Most misses are **0/5 sampling misses** (red points staying $> 2.0\text{ Å}$ across all 5 draws in 9 persistent bound inputs: `AURKA_B`, `HSP90AA1_B`, `EGFR_A`, `PYL2_B`, etc.), not selection misses (only 4/30 orange barbells crossing 2.0 Å per arm).
- **Subtle nuance:** Point out `TNKS2` (accurate $\le 2.0\text{ Å}$ yet `B/B` biased) and `MAP4K4` (swapped `B/A` at `rank 0`, but both shapes sampled at `scale12`).

### Slide 6 — Building a Zero-Leakage Pocket-Error Warning Model
- **Task:** Predict `wrong_pocket` (`own_pocket_rmsd > 2.0 Å`) across the **300 ligand-bound samples** using *only* prediction-time outputs (`0` crystal files read during feature extraction; verified via unit tests).
- **4 features:** `confidence_score`, `ligand_iptm`, `local_pocket_plddt` (mean Cα pLDDT within 5 Å of predicted ligand), and `peer_pocket_rmsd_median` (median pairwise RMSD over union predicted pocket after non-pocket Kabsch alignment).
- **Validation:** Strict 15-fold **Leave-One-Protein-Out (LOPO)** `StandardScaler + L2 LogisticRegression (C = 1.0)`. Holding out all 20 samples of a protein prevents sequence/MSA leakage.

### Slide 7 — Equal-Effort Warning Evaluation & Learned Feature Weights
- **Visual:** `results/figures/fig3_warning_evaluation.png`
- **Key numbers (Top 2 warnings / 10 bound models per protein & arm = 60 warnings):**
  - **ML Risk (LOPO)** ties **Boltz Confidence** at **31 TP / 29 FP** (66% of the 47 oracle-catchable errors) and beats `ligand_iptm` (**25 TP**) and `local_pocket_plddt` (**24 TP**).
  - **Honest verdict:** Overall, **Boltz `confidence_score` alone wins on AUROC (`0.811` vs. `0.743`)**; it is the dominant feature ($\beta = -1.47$) while `peer_pocket_rmsd_median` adds secondary signal ($\beta = +0.24$) and `local_pocket_plddt` acts as a collinear suppressor ($r = +0.795$ with confidence, `VIF = 2.75`).

### Slide 8 — Why Warnings Have a Theoretical Ceiling (3 Signature Cases)
- **Visual:** `results/figures/fig4_confident_collapse_cases.png` (+ optional live PyMOL rotation via `pymol scripts/inspect_examples.pml`).
- **Walk through the 3 regimes:**
  1. **Overconfident Collapse (`HSP90AA1_B`, `PYL2_B`; contrast `AURKA_B`):** 10/10 wrong across both arms (`HSP90AA1_B` `3.18–3.31 Å`, `PYL2_B` `3.13–3.35 Å`), yet local pocket `pLDDT 93.6–97.8`, `ipTM 0.976–0.996`, `peer RMSD ≤ 0.57 Å`. *A tightly agreeing ensemble can still be wrong.* `AURKA_B` is wrong by `9.2–10.1 Å` with `ipTM 0.98` but is **not** tight (peer RMSD `0.8–1.2 Å`, pLDDT `82–89`): a confident miss, not consensus collapse.
  2. **Peer-consensus pick (`REN_B`, `scale12`):** Drops outlier `rank 0` (`peer RMSD 1.23 Å`, `1.33 Å` error) in favor of tight consensus `rank 1` (`peer RMSD 0.24 Å`, `0.61 Å` error). Caveat to say aloud: `rank 0` is `1.321 Å` from crystal A and `1.329 Å` from B, so the baseline's `A/A` is a `0.008 Å` call; with any tie band ≥ `0.01 Å` the baseline is a tie and ML gains no protein.
  3. **Minority-Mode Trap (`MAPK14_A`, `scale15`):** True A pocket (`0.66 Å`, `0.98 Å`) is a 2-vs-3 minority cluster, so consensus penalizes the right structure!

### Slide 9 — Honest Scope, Limitations & Scientific Takeaways
- **Benchmark scope:** 15 deliberately selected moving-pocket proteins (9 homologous kinases, up to ~40% identity)—results characterize difficult conformational switches, not average rigid-pocket PDB performance.
- **Statistics at N = 15:** only the confidence-vs-ML pooled AUROC gap has a protein-clustered CI excluding zero; the diversity increase is consistent in direction but not multiplicity-robust; `18/30` vs `16/30` and the Renin change are descriptive. All numbers: `results/supplementary/`.
- **Why 4 internal features cannot beat Boltz confidence globally:** On 14 training proteins per fold, `confidence_score` already summarizes most internal uncertainty; internal variance cannot see epistemic mode collapse.
- **Practical recommendation:** For flexible targets, use `step_scale = 1.2` with `ligand_iptm` reranking when diversity helps—and treat high Boltz confidence / low peer RMSD as *necessary* rather than *sufficient* evidence of the right pocket shape.

### Slide 10 — Deliverables & Next Steps in BioML
- **Reproducible deliverables:** `scores_scale15.csv`, `scores_scale12.csv`, `results/benchmark/`, `pocket_warning/` (extractor, unit tests, LOPO evaluator, exported `.joblib` tool + `predict.py` CLI), `scripts/make_figures.py`, `scripts/inspect_examples.pml`.
- **Future research directions:** Breaking single-structure bias requires **external physical or evolutionary perturbation** (MSA subsampling, physics-based pocket/clash rescoring, or steered diffusion) rather than scalar self-confidence alone.
