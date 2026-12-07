# Can an AI Predict How a Protein Changes Shape for Different Drugs?

### A Clear, Plain-English Report on Our Combined Boltz-2 Study — Findings and Their Limits

> **Who is this report for?** Anyone who wants to understand our entire combined study—**with zero background assumed in biology, chemistry, machine learning, or statistics.** Every technical word or phrase is explained simply and clearly, both in a quick dictionary up front and again right where it appears. Every number and caveat matches our referee-revised technical report ([`REPORT.md`](REPORT.md)) and verified tables (`results/tables/t1`–`t10`).

---

## The Whole Story in 60 Seconds

Inside every living cell, **proteins** are microscopic 3D machines, and most medicines (**ligands**) work by docking into a tiny cavity on a protein called a **binding pocket**. School textbooks often picture a protein and a drug as a rigid **lock and key**. In real biology, however, many binding pockets behave more like a **flexible leather glove**: the pocket changes shape depending on whether it is empty, holding Drug A, or holding Drug B.

Modern AI models—such as **Boltz-2**—can predict the 3D atomic shape of a protein and a drug together in seconds. That could speed up drug discovery dramatically, *if* the AI actually reshapes the pocket to match each new drug.

To test whether Boltz-2 truly does this—and whether a warning system can flag wrong pockets—we combined **two complementary studies** without ever mixing their measurements:
1. A **wide-angle survey (`Cohort B`)** of **3,507 real laboratory crystal structures** (`5,714` protein–drug pairs across 25 proteins), plus **1,495 exploratory diagnostic AI experiments** and **559 synthetic "what-if" drug stress tests**.
2. A **tightly controlled experiment (`Cohort A`, our main story)** of **15 shape-shifting proteins** (`45` exact-sequence crystals, **450 fresh AI predictions** on one GPU), paired with **trained pocket-warning classifiers** and a **new physics-based atomic-collision check**.

Here are our five core findings—along with an honest statement of how strong the evidence is for each one:

1. **Boltz-2 senses *which* individual pocket atoms should move, yet fails to *switch* between whole shapes.** Across 8 confirmed reshaping proteins in `Cohort B`, Boltz-2 accurately ranks which residues inside a pocket respond to different drugs (`partial correlation = 0.468`, positive on all 8 proteins). Yet at the whole-pocket level, it collapses **12 to 13 out of 15** clean matched-sequence proteins (`Cohort A`) onto the *same* pocket shape for both Drug A and Drug B—even though **44 of the 45 test crystals were published before Boltz-2's training cutoff**.
2. **Loosening the AI's "focus dial" (`step_scale`: `1.5 → 1.2`) widens sketch variety, but missing shapes remain the main bottleneck.** Asking for 5 sketches at a softer setting widens average sketch-to-sketch pocket spread by **+38.0%** without causing extra atomic collisions (`13` vs. `15` out of 150 sketches), and choosing by drug-contact score (`ligand_iptm`) reaches **18 of 30** accurate drug-bound pockets (our highest observed score, though within small-sample noise: $p = 0.50$). Still, for **10 of 30** drug-bound cases (`9` failing under *both* settings), *none* of the 5 sketches ever gets within `2.0 Å` of the real pocket.
3. **Exploratory under-the-hood tweaks (`Cohort B` Stage 4) never remove the stubbornness—consistent with a problem baked into the model's weights.** Restoring missing helper molecules (`+NAD` on `INHA`) makes drug docking 4× better (`3/24 → 12/24`) while the pocket loop stays frozen (`~1%` of natural motion). Thinning evolutionary alignments, changing refinement passes (`1–10`), or toggling physical guidance (`on/off`) leaves `BACE1` shrunk by half even across a 15-sketch best-case oracle. *(Important honesty note: these Stage 4 ablations are **exploratory**—their original upstream pre-registered pass criteria were not confirmed or were falsified.)*
4. **Synthetic stress tests and a physics collision check expose two dramatic failure habits.** When handed completely *foreign* drugs from unrelated proteins, Boltz-2's drug-contact score (`ligand_iptm`) ranks real drugs above fakes cleanly (`AUROC 0.92–1.00` on 4 proteins)—yet still gives fake drugs ultra-high scores (`0.945–0.964`) and forces the 3D pocket to bend `91%–212%` as much as for a real drug! Meanwhile, when a bulky drug meets a stubborn AI pocket, turning collision penalties **off** (`Cohort A`) causes severe atomic overlaps (`1.37 Å` in `GRIN1` Drug B, still graded `93%–98%` confident!), whereas turning them **on** (`Cohort B`) causes the AI to spit the drug out of the pocket (`7/10` ladders on bare `INHA`).
5. **We *did* train warning classifiers—yet Boltz-2's own single `confidence_score` remains the cleanest baseline, and clash-free wrong pockets remain completely invisible.** Under strict unseen-protein testing, our trained 4-feature logistic regression classifier (`AUROC 0.743`) loses to Boltz-2's built-in `confidence_score` alone (`0.811`). Adding physics clash and drug-wobble features improves the trained classifier (`0.791`), tying Boltz confidence within statistical uncertainty. Adding a simple severe-clash rule on top of Boltz confidence nudges the score to `0.828`, *but that entire gain comes from just one protein (`GRIN1`)*. Most importantly, when Boltz-2 locks all 5 sketches into a *roomy* wrong pocket with **zero atomic clashes** and **94%–99.5% confidence** (like `HSP90AA1` Drug B or `AURKA` Drug B), **none of the six prediction-time clues we tested can detect the error**.

---

## 1. Plain-English Dictionary: Every Complex Word Explained Simply

You never need to memorize jargon to read this report. Here is every technical word translated into everyday English, grouped into three quick lists.

### Part A: Biology & 3D Geometry Words
* **Protein & Residues:** A **protein** is a long string of chemical beads called **amino acids** (or **residues**) that folds into a complex 3D machine.
* **Backbone (`Cα` atoms) vs. Side Chains:** Every amino-acid bead has a central spine atom called **C-alpha (`Cα`)** that forms the protein's main **backbone**, plus a smaller chemical branch (**side chain**) sticking off it. Moving a side chain is like wiggling a finger; moving the backbone is like bending your whole wrist or hand.
* **Ligand & Binding Pocket:** A **ligand** is a small drug-like molecule that attaches to a protein. The **binding pocket** is the small hollow of protein residues within **5 Ångströms** of that ligand.
* **Apo vs. Holo (`A` and `B`):** **Apo** means the *empty* protein (no drug present). **Holo A** and **Holo B** mean the *exact same protein* holding **Drug A** or **Drug B**.
* **Cofactor & Homodimer (Missing Neighbors):** Some enzymes need a natural helper molecule called a **cofactor** (like `NAD` or `NDP`) sitting right beside the drug, or pair up with an identical twin protein (**homodimer**). Leaving them out is like asking an AI to park a car in a garage without mentioning there is already a motorbike inside.
* **X-Ray Crystal Structure & the PDB:** Scientists measure real 3D atomic positions in laboratories using X-rays on protein crystals and store them in the public **Protein Data Bank (PDB)**. In this study, crystal structures are our **real-world answer key**.
* **Ångström (`Å`) & RMSD (Our Atomic Ruler):** One **Ångström (`Å`)** is one ten-billionth of a meter—about the width of a hydrogen atom (a single carbon–carbon bond is `1.5 Å`). To measure **pocket error**, we first line up the rigid, unchanging body of the protein (**core alignment**, using an exact rotation formula called **Kabsch SVD**) and then compute **RMSD** (*Root-Mean-Square Deviation*): the average 3D distance between each predicted pocket atom and the true crystal atom. In our main study, **`≤ 2.0 Å`** counts as **accurate** and **`> 2.0 Å`** counts as an **error** (we also check cutoffs from `1.5 Å` to `3.0 Å` in table `t9` so nothing depends on one magic number).
* **Noise Floor (`F`) & Signal-to-Floor (`S/F`):** Even when two laboratories crystallize the *exact same protein* holding the *exact same drug*, the two structures still differ slightly (often `0.3–1.3 Å`) due to crystal packing and measurement limits. That same-drug wiggle is the **noise floor (`F`)**. The pocket difference between two *different* drug families (**chemical scaffolds**) is the **signal (`S`)**. Dividing signal by floor gives **`S/F`**: `1.0` means swapping the drug added nothing beyond normal experimental jitter; clearly above `1.0` means real drug-linked reshaping.
* **Ligand-Conditioned Adaptation vs. Kinetic Induced Fit:** Two crystal photographs (`Drug A` vs. `Drug B`) show that the final pocket shapes differ (**ligand-conditioned adaptation**). They cannot tell us the *time sequence*—whether the drug actively pushed a rigid pocket open (**induced fit**) or simply caught a pocket that was already flexing between Shape A and Shape B (**conformational selection**). We therefore avoid overclaiming kinetic "induced fit."
* **Protein Superfamily & Kinases:** Proteins sharing an ancient evolutionary ancestor and overall 3D fold form a **superfamily**. **Protein kinases** are a major family of flexible cellular switch enzymes heavily targeted by cancer medicines; they make up 9 of the 15 proteins in our main benchmark.

### Part B: AI & Machine Learning Words
* **Co-Folding & Boltz-2:** Older docking software froze the protein like a statue and tried to wedge a drug inside. **Co-folding** models like AlphaFold 3 and Boltz-2 predict the 3D coordinates of *both* the protein and the drug at the same time from scratch.
* **The Two Parts of Boltz-2 — The "Planner" (Trunk) and the "Sketcher" (Diffusion Sampler):**
  1. **The Trunk (`Pairformer` + `MSA` + `Recycling`):** First, Boltz-2 reads evolutionary cousin sequences from nature—a **Multiple Sequence Alignment (`MSA`)**—along with the drug's chemical graph, and refines an internal blueprint of distances over several loops (**recycling**, default `3` loops). Crucially, for a given input and random seed, this Planner runs **once** and hands off **one fixed blueprint**.
  2. **The Diffusion Sampler (`AtomDiffusion`):** Next, a **diffusion model** starts from a random 3D cloud of atomic "static" and cleans it up over `200` small steps—turning random static into a crisp 3D complex guided by the Planner's blueprint. Because each run starts from fresh random static, we can ask for **5 sketches** (`diffusion_samples = 5`) from the same blueprint.
* **`step_scale` (The Focus Dial) & Stochastic Churn:** During those 200 cleaning steps, Boltz-2 blends a deterministic pull toward its favorite shape with tiny random nudges (**stochastic churn**, from image-diffusion theory). **`step_scale`** controls how aggressively the deterministic pull dominates: **`1.5`** (sharper) concentrates sketches tightly around one favorite shape; **`1.2`** (softer) loosens that pull so the 5 sketches explore wider territory.
* **Mode Collapse ("Single-Structure Bias"):** When a protein genuinely has two valid drug-bound shapes (Shape A and Shape B), **mode collapse** means the AI ignores Shape B and keeps drawing Shape A even when given Drug B.
* **Inference Potentials:** Optional mathematical "bumpers" switched on *during* sketching to push colliding atoms apart. Our main controlled experiment kept them **off** to see the raw neural network clearly, while our companion survey ran them **on** (and tested **on vs. off** directly).
* **Self-Graded Confidence Scores:** For every sketch, Boltz-2 grades its own work with three numbers:
  * **`confidence_score` (0 to 1):** Overall confidence in the whole predicted structure.
  * **`ligand_iptm` (0 to 1):** Confidence specifically in how well the drug contacts the protein interface.
  * **`pLDDT` (0 to 100):** Atom-by-atom local confidence; **local pocket `pLDDT`** averages this over just the protein residues touching the predicted drug.
* **Zero-Leakage Physics Check (`PoseBusters` Steric Clash & van der Waals Overlap):** Real atoms are like tiny solid marbles—each chemical element has a physical size called its **Bondi van der Waals radius**. Following the standard **PoseBusters** check (*Buttenschoen et al., 2024*), whenever a predicted protein atom and drug atom come closer than 75% of the sum of their radii, we record the forbidden **van der Waals overlap** (`max_vdw_overlap_A`). **"Zero-leakage"** means this check looks *strictly* at the AI's own predicted 3D file—it never touches any laboratory crystal structure!
* **Classifier (`Logistic Regression`):** A simple, transparent machine-learning model that takes a few prediction-time clues (like confidence, sketch disagreement, and atomic clash), learns a weight for each clue from labeled training examples, and outputs a **risk probability from `0%` to `100%`** predicting whether the pocket is `> 2.0 Å` wrong.
* **Usable Selector vs. Crystal Oracle:** A **usable selector** picks 1 of 5 sketches using *only* prediction-time clues (no answer key!). A **crystal oracle** cheats by peeking at the real laboratory crystal to pick the closest of the 5 sketches—measuring the **upper ceiling** (whether the right shape was ever imagined among the 5 tries).

### Part C: Statistics & Scientific Honesty Words
* **Spearman Correlation ($\rho$, `-1` to `+1`):** Checks whether two ranked lists put items in the same order (`+1` = perfect match, `0` = unrelated). **Partial Spearman correlation** checks whether two rankings *still* agree *after* mathematically subtracting out an obvious confounding variable (like "naturally floppy parts of a protein always move more").
* **AUROC & AUPRC (`0.0` to `1.0`):** Imagine lining up all 300 predicted pockets from "most risky" to "safest." **AUROC** is the chance that a genuinely wrong pocket is ranked riskier than a genuinely accurate pocket (`0.50` = random coin flip, `1.00` = perfect). **AUPRC** zooms in specifically on how pure the top-ranked warnings are.
* **Brier Score:** Measures how honest a classifier's predicted percentages are (lower is better; blindly guessing the overall average error rate of `44.3%` on every example gives a baseline score of `0.247`).
* **Protein-Clustered Bootstrap, $p$-Value, & Holm Adjustment:** Twenty sketches of the *same* protein are not 20 independent trials—they share the same protein! So we estimate 95% confidence intervals by resampling **whole proteins** (5,000 times). A **$p$-value** below `0.05` suggests a pattern is unlikely by chance alone. When you run *several* statistical tests at once, **Holm adjustment** tightens the $p$-value to guard against false alarms by luck.
* **LOPO vs. LOFO Cross-Validation (Fair Exams for a Classifier):**
  * **LOPO (*Leave-One-Protein-Out*, 15 folds):** Train the classifier on 14 proteins, then grade it on the 1 unseen protein; repeat 15 times so every protein is tested completely out-of-sample.
  * **LOFO (*Leave-One-Superfamily-Out*, 6 folds):** Hold out an *entire protein family* at once—most importantly holding out **all 9 protein kinases (180 of 300 rows)** together—so the classifier must predict on kinases after training only on the 6 non-kinase proteins (120 rows).
* **Pre-Registered vs. Exploratory:** A **pre-registered** test locks down its exact hypothesis, formula, and pass/fail threshold *before* looking at the results. An **exploratory** result observes patterns after the data are in—valuable for generating sharp hypotheses, but not final statistical proof.
* **Simpson's Paradox:** A famous statistical twist where a score looks useless when you pool different groups together, yet works well *inside* each individual group.

---

## 2. How We Built a Fair Study: Two Lenses Kept Strictly Separate

Why combine two repositories (`../ml-project2-2` and `../ml-project2`) instead of using just one? Because each answers a question the other cannot—and we **never average their numbers together**:

1. **The Wide-Angle Survey (`Cohort B`, from `../ml-project2`):**
   We audited **3,507 real X-ray PDB crystal structures** (`5,714` protein–drug pairs across 25 proteins) to measure real-world pocket motion against each protein's own same-drug noise floor:
   * **8 Primary Targets ("Clear Passes"):** Clearly reshape above experimental noise even inside one crystal-packing form (`DOT1L`, `BACE1`, `ABL1`, `INHA`, `IDH1`, `GRIA2`, `MK14`, `MAPK1`).
   * **6 Secondary Targets ("Flagged"):** Move overall, but crystal packing or mutations confound the motion (`ADORA2A`, `ESR1` [0 residues move inside one space group], `EGFR`, `KRAS`, `MCL1`, `IDH1_site2`).
   * **11 Negative Controls:** Do not clear their experimental noise floor—including clean rigid pockets (`PKM2`, `TP53`) and a noisy control (`PPARG`). These let us test whether an AI produces false alarms when nothing should move.
   * *(Note: the tier thresholds were set after inspecting the crystal data. In an earlier pre-registered baseline test, an existing flexibility AI called **Flexpert-3D** ranked moving residues moderately well [$\rho = 0.345$] yet failed to beat simple crystallographic fuzziness measurements [B-factors, $\Delta\rho = -0.054$], proving that spotting naturally "soft" spots is not enough.)*

2. **Our Main Controlled Experiment (`Cohort A`, from `../ml-project2-2`):**
   Real PDB archives mix slightly trimmed protein sequences. So for our centerpiece study, we purified the test to **15 shape-shifting proteins**, each having **one exact identical protein sequence** across **3 crystal structures (`empty`, `Drug A`, `Drug B` — 45 crystals total)**: 4 kept from our original screen (`EGFR`, `GRIA2`, `HSP90AA1`, `MAPK14`) plus 11 added via instructor-assisted PDB mining. Every protein shifts its pocket backbone by **at least `2.0 Å`** between `empty` and `Drug A` and again between `Drug A` and `Drug B` (up to **`9.71 Å`** in Aurora A!).
   * **A Crucial Detail About Training Data:** **44 of these 45 crystal structures (97.8%)** were released *before* Boltz-2's June 1, 2023 training cutoff (only `EGFR` Drug B is newer). *(We checked structure release dates; we did not check exact ligand-level training overlap as in PLINDER.)* Failing to switch between two shapes that almost certainly appeared in training points to an **in-distribution mode-switching failure**, not an unfamiliar-molecule problem.
   * **Why Two-Drug Preference Matters Most:** In `10 of 15` triples, the `empty` and `Drug B` crystals are already within `1.1 Å` of each other—so a lazy empty-like prediction still scores as "accurate" on Drug B! That is why our threshold-free **two-drug preference test** (*does Drug A land closer to Crystal A AND Drug B land closer to Crystal B?*) is the sharpest test of genuine switching.
   * **Exact Uniformity:** All **450 fresh predictions** (`15 proteins × 3 states × 2 step_scale settings × 5 sketches`) ran on one **NVIDIA H200 GPU** (`Boltz 2.2.1`, single random `seed = 0`, identical 256-sequence alignments, collision potentials **off**, `0` failures).

---

## 3. Finding 1: Sensing Without Switching

Placing our Wide-Angle Survey (`Cohort B`) next to our 15-Protein Experiment (`Cohort A`) reveals a striking split between what happens *inside* a pocket and what happens at the *whole-shape* level:

![Figure 1. Two-Scale Experimental Architecture: Residue Sensitivity vs. State Switching](results/figures/fig1_study_architecture_and_paradox.png)

> **How to read Figure 1:** **Panel A** maps how our two cohorts and diagnostic stress tests fit together. **Panel B** shows how well Boltz-2 ranks *individual moving residues inside each pocket* (teal bars) versus its own confidence score (grey bars)—higher is better. **Panel C** shows how many of our 15 proteins correctly match *both* Drug A and Drug B to their own crystal: **teal** = both match; **red** = both collapse onto the *same* crystal; **purple** = the AI drew A and B backwards!

* **Up close (residue by residue, `Cohort B`):** After subtracting out naturally floppy and blurry residues, Boltz-2's predicted movement across different drugs correlates with real crystal movement at **partial $\rho = 0.468$** (positive on all `8 of 8` primary proteins; $p = 0.0039 = 1/256$, the lowest possible $p$-value for an 8-protein sign-flip test). It beats Boltz-2's own confidence baseline under the full-atom policy (`+0.265`, $p = 0.023$); under the stricter crystal-observed atom mask, the advantage sits right on the borderline (`+0.232`, `6/8` positive, $p = 0.047$ in the summary table / `0.051` in the upstream report text).
* **From afar (whole pockets and discrete shape switches):**
  * Across the 25 survey proteins (`Cohort B`), Boltz-2 passes **5 of 8** reshaping proteins but also triggers **3 of 11** false alarms (`AKR1B1`, `HSP90A`, `PPARG`; Fisher $p = 0.144$, not statistically significant) and cannot rank which proteins move most ($\rho = 0.095$).
  * Across our 15 matched triples (`Cohort A`), Boltz-2's #1 confidence pick (`rank 0`) gets *both* drugs closer to their own crystal on only **3 of 15** proteins at `step_scale = 1.5` (`GRIA2`, `NTRK2`, `REN`) and **2 of 15** at `step_scale = 1.2` (`GRIA2`, `NTRK2`). **10 to 12 proteins collapse onto one pocket shape**, and `FGFR1` (`scale15`) and `MAP4K4` (both arms) actually **swap** A and B backwards!

**The Simple Intuition (Valley vs. Mountain Ridge):** Picture a marble resting in **Valley A**, separated by a tall ridge from **Valley B**. When you change Drug A to Drug B, Boltz-2 tilts the marble gently in the **right direction** along the floor of Valley A (so it knows *which* residues want to move!)—but the push is too weak to climb over the ridge into Valley B.

---

## 4. Finding 2: Loosening the Focus Dial (`step_scale`: 1.5 → 1.2) Widens Spread, Yet Missing Shapes Still Dominate

When an AI misses a pocket across 5 sketches, we separate two completely different problems:
1. **Failure of Imagination (Support Failure):** *All five* sketches stayed outside `2.0 Å`. No selector can pick a pocket the AI never drew.
2. **Failure of Judgment (Selection Failure):** At least 1 of the 5 sketches *did* get inside `2.0 Å`, but Boltz-2's #1 confidence pick missed it.

![Figure 2. Reverse-SDE Drift Scaling and Support-vs.-Selection Breakdown](results/figures/fig2_matched_triple_sde_and_support.png)

> **How to read Figure 2:** **Panel A** compares every usable selection rule (top six bars) against the retrospective crystal-oracle ceiling (bottom two grey bars). **Panel B** plots all 30 drug-bound inputs at `step_scale = 1.2`: each horizontal bar connects Boltz-2's #1 confidence pick (open diamond) to its best sketch of 5 (filled dot). Everything left of the red dashed **`2 Å`** line is accurate.

| Selection Rule (`Cohort A`, 15 Proteins) | Empty Right (/15) | Bound Right (/30) | Both Own (/15) | Typical Bound Error | Mean Sketch Spread | Atomic Clashes (/150) |
|---|---:|---:|---:|---:|---:|---:|
| **Sharp (`1.5`) · Top overall confidence (`rank 0`)** | 8 | 16 | 3 | 1.85 Å | 0.97 Å | 13 (5 severe) |
| **Sharp (`1.5`) · Highest drug-contact (`ligand_iptm`)** | — | 16 | 3 | 1.76 Å | 0.97 Å | 13 (5 severe) |
| **Soft (`1.2`) · Top overall confidence (`rank 0`)** | **9** | 16 | 2 | 1.65 Å | **1.34 Å** | 15 (5 severe) |
| **Soft (`1.2`) · Highest drug-contact (`ligand_iptm`)** | — | **18** | **3** | **1.08 Å** | **1.34 Å** | 15 (5 severe) |
| **Soft (`1.2`) · Lowest trained ML4 warning risk** | — | 16 | **3** | 1.65 Å | **1.34 Å** | 15 (5 severe) |
| *Answer-key ceiling: Sharp (`1.5`) Crystal Oracle* | *9* | *20* | *4* | *0.99 Å* | *0.97 Å* | *13* |
| *Answer-key ceiling: Soft (`1.2`) Crystal Oracle* | *11* | *20* | *5* | *0.99 Å* | *1.34 Å* | *15* |

### Three Honest Takeaways From Figure 2
1. **Failures of imagination outnumber failures of judgment:** Even an omniscient crystal oracle only improves bound accuracy from `16/30` to `20/30` (`4/30` selection misses per arm) and two-drug switching to at most `5/15`. **10 of 30** bound inputs per arm (`9` identical across both settings, including `AURKA_B` stuck at `9.2–10.1 Å`, `EGFR_A` `3.3 Å`, `HSP90AA1_B` `3.2 Å`, `PYL2_B` `3.1 Å`, and `GRIN1_B` `2.3 Å`) fail **`0 out of 5`**. *(Threshold sensitivity check, `t9`: `8` of the `20` `0/5` pools sit just outside `2.0 Å` between `2.0` and `2.5 Å`; sweeping the cutoff from `1.5 Å` to `3.0 Å` shifts `rank 0` accuracy smoothly from `13/30` to `22/30`.)*
2. **Loosening `step_scale` (`1.5 → 1.2`) adds spread without causing extra atomic clashes:** Mean pocket spread rises **+38.0%** (`0.971 → 1.339 Å`, higher in `12/15` proteins; unadjusted Wilcoxon $p = 0.026$, **Holm-adjusted $p = 0.10$** across four pre-specified paired tests—notice the average jump is driven strongly by `MET`, `MAP4K4`, and `AURKA`, while the *median* per-protein spread stays at `0.69–0.70 Å`). Crucially, atomic clash rates stay virtually unchanged (`13/150` vs. `15/150` PoseBusters clashes; `5/150` severe clashes in each arm).
3. **Treat `18/30` as an observed maximum, not a proven win:** Picking by `ligand_iptm` at `scale12` achieves the highest observed bound accuracy (`18/30`, median error `1.08 Å`, `0` swaps)—but it is the best of **six** post-hoc selector × setting combinations (sign test vs. `rank 0` $p = 0.50$; RMSD $p = 0.64$), while the raw error rate across all 150 sketches nudges slightly up (`43.3% → 45.3%`). Also, all 450 predictions used a single random seed (`seed = 0`), so trunk run-to-run variation was not measured here.

---

## 5. Finding 3: Exploratory Under-the-Hood Tweaks — Why Surface Knobs Never Cure Collapse

Remember Boltz-2's two-stage architecture: a deterministic **Planner (the Trunk)** builds one blueprint per seed, and then the **Sketcher (Diffusion)** draws 5 sketches from that *same* blueprint. Mathematically, varying `step_scale` only widens the Sketcher's local wiggle—it never tests whether the **Planner** itself locked onto the wrong valley!

To see whether changing the Planner's inputs fixes pocket collapse, we examined **1,495 Stage 4 GPU ablation jobs** from `Cohort B` (single seed `0`, up to `24` complexes per target). **Transparency note:** In `Cohort B`, the pre-registered tests behind the first three bullets below were *not confirmed* (`H-Ctx-1`, `H-Init-1`) or *falsified* (`H-Prior`), so we present all of these as **exploratory observations and hypotheses**, not proven causal laws:

![Figure 3. Stage 4 Ablations (Exploratory)](results/figures/fig3_causal_trunk_localization_and_oracle_wall.png)

> **How to read Figure 3:** **Panel A** compares empty-protein sketch spread (blue) vs. drug-bound spread (teal) alongside how close the empty-protein average lands to the real drug-bound average along its main motion axis (PC1). **Panel B** shows what happens when missing helper molecules (`+NAD`, `+NDP+dimer`) are restored: drug docking jumps up sharply (grey → blue), yet `INHA`'s pocket motion (`var_PC1`, red bar) stays at **1%**. **Panel C** compares multi-alignment pooling (`15` sketches), coordinate averaging (`L2 centroid`), and a cheating 15-sketch oracle against the dashed `1.0` crystal line.

* **Empty vs. Drug-Bound Ensembles (`Panel A`):** Along the single main motion axis (`1-D crystal PC1`), Boltz-2's empty-protein average already sits within `0.09–0.29` standard deviations of the real drug-bound average on `6 of 8` primary proteins, while adding a drug shrinks sketch spread by `0.94×` to `6.4×` across the 8 primaries (`DOT1L` `6.4×`, `GRIA2` `3.5×`, `ABL1` `2.1×`, down to `INHA` `0.94×`). *(Caveat: upstream `H-Init-1` was not confirmed because 1-D PC1 hides full 3D shifts—for instance, `MK14` is `2.96 Å` away in full 3D coordinates yet only `0.17 SD` on PC1.)*
* **Docking the Drug Properly Still Leaves `INHA`'s Loop Frozen (`Panel B`):** Adding `INHA`'s missing natural cofactor `+NAD` boosted accurate drug docking 4× (`3/24 → 12/24`, i.e., `12.5% → 50.0%`), yet its pocket loop stayed frozen at `var_PC1 ≈ 0.01×`. *(One target, one seed; upstream joint threshold `H-Ctx-1` was not met.)*
* **Evolutionary Alignments, Recycling, Potentials, and Coordinate Averaging (`Panel C`):**
  * Pooling across moderate alignment depths (`full + d64 + d16`, 15 sketches) raised `GRIA2`'s clamshell motion from `0.66 → 1.00` while keeping rigid control `PKM2` completely still (`0.03 Å`; deleting the alignment completely [`msa_empty`] caused `PKM2` to unfold wildly by `141.5×`). *(Caveat: `GRIA2`'s gain sits within run-to-run batch drift, and `H-Prior` was falsified on its pre-registered targets.)*
  * On **`BACE1`**, pocket movement stayed shrunk to half size (`Sr = 0.44–0.50`) across *every* alignment depth (even empty!), *every* recycling count (`1, 3, 10`), potentials on or off (`pot_off` shifted `BACE1` `Sr` by just `+0.04`), and even a 15-sketch crystal oracle (`Sr = 0.48`)—a remarkably stubborn pattern on one target that is *consistent with* (though does not prove) a limitation baked into the model's trained weights.
  * Taking the 3D average across sketches (`L2 centroid`, orange bars) lowers single-structure error while shrinking drug-to-drug pocket differences (`Sr`), which is the expected arithmetic effect of averaging samples.

### How Four Shared Proteins Connect Both Studies Cleanly
Four proteins appeared in *both* `Cohort A` and `Cohort B`, and each tells a consistent individual story:
* **`GRIA2` (The Clean Success):** Works cleanly in both cohorts (`A/B` switching at both step scales; strong residue ranking `0.803`; lowest fake-drug bending `0.28×`).
* **`MAPK14` / `MK14` (The Outvoted Minority):** Passes across 240 crystals in `Cohort B`, yet collapses at `rank 0` on `Cohort A`'s triple—because Boltz-2 *did* sketch the true Drug A pocket (`0.66 Å`) in 2 of 5 tries, while 3 collapsed sketches outvoted it!
* **`EGFR` (The One-Sided Switch):** Its `empty` and `Drug B` pockets already match (`0.53 Å`; `5/5` accurate), whereas its shifted `Drug A` state (`3.73 Å`) fails **`0/5`** across both scales, matching Stage 4's mode-collapse readout.
* **`HSP90AA1` / `HSP90A` (The Apparent Paradox Explained):** In `Cohort B`, `HSP90A` landed in the `control` tier because its pocket lid moves across crystal packings even with the *same* drug (inflating its noise floor so only 2 residues cleared `+1.0 Å` despite `S/F = 2.97`). On `Cohort A`'s purified `3.35 Å` triple, all `10/10` Drug B sketches lock onto Drug A's pocket (`3.3 Å` wrong, `97.6%` local confidence, `0/10` clashes). Both observations fit one picture: small marginal wiggle without crossing the large `3.35 Å` barrier.

---

## 6. Finding 4: Exploratory "What-If" Stress Tests & The Atomic-Collision Audit

To test how Boltz-2 behaves under controlled chemical changes, `Cohort B` ran **559 exploratory synthetic stress tests** (`seed = 0`, potentials **on**), which pair illuminatingly with our **zero-leakage PoseBusters atomic-collision audit** on `Cohort A`'s 300 drug-bound predictions (potentials **off**):

![Figure 4. Counterfactual Stress-Tests and Steric-Clash Audit](results/figures/fig4_counterfactuals_and_clash_ejection_duality.png)

> **How to read Figure 4:** **Panel A (top)** shows what happens when Boltz-2 is given size-matched *foreign drugs* stolen from unrelated proteins: red bars near or above `1.0x` mean fake drugs bend the pocket just as much as real drugs, even though `ligand_iptm` (blue labels) ranks real drugs higher (`AUROC 0.92–1.00`)! **Panel A (bottom)** shows that because fake drugs still receive `0.945–0.964` scores, a normal `0.80` cutoff rejects **0%** of fakes. **Panel B** compares what happens when a bulky drug hits a stiff pocket with collision penalties **OFF** (top: severe atomic overlap in `GRIN1_B`) versus **ON** (bottom: the drug gets ejected out of `INHA`).

1. **Fake Foreign Drugs (`60` swaps): Confidence Knows, Coordinates Don't Care (`Panel A`):**
   * Boltz-2's `ligand_iptm` head separates real drugs from foreign decoys cleanly on 4 targets (`AUROC 0.92–1.00`; `0.75` on `MAPK1`, `0.53` on `PKM2`; 10 decoys each).
   * Yet Boltz-2's 3D sketcher has **no "refuse to bind / stay empty" mode**—so it forces the foreign drug inside and bends the pocket by **`91%–212%`** of normal real-drug movement (`BACE1` `2.12×`, `MAPK1` `1.02×`, `DOT1L` `0.98×`, `PPARG` `0.91×`; only `GRIA2` stays specific at `0.28×`).
   * Worse, fake drugs still receive ultra-high `ligand_iptm` scores (**`0.945–0.964`** vs. `0.967–0.995` for real drugs). A standard `τ = 0.80` cutoff rejects **0%** of fakes. Cranking the cutoff to `τ = 0.98` rejects **95%** of fakes at `81.3%` real-drug retention—*however, `τ = 0.98` was picked from a sweep on these exact same 136 complexes with no held-out targets, and the right cutoff depends on the protein (`PKM2` real ligands sit at `0.782`)*.
2. **Tiny 1-Atom Edits (`122` bioisostere null edits): Diagnosing `PPARG`:**
   * Swapping a single peripheral atom rarely triggers false motion (`14/122 = 11.5%` violations above sampling noise; `TP53` `0/18`, `PKM2` `2/18`). Even `PPARG` has **`0/15` violations** despite `2.86 Å` shifts because its own same-drug wobble reaches **`9.10 Å`**—pointing to random instability rather than oversensitivity to tiny chemical tweaks.
3. **Bulky Drugs vs. Stubborn Pockets: Clash (`Potentials OFF`) vs. Ejection (`Potentials ON`) (`Panel B`):**
   * **With collision penalties OFF (`Cohort A`, 300 bound sketches):** **28 sketches** violate the PoseBusters atomic-clash rule (`21/28 = 75.0%` are genuinely wrong pockets, Fisher $p = 0.001$ across 12 distinct inputs). All **10 of 10** sketches with severe overlap (`≥ 0.25 Å`) are wrong pockets—led by **`GRIN1` Drug B**, where bulky `DK1` is jammed into the tiny glycine pocket down to **`1.37 Å`** (`1.18 Å` forbidden overlap!) while Boltz-2 still reports **`ligand_iptm = 0.928–0.978`**! *(Honest statistical caveat from `t10`: those 10 severe-clash draws come from just **two inputs**—9 from `GRIN1_B` and 1 from `CDK2_A`—and the `0.25 Å` cutoff was chosen on these same data, so treat this as two clear physical events rather than a general precision percentage.)*
   * **With collision penalties ON (`Cohort B` Suite 3A, 56 growth ladders `H → Me → Et → iPr → tBu → Ph`):** Pocket atoms shift in the right direction (`median ρ = 0.57–0.71`), yet barely open (`only 18%` clear `1.5×` noise). Instead of opening `INHA`'s frozen pocket, the repulsive penalty **ejects the drug `> 4 Å` out of the site** in `7/10` bare ladders (`2/10` when `+NAD` is restored; single target).

---

## 7. Finding 5: Our Trained Warning Classifiers vs. Simple Baselines — And Where Warnings Go Blind

Can we train a lightweight machine-learning **warning classifier** to predict when a Boltz-2 pocket is `> 2.0 Å` wrong using *only* prediction-time clues (zero peeking at crystals)?

**Yes—we explicitly built, trained, and evaluated regularized logistic-regression classifiers (`StandardScaler + L2 LogisticRegression(C=1.0)`) on all 300 drug-bound predictions (`133` true errors)** across three nested zero-leakage feature sets:
* **`ML4` (the original 4-feature classifier trained in `ml-project2-2`):** uses `confidence_score`, `ligand_iptm`, `local_pocket_plddt`, and `peer_pocket_rmsd_median` (pocket disagreement across the 5 sketches).
* **`ML5` (+ PoseBusters Clash):** adds `max_vdw_overlap_A`.
* **`ML6` (+ PoseBusters Clash + Drug Wobble):** adds both `max_vdw_overlap_A` and `peer_ligand_rmsd_median_A` (how much the *drug pose itself* jumps across the 5 sketches).

We tested every trained classifier under **15-fold LOPO** (unseen proteins) and **6-fold LOFO** (all 9 kinases held out together), and compared them honestly against simple **zero-training rules** (`confidence_score` alone, `ligand_iptm` alone, `local_pocket_plddt` alone, and a parameter-free `Severe Clash ≥ 0.25 Å + Confidence` gate):

![Figure 5. Selective Prediction Under LOPO and LOFO](results/figures/fig5_selective_prediction_lopo_lofo_simpson.png)

> **How to read Figure 5:** **Panel A** compares each method's overall ranking score (**AUROC**, higher is better; red dashed line at `0.50` = coin flip) across unseen proteins (blue), unseen protein families (red), and inside individual proteins (teal). **Panel B** shows the **Simpson's Paradox** of `ligand_iptm`: furthest left (weakest global warning, `0.527`) yet near the very top (one of the lowest distances from the best sketch inside a 5-sketch pool!).

| Warning Method (`t7` & `t10`) | Trained Model? | Global AUROC (Unseen Proteins) | Global AUROC (Kinases Held Out) | Errors Caught in 60 Warnings | Within-Protein AUROC | Avg. Gap to Best Sketch |
|---|---|---:|---:|---:|---:|---:|
| **Severe Clash Gate + Boltz Confidence** | **No** *(0.25 Å set in-sample)* | **0.828** | **0.828** | 31 / 60 (51.7%) | 0.607 | 0.357 Å |
| **Boltz `confidence_score` alone** | **No (zero-train)** | **0.811** | **0.811** | 31 / 60 (51.7%) | 0.607 | 0.361 Å |
| `ML6` (4 internal + Clash + Drug Wobble) | **Yes (trained LR)** | 0.791 | 0.586 | **32 / 60 (53.3%)** | **0.638** | **0.264 Å** |
| `ML5` (4 internal + PoseBusters Clash) | **Yes (trained LR)** | 0.758 | 0.534 | 29 / 60 (48.3%) | 0.588 | 0.352 Å |
| `ML4` (4 internal features — `ml-project2-2`) | **Yes (trained LR)** | 0.743 | 0.554 | 31 / 60 (51.7%) | 0.607 | 0.368 Å |
| Local pocket `pLDDT` alone | No (zero-train) | 0.714 | 0.714 | 24 / 60 (40.0%) | 0.526 | 0.457 Å |
| Boltz `ligand_iptm` alone | No (zero-train) | **0.527** | 0.527 | 25 / 60 (41.7%) | 0.469 | **0.339 Å** *(18/30)* |

### Four Honest Lessons From Comparing Trained Classifiers Against Simple Baselines
1. **Boltz-2's built-in `confidence_score` beats `ML4`—and ties `ML6` within statistical noise:** On unseen proteins (`LOPO`), `confidence_score` alone (`0.811`) reliably beats the original 4-feature classifier `ML4` (`0.743`, paired difference `+0.068 [+0.018, +0.123]`). Adding physical clash and drug-wobble clues lifts the trained classifier from `0.743 → 0.791` (`ML6`, paired gain `+0.048 [-0.004, +0.117]`) and achieves the lowest within-pool regret (`0.264 Å`), **yet `ML6` is still statistically indistinguishable from Boltz `confidence_score` alone** (`ΔAUROC = -0.020 [-0.067, +0.035]`, `t10`).
2. **Why every trained classifier dropped when kinases were held out (`LOFO: 0.53–0.59`):** Because the 9 kinases make up **180 of our 300 rows**, holding all kinases out leaves only **120 training rows from 6 proteins**! A 4-to-6-weight logistic model trained on just 6 proteins cannot calibrate its baseline intercept (`mean predicted risk on kinases = 0.28` vs. `true error rate = 0.56`, `Brier = 0.27–0.30`). That is primarily a small-training-set / intercept-shift failure rather than proof of a universal superfamily barrier—while **within-protein equal-effort warnings stayed unchanged (`30–31 / 60`)**.
3. **The `0.828` clash-gate boost comes from just one protein (`GRIN1`):** Putting the parameter-free `≥ 0.25 Å` steric-clash flag ahead of `-confidence_score` gives the highest number in the table (`0.828` vs. `0.811`, paired `Δ = +0.017 [0.000, +0.055]`), and zero-parameter rules are trivially unaffected by cross-validation splits. **However, removing `GRIN1` erases the entire gain (`0.804` vs. `0.803`, `t10`)**, so Boltz's single `confidence_score` remains the primary workhorse.
4. **Why `ligand_iptm` behaves like Simpson's Paradox (`Figure 5B`):** Globally across different proteins, `ligand_iptm` is squished near `0.97–0.99`, making it a coin-flip global warning light (`0.527`). Yet *inside* a single 5-sketch pool, small relative differences rank better pockets first—giving the lowest raw regret (`0.339 Å`) and `18/30` on `scale12`. Ranking *across* proteins and picking *inside* one 5-sketch pool are two different jobs!

### Sorting All 60 Drug-Bound Pools Into Descriptive Categories (`Figure 6`)

Plotting all 300 drug-bound sketches by their **sketch-to-sketch disagreement** (horizontal) versus their **true pocket error** (vertical)—alongside `PPARG` from `Cohort B`—sorts our observations into four clear, descriptive regimes *(note: these are labels describing what we observed, not validated automated detectors)*:

![Figure 6. Ensemble Spread vs. True Pocket Error with Descriptive Regime Labels](results/figures/fig6_three_regime_uq_and_collapse_taxonomy.png)

> **How to read Figure 6:** Each dot is one of our 300 drug-bound sketches. **Horizontal:** how much the 5 sketches disagree with each other. **Vertical:** true distance error from the laboratory crystal (anything above the red dashed `2 Å` line is wrong). **Purple triangles** mark severe PoseBusters atomic clashes (`≥ 0.25 Å`); the **blue square** is `PPARG` from `Cohort B`.

1. **Regime I — Wobbly Instability & Lone Outliers (`spread > 2.0 Å`):** In `Cohort B`, flagging `holo_self_floor > 2.0 Å` isolates noisy `PPARG` (`3.05 Å`, while the other 10 panel proteins sit at `0.16–1.13 Å`—only 1 positive on a tuned panel, so precision/recall cannot be generalized). In `Cohort A`, `ML4` penalized a lone `REN_B` `rank 0` outlier (`1.23 Å` peer spread) to pick `rank 1` (`0.61 Å` error), flipping Renin from `A/A` to `A/B` *(though that flip rests on a tiny `0.008 Å` margin and vanishes under any `≥ 0.01 Å` tie band)*.
2. **Regime II — The Bimodal Minority-Mode Trap (`MAPK14` Drug A, `scale15`):** Boltz-2 *did* sketch the true Drug A pocket in `2/5` tries (`0.66 Å`, `0.98 Å`), while `3/5` collapsed onto `B` (`2.9–3.2 Å`). Because the right sketches were a minority, peer-consensus distance marked them as outliers (`1.74 Å` vs. `1.19 Å`), while `ligand_iptm` ranked a true-mode sketch first.
3. **Regime IIIa — Compressive Collapse (`0/5` accurate *with* atomic clash: `GRIN1_B`, `CDK2_A`, and `EGFR_A` at `scale15`):** All 5 sketches lock onto a *too-tight* wrong pocket. Internal confidence is fooled (`ipTM 0.93–0.98`), whereas steric overlap and large drug-pose jitter (`2.29–6.76 Å`) flag these specific inputs.
4. **Regime IIIb — Permissive Collapse (`0/5` accurate *without* atomic clash: `HSP90AA1_B`, `AURKA_B`, `PYL2_B`, `CSNK2A1_A`, `FGFR1_B`, `MET_A/B`, plus `BACE1`/`INHA`):** All 5 sketches lock onto a *roomy or alternate-loop* wrong pocket where the drug fits with **zero atomic clashes (`0.00 Å` overlap)**, tight agreement (`< 0.5 Å`), and **85%–99.5% confidence**—despite **`2.1–10.1 Å` pocket errors**! **None of the six prediction-time clues we tested flags these pools.** Whether other external physical signals (like full free-energy scoring) could detect them remains an open question.

---

## 8. Practical Advice & Full Scientific Honesty

### What Practitioners Can Do Today vs. Hypotheses for Future AI Training

| Level | Practical Step | What to Expect (Honest Evidence) |
|---|---|---|
| **Inputs (Today)** | Include native helper cofactors (`NAD`/`NDP`) and biological twin chains whenever present in the pocket | Exploratory single-target gains: `INHA` docking `3/24 → 12/24`, drug ejection `7/10 → 2/10`; `IDH1` misplacement `21/24 → 12/24` |
| **Sampling & Picking (Today)** | Try a softer dial (`step_scale = 1.2`) and/or moderate alignment pools (`full + d64 + d16`, *never* empty); rank candidates within a pool using `ligand_iptm` (avoid coordinate averaging) | Widens diversity `+38%` (Holm $p = 0.10$) without extra clashes; `18/30` at `scale12` is a post-hoc observed max ($p = 0.50$); keeps rigid `PKM2` null (`0.03 Å`) |
| **Warning Checks (Today)** | Use Boltz's built-in **`confidence_score`** as your main warning flag; optionally pair it with a PoseBusters clash check and a sketch-spread check, and calibrate any `ligand_iptm` cutoff per protein | `confidence_score` reaches `AUROC 0.811` and catches ~half of errors at equal effort (`31/60`); clash gate adds `+0.017` (one protein, `GRIN1`); `τ = 0.98` was tuned in-sample |
| **Future AI Training (Untested Hypotheses)** | (1) Rebalance empty vs. drug-bound training sets; (2) train with non-binding decoy drugs and an explicit "unbound" state; (3) train directly on pairs of `(same protein, Drug A vs. Drug B)` to reward genuine state switching | Suggested by the hard `0/5` and `k = 15` oracle walls (`HSP90AA1_B`, `AURKA_B`, `BACE1`, `INHA`), but not yet tested by retraining here |

### Six Honest Scope & Provenance Disclosures
1. **Strict Non-Pooling:** `Cohort A` (backbone `Cα` RMSD, collision potentials off) and `Cohort B` (all-atom noise-floor ratios, collision potentials on/off) are never merged into one average. Separate checks (`89%–91%` of pocket error is backbone `Cα`; `pot_off` changes `BACE1` `Sr` by `+0.04`) suggest protocol differences do not explain away the collapse.
2. **Tough, Kinase-Heavy Selection:** Our 15 main proteins were deliberately chosen for large (`≥ 2.0 Å`) pocket rearrangements, and `9/15` (60%) are protein kinases. Findings characterize hard flexible targets, not rigid proteins.
3. **Training-Cutoff & Single-Seed Limits:** `44/45` structures in `Cohort A` predate Boltz-2's June 2023 cutoff (checked by structure release date, not ligand-level similarity), and all Boltz-2 runs across both cohorts used one random seed (`0`).
4. **Upstream Statistical Caveats Kept Front and Center:** `ligand_iptm` `18/30` is the best of six post-hoc combinations; `REN`'s rescue rests on a `0.008 Å` margin; and `confidence_score` reliably beats the 4-feature classifier `ML4` globally.
5. **Cohort B Provenance Disclosure:** An upstream audit (`ml-project2/reports/audit_2026-12-07.md`) found that on `2026-12-06` the Stage 1–4 pipeline was edited and re-run without a dated deviation record (for example, `PKM2` moved residues changed `0 → 1` and `DOT1L` `S/F` CI shifted `3.7–14.5 → 1.9–12.5`), the freeze tags `stage3-scorer-v1` and `stage4-prereg` do not exist in git, Stage 3/4 remains uncommitted, and upstream Stage 4 pre-registered criteria `H-Ctx-1`/`H-Init-1`/`H-Prior` were not confirmed or were falsified. Accordingly, all Stage 4 numbers in this report are treated strictly as **exploratory re-analysis**.
6. **Static Snapshots vs. Kinetics:** Static crystal structures cannot distinguish kinetic *induced fit* from *conformational selection* (`10/15` triples have `apo ≈ B` within `1.1 Å`, and `EGFR` αC-in exists in apo crystals).

---

> **One-Sentence Takeaway:** Boltz-2 can often sense *which* individual residues in a binding pocket respond to a drug, and its built-in `confidence_score` (optionally paired with a basic atomic-clash check) flags roughly half of pocket errors—yet on 12–13 of 15 shape-shifting proteins it still collapses onto one favorite pocket shape, and clash-free **Permissive Collapse** remains completely invisible to every prediction-time clue we tested.
