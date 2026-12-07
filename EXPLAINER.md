# Sensitivity Without Switching — Plain-Language Guide

*An accessible companion to [`REPORT.md`](REPORT.md). Every number below comes from the CSV tables in `results/tables/`. Revised 2026-12-07 after an internal referee review: wording now states how strong each result is, and the Cohort B Stage 4 results are labelled exploratory because the upstream pre-registered tests behind them were not confirmed.*

---

## 1. The Big Question in One Sentence

When you swap **Drug A** for **Drug B** inside the same flexible protein pocket, **does an AI structure predictor (Boltz-2) switch the pocket into the right shape, or does it keep drawing the same shape while reporting high confidence?**

Think of a binding pocket not as a rigid metal lock, but as a **flexible leather glove** that reshapes depending on whether it is empty (**apo**), holding **Drug A**, or holding **Drug B**. If an AI draws the wrong glove shape—or fails to warn us when it guessed wrong—drug designers can waste months optimizing molecules for a pocket that does not exist in nature.

---

## 2. How Our Two Studies Fit Together Like Two Halves of a Microscope

To answer this honestly, we combined two complementary experiments without ever mixing their measurements:

1. **The Wide-Angle Lens (`Cohort B`, from `../ml-project2`):** We first examined **3,507 real laboratory X-ray crystal structures** (`5,714` protein–ligand complexes across 25 proteins). Why? Because even two crystals holding the *same* drug jitter slightly due to experimental noise. Measuring each protein against its own **same-drug noise floor** proved that 8 proteins clearly reshape, 6 are confounded by crystal packing or mutations, and 11 show no measurable pocket switch above noise (giving us clean **rigid controls** like `PKM2` and `TP53`, plus an unstable control `PPARG`).
2. **The High-Precision Microscope (`Cohort A`, our main spine from `../ml-project2-2`):** We next took **15 shape-shifting proteins** with **identical sequences** across three exact laboratory snapshots (`empty`, `Drug A`, `Drug B` — **45 crystals** where every pocket moves by at least **2.0 Å**), and asked Boltz-2 for **450 fresh predictions** on a single NVIDIA H200 GPU: 5 independent random sketches per input at both a sharp focus setting (`step_scale = 1.5`) and a softer, more exploratory setting (`step_scale = 1.2`).
3. **The Stress-Test Workbench (`Stage 4` + our new Physics Audit):** Finally, we ran **1,495 intervention jobs** (exploratory; the pre-registered tests behind them were not confirmed upstream) (restoring missing helper molecules like `NAD`, thinning evolutionary sequence alignments, changing recycling steps), **559 synthetic "what-if" drug tests** (inflating a drug step-by-step, swapping 1 atom, or feeding totally foreign drugs), and a **zero-cheating physics clash check** across all 300 drug-bound predictions.

---

## 3. Five Lessons, With Their Strength Stated

### Lesson 1: Boltz-2 Feels *Which* Pocket Atoms Should Move, Yet Refuses to *Switch* Shapes (`Figure 1`)
At first glance, our two datasets seemed to disagree:
- Across thousands of crystals (`Cohort B`), Boltz-2 ranked *which individual residues inside a pocket respond to different drugs* impressively well (**partial correlation 0.468**, positive on all 8 reshaping proteins; with only 8 proteins the smallest possible p-value, 1/256, is what the test returns, so this is a consistent direction rather than a precise estimate).
- Yet on our 15 clean matched triples (`Cohort A`), Boltz-2 collapsed **12 to 13 out of 15 proteins** onto the *same* pocket shape for both Drug A and Drug B—even though **44 of the 45 test crystals were published before Boltz-2's training cutoff** (we checked structure dates, not whether the same ligands appear in training).

**One way to picture it (a hypothesis, not a measured mechanism):** a ball in Valley A, separated by a ridge from Valley B. A different drug tilts the ball in the right direction along the valley floor (the residue-level correlation) but rarely moves it over the ridge.

### Lesson 2: A softer sampler setting (`step_scale = 1.2`) spreads the sketches out but does not change accuracy (`Figure 2`)
Turning `step_scale` down from `1.5` to `1.2` widened the average variety among Boltz-2's 5 sketches by **+38%** (higher in 12 of 15 proteins; p = 0.026 before, and 0.10 after, correcting for the four tests that were run) without more atomic collisions (`13` vs. `15` out of 150 sketches). Picking among those sketches by the drug-contact score (`ligand_iptm`) gave **18 of 30** accurate drug-bound pockets — the best of six selection rules we tried, and not statistically different from the default 16 of 30 (p = 0.50).

Yet even a magical **crystal oracle** (peeking at the laboratory answer key to pick the best of 5 sketches) only reached **20 of 30** bound pockets and **5 of 15** two-drug pairs. For **10 of 30** bound inputs (`9` failing at *both* settings, including Aurora A's Drug B at **9.2 Å**), none of the five sketches was within 2 Å; for 8 of these 20 cases the best sketch was between 2.0 and 2.5 Å, so the exact count depends on the cut-off.

### Lesson 3: Inference-time settings did not remove the problem in the cases tested (`Figure 3`, exploratory)
Why couldn't softer diffusion find those missing valleys? Because Boltz-2 has two stages: a deterministic **"planner" (the trunk)** that decides the overall blueprint once, followed by a **"sketcher" (the diffusion sampler)** that draws 5 variations of that blueprint. The Stage 4 ablations (one random seed, up to 24 structures per protein, and the pre-registered success criteria were not met upstream) showed the following:
- **Empty-pocket sketches overlap the drug-bound ones along one axis:** on 6 of 8 primary proteins the empty-pocket average sits within 0.3 standard deviations of the drug-bound average along the main crystal axis only (in full 3D one of them is 3 Å away). Adding a drug shrinks sketch-to-sketch wobble by 0.9–6× depending on the protein.
- **Right drug pose did not give the right pocket shape in one case:** adding the missing cofactor `NAD` to `INHA` raised correct drug placement from 3 to 12 of 24 structures while the pocket loop's movement stayed at about 1 % of the crystal value. One protein; the pre-registered criterion was not met.
- **Thinning the sequence alignment:** `GRIA2`'s hinge motion rose from 66 % to 100 % of the crystal value, but the upstream analysis found this within run-to-run variation, and the pre-registered test on `BACE1`/`MAPK1`/`PKM2` failed. `PKM2` (a rigid control) stayed still with thinned alignments and moved a lot with no alignment at all. `BACE1` stayed at about half the crystal amplitude at every alignment depth, recycle count and even a 15-sketch oracle — consistent with a limitation in the trained model, though not proof of it.

### Lesson 4: Fake drugs, atomic clashes and ligand displacement (`Figure 4`, exploratory)
Two behaviours were seen:
1. **The confidence score separates fake drugs, but the pocket still moves:** When we fed Boltz-2 size-matched drugs stolen from totally unrelated proteins (**foreign decoys**), Boltz-2's confidence score (`ligand_iptm`) ranked real drugs above fakes well on four of six proteins (**AUROC 0.92–1.00**; 0.75 and 0.53 on the other two; 10 fakes per protein). Fake drugs still scored **0.945–0.964**, so a `0.80` cut-off rejects none of them; a `0.98` cut-off rejects 95 %, but that number was chosen on the same data it is scored on. The pocket moved about as much for fakes as for real drugs (**91–212 %**).
2. **Clashes and displacement when the predicted pocket does not open:**
   - **With collision-avoidance turned OFF (`Cohort A`):** in `GRIN1` Drug B the drug is placed with atoms **1.37 Å** apart while `ligand_iptm` reads **0.93–0.98**. The 10 sketches with severe overlap ($\ge 0.25\text{ Å}$) are all wrong pockets, but they come from just two inputs (`GRIN1_B`, `CDK2_A`) and the 0.25 Å cut-off was chosen on these same 300 sketches.
   - **With collision-avoidance turned ON (`Cohort B`):** the drug is displaced out of the pocket instead (7 of 10 `INHA` ladders without its cofactor, 2 of 10 with it).

### Lesson 5: Warning lights — Boltz's own confidence score is the best one we found (`Figures 5–6`)
Can a simple warning light tell a scientist when *not* to trust a predicted pocket? Testing strictly on unseen proteins (15-fold LOPO) and unseen protein families (holding out all 9 kinases at once, 6-fold LOFO) gave two results:
- **No warning light beat Boltz-2's own `confidence_score`** (AUROC 0.81). Adding clash and ligand-wobble features raised the learned model from 0.74 to 0.79, which is not distinguishable from 0.81 (paired bootstrap interval includes zero). Putting a severe-clash flag ahead of the confidence score gives 0.83 on paper, but the gain comes entirely from one protein (`GRIN1`); without it the two are identical. Holding out all nine kinases at once dropped every learned model to 0.53–0.59 — mainly because a model fit on the remaining six proteins has too little to learn from.
- **Four descriptive categories of failure (`Figure 6`):**
  1. **Wobbly Instability (`PPARG`, `REN` outlier):** The 5 sketches disagree (`> 2 Å`). A spread rule flags `PPARG`, the one unstable protein among 11 in the panel; with one positive case, precision and recall cannot be estimated.
  2. **The Minority-Mode Trap (`MAPK14` Drug A):** 2 of 5 sketches drew the *right* pocket (`0.66 Å`), while 3 drew the *wrong* one. Majority-vote consensus discards the right answer; in this one case within-pool `ligand_iptm` ranking kept it.
  3. **Compressive Collapse (`GRIN1` Drug B, `CDK2` Drug A):** The AI locks onto a *too-tight* wrong pocket. Internal confidence does not flag it; the atomic-clash check does, in these two cases.
  4. **Permissive Collapse (`HSP90AA1` Drug B, `AURKA` Drug B, `PYL2` Drug B):** The AI locks onto a *roomy* wrong pocket where the drug fits with **zero atomic clashes**, **97% confidence**, and **< 0.5 Å sketch-to-sketch agreement**—yet the pocket is **3–10 Å wrong**. None of the six signals we tested flags these cases. Training models to represent several pocket states explicitly is a plausible remedy, not one we tested.

---

> **Bottom line:** On these 15 proteins Boltz-2 rarely produces both ligand-specific pocket shapes for the same sequence, even though the structures were available at training time. Its own confidence score is the best warning light we found, and it flags about half of the wrong pockets at a fixed review budget. The cases it misses — tight, clash-free, high-confidence sketches of the wrong pocket — were not flagged by anything we tested.
