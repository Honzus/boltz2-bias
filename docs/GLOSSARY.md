# Glossary

This glossary is for readers who know machine learning but not structural biology. Each entry says what a term means and, where useful, where it shows up in this repository. File, column and setting names are in `code font`. Numbers quoted here come from [REPORT.md](../REPORT.md) or from the tables in `results/tables/`.

Contents: [Three pictures to start with](#three-pictures-to-start-with), [Proteins and structures](#proteins-and-structures), [Boltz-2 and its outputs](#boltz-2-and-its-outputs), [The two cohorts](#the-two-cohorts), [Evaluation of Cohort A in this repository](#evaluation-of-cohort-a-in-this-repository), [Terms of the Cohort B tables](#terms-of-the-cohort-b-tables), [Statistics used](#statistics-used), [Terms used only in REPORT.md](#terms-used-only-in-reportmd), [Tools and files](#tools-and-files).

## Three pictures to start with

These are aids for intuition. They are not measured mechanisms.

**The glove.** Textbooks draw a protein and a drug as a rigid lock and key. Many binding pockets behave more like a leather glove: the pocket has a different shape when it is empty, when it holds ligand A, and when it holds ligand B. The study asks whether Boltz-2 draws the right glove shape for each ligand.

**The planner and the sketcher.** Boltz-2 works in two stages. A deterministic network (the trunk, the "planner") reads the input once and produces one internal blueprint. A diffusion sampler (the "sketcher") then draws several 3D structures from that same blueprint. Settings of the sampler, such as `step_scale`, change how much the sketches differ from each other. They do not change the blueprint.

**The valley and the ridge (a hypothesis).** Picture a ball in valley A, separated by a ridge from valley B. A different ligand tilts the ball in the right direction along the floor of valley A, which is the residue-level correlation seen in Cohort B. It rarely moves the ball over the ridge into valley B, which is the missing switch between pocket shapes seen in Cohort A. REPORT.md offers this as one way to read the results, not as something it measured.

## Proteins and structures

**Protein.** A chain of amino acids that folds into a 3D shape. The shape decides what the protein does. Think of the amino-acid sequence as the input string and the folded shape as the target.

**Residue.** One amino acid in a protein chain. Residues are numbered from 1 along the sequence.

**Backbone, C-alpha atom (Cα), side chain.** Every residue has a central carbon atom called C-alpha. The C-alpha atoms and their neighbours form the backbone, the spine of the chain. Each residue also has a smaller branch, the side chain. Moving a side chain is like wiggling a finger; moving the backbone is like bending the wrist. Cohort A measures pocket error on the Cα atoms only: one 3D point per residue.

**Heavy atom.** Any atom that is not hydrogen. `clash_features.py` uses heavy atoms only.

**Chain.** One continuous molecule in a structure file. In a Boltz-2 output the protein is chain `A` and the ligand is chain `B` (`PROTEIN_CHAIN`, `LIGAND_CHAIN` in `clash_features.py`). These chain names are unrelated to "ligand A" and "ligand B".

**Ligand.** A small, drug-like molecule that binds to a protein. Each Cohort A protein has two ligands, called A and B.

**Binding pocket.** The cavity of the protein where the ligand sits. In this repository's features, the pocket of a prediction is the set of residues that have a heavy atom within 5 Å of a ligand heavy atom (`POCKET_CONTACT_CUTOFF_A`).

**Apo.** The protein without a ligand ("empty").

**Holo.** The protein with a ligand bound. Cohort A has two holo states per protein: `A` (with ligand A) and `B` (with ligand B). Column `state` holds `apo`, `A` or `B`.

**Conformation, conformational state.** One particular 3D arrangement of the same protein. A flexible protein can adopt several. Apo, A and B are three conformational states.

**Matched triple.** The three crystal structures (apo, A, B) of one Cohort A protein. They have exactly the same sequence, so differences between them are not caused by a changed protein.

**Crystal structure (X-ray).** A 3D structure measured by experiment: X-rays are scattered by a crystal of the protein. Here crystal structures are the ground truth, the "answer key".

**PDB, PDB entry.** The Protein Data Bank is the public archive of experimental structures. Each entry has a four-character ID such as `2GS2`.

**mmCIF (`.cif`).** The text format of a structure: one row per atom with its coordinates. Boltz-2 writes its predictions as `.cif` files (`data/cohort_a/predictions/`).

**Resolution.** How fine the detail of a crystal structure is, in Å. Lower is better.

**B-factor.** A per-atom number in a crystal structure that says how smeared out the atom is. High values mark soft or disordered parts. Cohort B uses it as a simple baseline for "which residues move".

**Crystal packing, crystal form, space group.** In a crystal, copies of the protein touch each other. These contacts can change the pocket slightly. The same protein can crystallise in different arrangements (crystal forms); the space group names the symmetry of the arrangement. Cohort B checks whether a pocket difference survives inside a single space group, so that it is not an effect of packing.

**Construct.** The exact protein sequence used in one experiment. Laboratories often trim or mutate a protein. Different constructs of the same protein can differ in the pocket for reasons unrelated to the ligand.

**Chemical scaffold.** The core framework of a small molecule. Ligands with different scaffolds are different families of molecules.

**Cofactor.** A natural helper molecule that sits in or next to the pocket, such as `NAD` or `NDP`. If it is left out of the input, the model sees a pocket with a piece missing.

**Homodimer, oligomer.** Two (or more) copies of a protein bound to each other. Some pockets are formed only when the partner copy is present.

**Superfamily.** A group of proteins with a shared ancestor and the same overall 3D fold. The 15 Cohort A proteins fall into 6 superfamilies (`SUPERFAMILY_MAP` in `config.py`).

**Kinase (protein kinase).** A protein that attaches phosphate groups to other molecules. Kinases are flexible and are common drug targets. 9 of the 15 Cohort A proteins are kinases. They share a fold, so they are not 9 independent examples.

**Ångström (Å).** A unit of length: 0.1 nanometre, about the width of a hydrogen atom. A carbon-carbon bond is about 1.5 Å long.

**RMSD (root-mean-square deviation).** The typical distance between matching atoms of two structures: square the distances, average, take the square root. It is in Å. Lower means more similar. It is the error metric of the study.

**Kabsch alignment (superposition).** The rotation and shift that best lays one set of points on another, found with a singular value decomposition (SVD). Structures have arbitrary position and orientation, so they must be aligned before an RMSD means anything. Code: `kabsch_transform` in `clash_features.py`.

**Core and pocket.** To measure a pocket change, two structures are first aligned on a rigid part of the protein that does not move (the core). The RMSD is then measured on the pocket residues only. A large value means the pocket changed shape while the rest stayed put. For Cohort A the upstream study fixed both residue lists per protein (at least 20 core Cα and 10 pocket Cα, not overlapping).

**Ligand-conditioned adaptation, induced fit, conformational selection.** Crystal snapshots show that the final pocket shape differs between ligand A and ligand B. REPORT.md calls this ligand-conditioned conformational adaptation. The snapshots cannot show the order of events. In induced fit the ligand pushes the pocket into shape. In conformational selection the pocket already visits both shapes and the ligand stabilises one. Neither cohort can tell the two apart, so the report avoids the term "induced fit".

## Boltz-2 and its outputs

**Co-folding.** Predicting the 3D coordinates of the protein and the ligand together, from the sequence and the ligand's chemical graph. Older docking software kept the protein rigid and only placed the ligand.

**Boltz-2, AlphaFold 3.** Two co-folding neural networks of a similar two-stage design (see the next entries). This study tests Boltz-2 (version 2.2.1 in Cohort A). Its weights are fixed; neither this repository nor the upstream studies train it.

**Trunk (Pairformer).** The first stage of Boltz-2. A deterministic network reads the sequence, the MSA and the ligand, and produces internal representations (written `s` and `z` in REPORT.md). It runs once per input and seed.

**MSA and MSA depth.** A multiple sequence alignment lists sequences of the same protein from many species, lined up position by position. The model reads it as extra input. MSA depth is the number of sequences given. The Cohort A arms used here have 256. The upstream study later added arms with 32 sequences, a random subset of the 256; they are not used here. Cohort B also tests reduced depths: `d64` and `d16` (64 and 16 sequences) and `msa_empty` (none).

**Recycling (recycles).** How many times the trunk feeds its own output back in as input. Cohort A uses 3. Cohort B also tests 1 and 10.

**Templates.** Known structures of related proteins that a predictor may be given as hints. Cohort A uses none.

**Diffusion sampler (reverse diffusion, reverse SDE).** The second stage of Boltz-2. It starts from random noise and removes the noise step by step (200 steps in Cohort A), guided by the trunk's output, until a 3D structure remains. This is the same idea as in image diffusion models. "SDE" stands for stochastic differential equation, the mathematical description of the process. Each run starts from fresh noise, so several different structures can be drawn from one trunk output.

**`step_scale` (η).** A setting of the sampler. During denoising, a deterministic pull toward the model's preferred shape is mixed with small random nudges (stochastic churn). `step_scale` sets how strong the pull is. 1.5 is the default and concentrates the samples around one shape. 1.2 loosens the pull, so the samples of one input differ more. It is the one setting that Cohort A varies.

**Arm.** One sampler setting applied to all inputs. Cohort A has two arms in this repository: `scale15` (`step_scale` 1.5) and `scale12` (`step_scale` 1.2). The upstream study has 8. In the Cohort B tables an "arm" is one variant of a Stage 4 experiment.

**Sample (draw), K.** One structure produced by the sampler. Boltz-2 draws K structures per input; K is 5 in Cohort A. Informally: a "sketch".

**Rank, rank 0.** Boltz-2 sorts the samples of an input by its own `confidence_score`, best first, and writes them as `<job>_model_0.cif` to `_model_4.cif`. Rank 0 is the structure Boltz-2 would show as its answer.

**Seed.** The random seed of a run. Every Boltz-2 run analysed in this repository uses seed 0, so this repository does not measure variation between runs. The Cohort A study later added runs with seed 1; they are not analysed here.

**Inference potentials (steering potentials).** Optional correction terms that Boltz-2 can add during sampling to push clashing atoms apart. They are off in Cohort A, so that the raw network output is visible. They are on in Cohort B, which also tests on against off.

**`confidence_score`.** Boltz-2's single overall quality estimate for one sample, between 0 and 1.

**`ligand_iptm` (ipTM).** ipTM (interface predicted template modelling score) estimates how well two parts of a complex are placed relative to each other, from 0 to 1. `ligand_iptm` is the value for the protein-ligand interface.

**pLDDT, `local_pocket_plddt`.** pLDDT is Boltz-2's confidence per residue, from 0 to 100. Boltz-2 stores it in the B-factor column of the `.cif` file. `local_pocket_plddt` is its mean over the pocket residues of a prediction.

**Ensemble spread (peer disagreement).** How much the 5 samples of one input differ from each other. A model that is unsure should show a large spread. Two features measure it: `peer_pocket_rmsd_median` (pocket) and `peer_ligand_rmsd_median_A` (ligand position). See the feature list below.

**Core-aligned spread (`core_pair_mean_all45_A`).** A second measure of ensemble spread, used by the upstream Cohort A study as its main one. The 5 samples of an input are aligned on the rigid core (see "Core and pocket"), the pocket RMSD of every pair of samples is measured, and the mean is taken over the pairs and then over all 45 inputs. `peer_pocket_rmsd_median` aligns on the Cα atoms outside the pocket instead and covers the bound inputs only, so the two measures give different numbers. This repository does not compute the core-aligned spread. It quotes it from `data/cohort_a/upstream_summaries/grid_master_table.csv`.

**Mode collapse (single-structure bias).** A protein has two valid ligand-bound pocket shapes, A and B. Mode collapse means the model predicts the same shape whichever ligand it is given. REPORT.md calls it conditional mode collapse, because the output does not follow the condition (the ligand).

**Trunk variance and sampler variance.** By the law of total variance, the variation of the predicted structure splits into two parts: the variation among the samples drawn from one trunk output, and the variation of the trunk output itself. Drawing K samples from one trunk run only probes the first part. If the trunk output is wrong, all K samples can agree with each other and still be wrong. REPORT.md section 1 states this formally and uses the words aleatoric (noise of the sampler) and epistemic (uncertainty of the model itself).

**Deep ensemble.** Several independently trained copies of a model, whose disagreement estimates the model's own uncertainty. Boltz-2's multiple samples are not a deep ensemble: they share one set of weights and one trunk output.

**Training cutoff.** Boltz-2 was trained on structures released before June 1, 2023. A structure released earlier may have been seen in training. 44 of the 45 Cohort A reference structures pre-date the cutoff. REPORT.md therefore calls a failure on them an in-distribution failure, as opposed to an out-of-distribution failure on new kinds of molecules. Only release dates were checked, not whether the same ligands occur in the training set.

## The two cohorts

**Cohort A.** The controlled experiment of the repository `ml-project2-2`. The part used here is its two original arms: 15 proteins x 3 inputs (apo, A, B) x 2 arms x 5 samples = 450 predictions, each scored against the crystal structures. This repository uses the 300 ligand-bound predictions. The upstream study later grew to 8 arms (1,800 predictions); the other six arms are not used here. Files: `data/cohort_a/`.

**Cohort B.** The benchmark of the repository `ml-project2`: 25 protein targets with many crystal structures each, analysed in four stages. This repository reads only its summary tables. Files: `data/cohort_b/tables/`.

**Non-pooling rule.** The cohorts measure different things under different settings. No number in this repository is averaged over both. Every table row names its cohort.

**Bridge targets.** The four proteins that occur in both cohorts, as (Cohort A name, Cohort B name): `GRIA2`/`GRIA2`, `MAPK14`/`MK14`, `EGFR`/`EGFR`, `HSP90AA1`/`HSP90A` (`BRIDGE_TARGETS` in `config.py`). Table `t3` puts their results side by side.

**Mechanistic exemplars.** Five more Cohort B targets that `t3` lists because REPORT.md discusses them: `BACE1`, `INHA`, `PKM2`, `TP53`, `PPARG`.

**The 15 Cohort A proteins.** Protein kinases: `AURKA`, `CDK2`, `CSNK2A1`, `EGFR`, `FGFR1`, `MAP4K4`, `MAPK14`, `MET`, `NTRK2`. Others: `GRIA2`, `GRIN1` (one superfamily), `HSP90AA1`, `PYL2`, `REN`, `TNKS2`. An input is written `<PROTEIN>_<state>`, for example `GRIN1_B` is GRIN1 with ligand B.

**Pre-registered, exploratory.** A pre-registered test fixes its hypothesis, formula and pass threshold before the results are seen. An exploratory result is a pattern noticed after the data are in. It can suggest a hypothesis, but it is not a confirmed finding. All Cohort B Stage 4 results are treated as exploratory here, because their pre-registered tests were not confirmed or were falsified upstream.

## Evaluation of Cohort A in this repository

**Input, job.** One protein with one of its ligands, for example `AURKA_A`. Column `job`. There are 30 ligand-bound inputs.

**Pool.** The 5 samples of one input in one arm. 30 inputs x 2 arms = 60 pools.

**`own_pocket_rmsd` (pocket error).** The pocket RMSD between a prediction and the crystal that matches its input: a ligand-A prediction against crystal A, a ligand-B prediction against crystal B. It is computed upstream after aligning on the core, and comes with the score tables. The tables also give the distance to each crystal: `rmsd_to_apo`, `rmsd_to_A`, `rmsd_to_B`.

**`wrong_pocket`, accurate.** The binary label. `wrong_pocket` is 1 when `own_pocket_rmsd` is above 2.0 Å. A prediction at or below 2.0 Å is called accurate. 133 of the 300 bound samples are errors. Table `t9` repeats the counts for cut-offs from 1.5 to 3.0 Å.

**`nearer_holo`.** For a ligand-bound prediction: which of the two ligand-bound crystals it is closer to, `A`, `B` or `tie`. It needs no threshold.

**`both_own`, `both_same`, swap.** Per protein, take one pick for ligand A and one for ligand B and compare their `nearer_holo` values. `both_own`: the A pick is nearer crystal A and the B pick nearer crystal B, so the model told the ligands apart. `both_same`: both picks are nearer the same crystal, so the model gave one pocket shape for both ligands. Swap: A is nearer B and B nearer A. REPORT.md calls the `both_own` count the two-ligand preference and writes the outcomes as `A/B` (both own), `A/A` or `B/B` (both same).

**Why the two-ligand test matters.** In 9 of the 15 triples the apo and B crystals are within 1.1 Å of each other (a tenth, `REN`, is at 1.105 Å). An apo-like prediction then scores as an accurate B pocket. The accuracy count alone can therefore look better than the model's ability to switch. The `nearer_holo` comparison does not have this problem.

**Usable selector.** A rule that picks 1 of the 5 samples using prediction-time outputs only. Examples: rank 0, highest `ligand_iptm`, lowest risk from a warning model.

**Crystal oracle (best of 5).** The sample closest to the crystal, chosen with the answer. It cannot be used on a new protein. It is an upper bound that shows whether the correct shape occurred among the samples at all. REPORT.md calls the set of shapes the sampler can produce the sample support.

**Sampling failure (support failure, 0/5).** None of the 5 samples of a pool is accurate. No selector can repair this. Informally: a "failure of imagination".

**Selection failure (selection miss).** At least one sample of the pool is accurate, but rank 0 is not. Informally: a "failure of judgment".

**Zero leakage.** A feature is zero-leakage if it is computed from the prediction alone (its `.cif` and confidence file), never from a crystal structure or a label. A warning method built on such features can run on a protein with no known structure. Two tests check it. `tests/test_clash_features.py` reads the source of `clash_features.py` and fails if it imports anything but the standard library and four packages (`gemmi`, `numpy`, `pandas`, `scipy`), or mentions the label files or label columns. A scan of the source cannot see a file name that is built at run time, so `tests/test_file_access.py` runs the feature code on a copy of some predictions and fails if it opens a file outside that copy.

**The features (table `t6`).** `clash_features.py` computes them per sample:
1. `confidence_score`: Boltz-2's overall score.
2. `ligand_iptm`: Boltz-2's protein-ligand interface score.
3. `local_pocket_plddt`: mean pLDDT of the pocket residues.
4. `peer_pocket_rmsd_median`: median pocket Cα RMSD between this sample and the other 4 samples of its pool, after aligning on the Cα atoms outside the pocket.
5. `min_interatomic_dist_A`: smallest distance between a protein atom and a ligand atom.
6. `n_clashes_lt_2p0A`: number of protein-ligand atom pairs closer than 2.0 Å.
7. `max_vdw_overlap_A`: largest van der Waals overlap (see below).
8. `posebusters_clash_flag`: 1 if that overlap is above 0.
9. `severe_clash_flag`: 1 if that overlap is at least 0.25 Å.
10. `peer_ligand_rmsd_median_A`: median ligand RMSD between this sample and the other 4, in the same alignment. REPORT.md calls it ligand-pose dispersion.

Features 1 to 4 are the "internal" features that the upstream study already used.

**Van der Waals (vdW) radius.** A table value for the size of an atom of a given element. This repository uses the table of Bondi (`BONDI_VDW_RADII`).

**Steric clash.** Two atoms placed closer than real atoms can be. "Steric" means "about atoms getting in each other's way".

**PoseBusters.** A published set of plausibility checks for predicted ligand positions (Buttenschoen et al., 2024). Its clash rule: a protein atom and a ligand atom overlap if they are closer than 0.75 times the sum of their vdW radii.

**vdW overlap, severe clash.** The overlap of an atom pair is 0.75 x (sum of the two radii) minus their distance. Above 0 is a clash. From 0.25 Å on, this repository calls it severe. The 0.25 Å cut-off was chosen on the same 300 samples it is evaluated on; `t10` shows other cut-offs.

**Warning score (risk score).** One number per sample that should be high when the pocket is wrong. The study compares 12 of them (table `t7`).

**Selective prediction.** Deciding per prediction whether to trust it or to flag it for review. A warning score is the tool for this.

**ML4, ML5, ML6.** Three logistic regressions that output the probability of a wrong pocket. ML4 uses features 1 to 4. ML5 adds `max_vdw_overlap_A`. ML6 adds `peer_ligand_rmsd_median_A` as well. Each is a scikit-learn pipeline: `StandardScaler`, then L2-regularised `LogisticRegression` with `C=1.0`. The scaler and the model are fit inside each training fold.

**Parameter-free (zero-training) score.** A warning score that needs no fitting, such as minus the `confidence_score`. Cross-validation does not affect it, because nothing is trained.

**Severe-clash gate.** The parameter-free score "severe clash first, then low confidence": `severe_clash_flag * 10 - confidence_score`. Every sample with a severe clash ranks above every sample without one.

**LOPO (leave-one-protein-out).** Cross-validation with 15 folds. Each fold holds out all samples of one protein and trains on the other 14. Without this, near-identical samples of the same protein would leak between train and test.

**LOFO (leave-one-superfamily-out).** The same with whole superfamilies: 6 folds. It is a harder test. The kinase fold holds 180 of the 300 rows, so its model is trained on 120 rows from 6 proteins.

**Out-of-fold.** The score of a sample comes from a model that was not trained on that sample's protein (or superfamily). `bound300_oof_predictions.csv` holds these scores.

**Equal-effort warnings (top-2, Precision@2).** A fair comparison of warning scores: each score flags the 2 riskiest of the 10 samples of every protein in every arm. That is 60 warnings for every score. A score is judged by how many of its warnings hit a wrong pocket.

**Pooled, within-protein and within-pool measures.** Pooled means computed over all 300 samples at once: can the score tell wrong from right across proteins? The macro within-protein AUROC is computed inside each protein and then averaged. The within-pool measures ask whether the score orders the 5 samples of one pool correctly: a rank correlation with the true error, and the top-1 regret.

**Top-1 regret.** For one pool: the pocket error of the sample the score would pick, minus the pocket error of the best sample. In Å; 0 is ideal.

**Outcome types of a pool (collapse taxonomy, table `t8`).** Each of the 60 pools gets one label:
- `Rank0_Accurate`: rank 0 has an accurate pocket.
- `Selection_Miss`: rank 0 is wrong, but another sample is accurate.
- `Compressive_Collapse_0of5`: all 5 are wrong, and at least one has a PoseBusters clash. This rule alone defines the type. The name stands for a reading: that the predicted wrong pocket is too tight for the ligand. No pocket size is measured, so the reading is a hypothesis. REPORT.md calls this regime IIIa.
- `Permissive_Collapse_0of5`: all 5 are wrong, and none has a clash. This rule alone defines the type. The name stands for a reading: that the wrong pocket is roomy enough for the ligand. That is a hypothesis too. Boltz-2's confidence is high in these pools, and in 7 of the 15 such pools the samples also agree closely (pocket spread below 0.5 Å). None of the six features tested flags these pools. REPORT.md calls this regime IIIb.

These are labels for what was observed, not validated detectors.

**Regime I (instability).** REPORT.md's name for cases where the samples of one input disagree strongly. The Cohort B example is the target `PPARG`.

**Regime II (minority-mode trap).** REPORT.md's name for a pool in which the correct shape was sampled, but only in a minority of the samples. A rule that trusts the consensus of the samples then discards the correct one. The example is `MAPK14_A` at `scale15`: 2 of 5 samples have the correct pocket.

**Protein-clustered bootstrap.** See [Statistics used](#statistics-used).

## Terms of the Cohort B tables

**Target.** One protein (or one binding site of a protein) of Cohort B.

**Unit.** One protein chain with its ligand in one crystal structure. Cohort B has 5,714 units from 3,508 PDB entries. The entry count is the sum of the per-target counts, so an entry used by two targets is counted twice.

**Stages 1 to 4.** Stage 1: how much crystal pockets differ between ligands, compared with the noise floor. Stage 2: a learned flexibility predictor against a B-factor baseline. Stage 3: Boltz-2 predictions against crystals, per target and per residue. Stage 4: exploratory follow-up experiments on Boltz-2.

**Noise floor (F).** Two crystals of the same protein with the same ligand still differ slightly, because of crystal packing and refinement. This repeat difference is the noise floor.

**Signal (S), signal-to-floor (S/F).** The signal is the pocket difference between crystals that hold different chemical scaffolds. S/F divides it by the noise floor. A value of 1 means that changing the ligand adds nothing beyond experimental noise. Only movement clearly above 1 counts as ligand-conditioned adaptation.

**Tier: primary, secondary, control.** Stage 1 sorted the 25 targets by S/F. Primary ("clear pass", 8 targets): the pocket moves above the floor, also inside one space group. Secondary ("flagged", 6 targets): it moves overall, but a crystal-form or construct difference could explain it. Control ("not above floor", 11 targets): no movement above the floor. The controls show whether a model reports movement where there is none. The tier rules were set after the data had been inspected.

**P2P (prediction-to-prediction).** Cohort B compares Boltz-2 predictions for different ligands with each other, and predictions of the same input with each other, in the same way as crystals are compared. This gives a predicted signal and a predicted noise floor.

**Target pass.** Stage 3's verdict that Boltz-2 predicts ligand-dependent pocket movement for a target. 5 of 8 primary targets pass; 3 of 11 controls also pass, which are false positives.

**Excess.** Per residue: how far its movement between different ligands exceeds its noise floor (written `Q90 - Q95` in REPORT.md).

**Partial ρ (`prho`).** A rank correlation, over the pocket residues of one target, between predicted and crystal movement, after the general softness of each residue has been removed. It asks whether the model moves the right residues, beyond "soft residues always move more".

**`-pLDDT_apo` baseline.** The comparison score for partial ρ: Boltz-2's own per-residue confidence on the apo prediction, with a minus sign. It stands for "the model's generic idea of which residues are floppy".

**`atoms=all`, `atoms=xtal_observed`.** Two choices of which atoms enter the Stage 3 comparison: all atoms, or only atoms that are resolved in the crystal structures.

**Flexpert-3D.** A published neural network that predicts residue flexibility (Kouba et al., 2025). Stage 2 found that it ranks moving residues mostly by general softness and does not beat the B-factor baseline.

**`Sr`, `Fr`.** `Sr` is the signal of the predictions divided by the signal of the crystals. Below 1, the predicted pockets differ less between ligands than the real ones do (compressed amplitude). `Fr` is the same ratio for the noise floor. "Pair-matched" means both are computed on the same pairs of units.

**PC1, `|r(PC1)|`, `var_PC1`.** PC1 is the first principal component of the crystal pocket coordinates of a target: the main direction in which its pocket varies. `|r(PC1)|` is the correlation of predicted and crystal positions along it (is the direction right?). `var_PC1` is the predicted variance along it divided by the crystal variance (is the size right?). PC1 is one dimension only. A prediction can look close on PC1 and be far away in full coordinates.

**Self floor (`holo_self_floor`, `apo_self_floor`).** How much predictions of the same input differ from each other. A large value marks an unstable target.

**Spread/skill.** The spread of the samples divided by their true error. 1 is ideal. Below 1 the samples agree with each other more than their error justifies.

**`PIT_out`.** The share of crystal values that fall outside the range covered by the samples.

**Pose success, misplacement.** Pose success is the share of units whose ligand is placed within 2 Å of its crystal position. Misplacement is the share placed more than 4 Å off. Both are about the ligand, not the pocket.

**Ablation.** An experiment that changes one input or setting and observes what changes. Stage 4 changes the cofactor and partner chains (Phase 2A, "context"), compares apo with holo predictions (2B), reduces the MSA (2C), and changes recycling and potentials (2D).

**Counterfactual complex.** A protein paired with a ligand that was changed on purpose, to test how the model reacts. Stage 4 Phase 3 has 559 of them, in three suites:
- **Suite 3A, steric-push ladder.** A group on the ligand is grown step by step (`H`, `Me`, `Et`, `iPr`, `tBu`, `Ph`). The pocket should open more at each step.
- **Suite 3B, bioisostere null edit.** One atom is swapped for a similar one. The pocket should not change. A change above the sampling noise is a violation.
- **Suite 3C, decoy swap.** The ligand is replaced by a ligand of similar size from an unrelated protein.

**Cognate, decoy.** The cognate ligand is the one that really binds the target. A decoy is a foreign ligand that should not.

**Forced occupancy.** Boltz-2 has no output that means "this ligand does not bind". It places every ligand it is given into the pocket. REPORT.md uses this term for the observation that the pocket deforms for decoys about as much as for cognate ligands.

**Ejection.** With inference potentials on, a ligand that does not fit is pushed more than 4 Å out of the pocket, instead of the pocket opening.

**ipTM gate (τ).** The filter "reject a prediction whose `ligand_iptm` is below τ". Two values are quoted: 0.80 and 0.98. The value 0.98 was selected on the same complexes it is scored on.

**Mitigations M1, M2, M3.** Stage 4 Phase 4 tries three remedies. M1: filters (the ipTM gate and a self-floor stability gate). M2: other ways to turn the samples into one answer. M3: pooling samples from several MSA depths.

**`centroid`, `best_iptm`, `oracle`, `pool_k15`.** Ways to choose an answer from the samples in M2 and M3. `centroid` averages the coordinates of the samples. `best_iptm` takes the sample with the highest `ligand_iptm`. `oracle` takes the sample closest to the crystal. `pool_k15` pools 15 samples from three MSA depths. Averaging lowers the point error and also lowers `Sr`. REPORT.md notes that this is the expected arithmetic of averaging and is not evidence about the training loss.

**`e3rd`.** A column of the M3 table (`excess_3rd`). REPORT.md quotes it to show that the rigid control `PKM2` stays still when MSA depths are pooled (0.03 Å).

**H-Ctx-1, H-Init-1, H-Prior, H-Inf-1.** Names of hypotheses that the Cohort B study wrote down before testing. H-Ctx-1 belongs to the context experiments (Phase 2A) and H-Init-1 to the apo-against-holo comparison (2B); neither was confirmed. H-Prior belongs to the MSA experiments (2C) and was falsified on its pre-registered targets. H-Inf-1 belongs to the inference-settings experiments (2D) and was triggered on `PPARG`. REPORT.md gives the outcomes.

What the hypotheses said. The statements below are quoted word for word from the upstream pre-registration, `ml-project2/reports/stage4_preregistration.md` (section 3). That file is not committed in the upstream repository and is not part of this one; the quotations were taken from the upstream working tree on 2026-12-10. The outcomes are those of the upstream `stage4_failure_report.md`, section 9, which REPORT.md cites. Upstream splits H-Prior into two parts.

- H-Ctx-1: "Restoring native context increases `pose_success_rate` (`lig_rmsd_pocketfit < 2.0 Å`) by **≥ +30 percentage points** on `INHA` and **≥ +30 pp** on `IDH1`, and cuts `frac_misplaced_4A` by **≥ 50% relative** on both."
- H-Init-1: "Recompute Q1 Forms 1–4 using the 5-sample apo ensemble vs. 5-sample holo ensemble on identical MSAs. If the primary-tier median apo→holo displacement minus `F_sample` floor remains **≤ +0.10 Å** (`p > 0.05`) and apo centroid remains within **< 1.0 SD** of the crystal holo mean on ≥ 6/8 primaries, then Q1's near-zero excess is confirmed as **true holo-prior bias**, not a `k = 1` or MSA-mismatch artifact."
- H-Prior-1: "On `BACE1` and `MAPK1`, `msa_d64` or `msa_d16` increases `spread_skill_ratio` by **≥ +0.15** and reduces `PIT outside` by **≥ −0.15** while keeping `pose_success_rate` within **−10 pp** of `msa_full`."
- H-Prior-2: "On `BACE1`, `msa_d64`/`msa_d16` increases pair-matched `Sr_matched` by **≥ +0.15** (toward 1.0) without causing `PKM2` to falsely pass (`n_moved_1p0 < 3` on `PKM2`) and without inflating `F_sample` on `PKM2` by > 2×."
- H-Inf-1: "Turning potentials off changes `Sr_matched` on `BACE1`/`MAPK1` by **|ΔSr| ≥ 0.10** or changes `PPARG`'s off-axis `var_ratio_total` by **≥ 25%** (testing whether inference-time potentials damp induced fit or amplify `PPARG` drift), monitored alongside steric clash / PoseBusters-style ligand validity."

## Statistics used

Samples of one protein are not independent: the 20 bound samples of a Cohort A protein share the protein. Tests and intervals therefore use the protein (N = 15) or the target as the unit.

**p-value.** The probability of a result at least as extreme as the observed one if there were no real effect. Below 0.05 is the usual threshold for "unlikely by chance".

**Spearman correlation (ρ).** A correlation of ranks, from -1 to +1. It checks whether two lists put items in the same order.

**Partial Spearman correlation.** A Spearman correlation after the influence of a third variable has been removed from both lists. See partial ρ above.

**Sign-flip test.** A test of whether the mean of N values differs from 0. It compares the observed mean with the means under all 2^N ways of flipping the signs. With 8 targets the smallest possible p-value is 1/256 = 0.0039. A result at this floor says the direction is consistent across the 8 targets, not that the estimate is precise.

**Fisher's exact test.** A test for a 2 x 2 table of counts, such as pass/fail by primary/control. It is exact for small counts.

**Wilcoxon signed-rank test.** A paired test on numbers, such as per-protein spread under two settings. It ranks the absolute differences and needs no normality assumption.

**Sign test.** A paired test that only counts how many differences are positive and how many negative.

**Holm adjustment.** A correction of p-values when several tests are run, so that the chance of any false positive stays at the chosen level. The adjusted p-value is never smaller than the unadjusted one.

**Protein-clustered bootstrap.** A confidence interval made by drawing whole proteins with replacement (15 draws from 15), recomputing the measure, and taking the 2.5th and 97.5th percentiles over 5,000 rounds. Drawing proteins and not single rows respects that the rows of one protein are correlated. With 15 clusters the intervals are approximate. The repository has two implementations (in `warning_evaluation.py` and `robustness.py`). They draw their random numbers differently and are kept separate on purpose, so that each table keeps its numbers.

**Paired bootstrap.** Two scores are evaluated on the same resampled data in every round. The interval is then for their difference. If it contains 0, the two scores are not distinguishable. Table `t10`.

**AUROC.** Area under the ROC curve: the probability that a randomly chosen wrong pocket gets a higher warning score than a randomly chosen accurate one. 0.5 is chance, 1.0 is perfect. It measures ranking only, not whether a probability is right.

**AUPRC.** Area under the precision-recall curve. It looks at how pure the highest-ranked warnings are.

**Brier score.** The mean squared difference between a predicted probability and the 0/1 outcome. Lower is better. It is defined only for scores that are probabilities. Predicting the overall error rate for every sample gives 0.247 here.

**Calibration, intercept shift.** A model is calibrated when, among samples with predicted risk 0.3, about 30% are errors. A logistic regression has an intercept that sets its average predicted risk. If the error rate of the test group differs from that of the training groups, the intercept is wrong for the test group. REPORT.md gives this as the main reason for the LOFO drop: on kinases the mean predicted risk is 0.28 and the observed error rate 0.56.

**Simpson's paradox.** A pattern in pooled data that differs from the pattern inside the groups. Here: `ligand_iptm` is nearly useless for ranking samples across proteins (pooled AUROC 0.527), yet it picks well among the 5 samples of one pool. REPORT.md calls this "Simpson's-paradox-like". Ranking across proteins and picking within one pool are different problems.

**Geometric mean (geomean).** The N-th root of the product of N values. It is the usual average for ratios such as `Sr`.

**Deposition-group bootstrap.** A bootstrap used in Cohort B that resamples whole groups of related crystal structures, for the same reason as the protein-clustered bootstrap.

## Terms used only in REPORT.md

**αC-helix, αC-in, αC-out.** A helix next to the pocket of a kinase. It can point in or out, which changes the pocket. `EGFR` ligand A binds the αC-out shape.

**Lid (Hsp90).** A flexible segment that covers the pocket of `HSP90AA1`. It can switch position between crystal forms even with the same ligand, which raises the noise floor of that target.

**Clamshell, iGluR LBD.** The ligand-binding domain of an ionotropic glutamate receptor (`GRIA2`, `GRIN1`). It closes around its ligand like a clamshell.

**Glycine site.** The pocket of `GRIN1` into which ligand B (`DK1`) is placed. All 10 predictions of `GRIN1_B` have a steric clash there. REPORT.md reads this as a predicted pocket that is too tight for the ligand; no pocket size was measured, so this is a hypothesis.

**Hinge, loop.** Flexible segments of a protein chain that connect more rigid parts.

**Conditional distribution.** The distribution of structures given the protein and the ligand. A model that ignores the ligand has learned only the distribution given the protein.

**Classifier-free guidance.** A technique of image diffusion models that trades diversity for fidelity with one scale factor. REPORT.md compares `step_scale` to it.

**EDM, Algorithm 18.** The diffusion formulation (Karras et al., 2022) and the sampling algorithm of AlphaFold 3 that Boltz-2's sampler follows. `gamma_0` and `noise_scale` are further settings of that sampler.

**H200.** The NVIDIA GPU model on which the Cohort A predictions were made.

**PLINDER.** A published dataset and method for measuring the overlap of protein-ligand complexes between training and test sets (Durairaj et al., 2024). The study did not run such a check.

**CheckList.** A method for behavioural testing of language models with systematically edited inputs (Ribeiro et al., 2020). The counterfactual suites of Cohort B follow this idea.

**Tie band.** A tolerance below which two distances count as equal in the `nearer_holo` comparison. One upstream result (`REN`) rests on a margin of 0.008 Å and disappears with any tie band of at least 0.01 Å.

**Collinear suppressor.** A feature that is strongly correlated with another feature and gets a coefficient that partly cancels it. REPORT.md describes `local_pocket_plddt` this way in the 4-feature model.

**`r0`, `A/A`, `A/B`, `B/B`.** `r0` is the rank-0 sample. A cell such as `A/B` names the crystal that the ligand-A pick and the ligand-B pick are nearer to.

## Tools and files

**SVG, PNG.** SVG is a text format for vector graphics; the figures are written as SVG by hand in `figures.py`. PNG is a pixel image made from the SVG.

**`rsvg-convert`.** A command-line tool (package `librsvg`) that turns SVG into PNG. It is only needed for the PNG copies of the figures.

**Checksum, SHA-256, manifest.** A checksum is a fixed-length fingerprint of a file: if one byte changes, the checksum changes. SHA-256 is the algorithm used. A manifest is a text file with one checksum per file (`data/MANIFEST.sha256`, `results/MANIFEST.sha256`).

**Upstream.** The two earlier studies whose files this repository builds on: `ml-project2-2` (Cohort A) and `ml-project2` (Cohort B).
