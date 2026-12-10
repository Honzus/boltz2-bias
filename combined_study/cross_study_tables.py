"""Build the five cross-study tables t1..t5: results of Cohort A and Cohort B side by side.

What it does
    This repository combines two upstream studies of Boltz-2, a model that predicts the 3D
    structure of a protein together with a small molecule (the "ligand") bound to it.
      Cohort A   15 proteins, each with three inputs (no ligand, ligand A, ligand B), each
                 predicted 5 times in each of the two sampler settings ("arms") used here:
                 450 predicted samples. The upstream study has six more arms that are not
                 used here.
                 Every sample is compared with the experimental structure of the same input.
      Cohort B   25 proteins ("targets") with many experimental structures each, analysed
                 upstream in four stages. Only its finished summary tables are used here.
    The two cohorts measure different things, so no number is averaged over both cohorts.
    Every row of every table names the cohort it comes from. The tables mostly select, round and
    join numbers that already exist. t2 and t5 also count and average over the Cohort A samples,
    and two statistical tests are computed here (Fisher's exact test in t1, Wilcoxon test in t2).
      t1   Cohort B, one row per tier: how many targets, and the main result of each stage
      t2   Cohort A: the upstream comparison of ways to pick one of 5 samples, plus arm summaries
      t3   one row for each of the 4 proteins that are in both cohorts and for 5 more Cohort B targets
      t4   one row per intervention (a changed setting or input of Boltz-2): before, after, comment
      t5   Cohort B tests with artificially changed ligands, and the Cohort A clash counts
    Several cells are sentences written by hand. Those that contain numbers are collected in
    one block below ("HAND-WRITTEN TEXT THAT CONTAINS NUMBERS") so that they can be checked.

Words used below (see also clash_features.py and warning_evaluation.py)
    crystal structure   the experimentally measured 3D structure; the "right answer".
    pocket              the part of the protein that touches the ligand.
    apo / holo          the protein without a ligand / with a ligand. "A" and "B" are the two
                        ligand-bound inputs of a Cohort A protein (column `state`).
    RMSD                root-mean-square distance between matched atoms, in Angstrom (A).
    rank 0              of the 5 samples of one input, the one Boltz-2 is most confident about.
    k                   the number of samples predicted for one input (k=5 unless stated).
    trunk / sampler     the two parts of Boltz-2. The trunk network reads the input once. The
                        sampler then turns random noise into atom positions, once per sample;
                        this is why the samples of one input differ.
    step_scale          a setting of the sampler: 1.5 is the default (arm scale15), 1.2 (arm
                        scale12) makes the samples of one input differ more.
    oracle              a choice made with knowledge of the right answer; an upper bound only.
    ligand ipTM         the confidence Boltz-2 reports for how protein and ligand sit together (0..1).
    pLDDT               the confidence Boltz-2 reports per residue (amino acid), 0..100.
    PoseBusters clash   protein and ligand atoms that overlap more than real atoms can (clash_features.py).
    unit                Cohort B: one protein chain with its ligand in one crystal structure.
    noise floor (F)     Cohort B: how much the pocket differs between crystal structures that
                        hold the same ligand. This is measurement noise.
    signal (S), S/F     Cohort B: how much the pocket differs between structures with different
                        ligands, and its ratio to the noise floor. Above 1 = real movement.
    tier                Cohort B sorted its targets by S/F into "primary" (clearly above the
                        floor), "secondary" (above, with a caveat) and "control" (not above).
    partial rho (prho)  Cohort B: rank correlation, over the pocket residues of a target, between
                        predicted and experimental movement, after removing what the general
                        flexibility of each residue already explains.
    Sr, Fr              Cohort B: signal of the predictions divided by signal of the crystals
                        (Sr), and the same for the noise floor (Fr). Sr below 1 = the predicted
                        pockets differ less between ligands than the real ones do.
    PC1                 Cohort B: first principal component of the crystal pocket coordinates,
                        i.e. the main direction in which the pocket of a target varies.
                        |r(PC1)| = correlation of predicted and crystal positions along it;
                        var_PC1 = predicted variance along it divided by crystal variance.
    spread/skill        Cohort B: spread of the samples divided by their real error. 1 is ideal;
                        below 1 the samples agree with each other more than they should.
    self floor          Cohort B: how much predictions of the same input differ from each other.
    MSA                 multiple sequence alignment: related protein sequences given to Boltz-2
                        as extra input. "d16" = reduced to 16 sequences, "empty" = none.
    recycles            how many times the trunk is re-run on its own output.
    potentials          optional correction terms in the sampler that push clashing atoms apart.
    decoy / cognate     a ligand taken from another protein / the ligand that really binds.
    H-Prior, H-Ctx-1,   names of hypotheses that the Cohort B study wrote down before testing.
    H-Init-1, H-Inf-1

Reads   data/cohort_a/master_comparison_table.csv, data/cohort_a/cases.csv,
        data/cohort_a/scores/scores_scale15.csv and scores_scale12.csv
        data/cohort_b/tables/  (17 of the stage*.csv tables; see the cohort_b_table calls below)
        the per-sample table made by warning_evaluation.py (bound300_oof_predictions.csv: 300
        ligand-bound samples with clash features and the label `wrong_pocket`; run_all passes it in)
Writes  results/tables/t1_benchmark_grounding_and_controls.csv
        results/tables/t2_matched_triple_master_and_sde.csv
        results/tables/t3_bridge_targets_reconciliation.csv
        results/tables/t4_causal_trunk_and_oracle_wall.csv
        results/tables/t5_counterfactuals_and_physics_duality.csv

Run     make tables
        = python -m combined_study.run_all --only tables
        (needs the step `evaluate` first; this module has no command line of its own,
        run_all calls the five build_t* functions)
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, wilcoxon

from combined_study.clash_features import BOUND_STATES, SEVERE_CLASH_OVERLAP_A
from combined_study.config import BRIDGE_TARGETS, MECHANISTIC_EXEMPLARS, StudyPaths
from combined_study.loading import ARMS, cohort_b_table, load_scores


# --- Output files ---------------------------------------------------------------------------------

# The file names are kept from the first version of the study, because REPORT.md cites them.
T1_CSV = "t1_benchmark_grounding_and_controls.csv"
T2_CSV = "t2_matched_triple_master_and_sde.csv"
T3_CSV = "t3_bridge_targets_reconciliation.csv"
T4_CSV = "t4_causal_trunk_and_oracle_wall.csv"
T5_CSV = "t5_counterfactuals_and_physics_duality.csv"

# --- Small constants ------------------------------------------------------------------------------

# Cohort B tier -> the name of the same group in stage1_verdicts.csv (column `final_class`).
STAGE1_CLASS_OF_TIER: Dict[str, str] = {
    "primary": "clear pass",
    "secondary": "pass, flagged",
    "control": "not above floor",
}

# Names of the ways to pick one of the 5 samples of an input, as written in column `selector` of
# the upstream table master_comparison_table.csv and therefore of t2.
SELECTOR_RANK0 = "Highest Boltz confidence (rank 0)"
SELECTOR_IPTM = "Highest ligand ipTM (bound only)"
SELECTOR_ML_RISK = "Lowest held-out ML risk (bound only)"
SELECTOR_ORACLE = "Best of 5 by crystal error (oracle)"

# Number of proteins in Cohort A; the denominator of "12/15 proteins" in t2.
N_COHORT_A_PROTEINS = 15
# The three inputs of every Cohort A protein: no ligand, ligand A, ligand B.
INPUT_STATES: Tuple[str, ...] = ("apo", "A", "B")
# Short arm names used inside t3 column names: (short name, arm).
ARM_COLUMN_TAGS: Tuple[Tuple[str, str], ...] = (("s15", "scale15"), ("s12", "scale12"))

# t4: an apo (no-ligand) prediction counts as "close to the ligand-bound crystals" when its
# distance along PC1 is below this many standard deviations of the crystal structures.
APO_NEAR_CRYSTAL_MAX_SD = 0.30

# t5: two cut-offs (called tau) of the ligand-ipTM filter "reject a prediction whose ligand
# ipTM is below tau". 0.98 is the cut-off the upstream study selected from its sweep.
IPTM_GATE_LOOSE = 0.80
IPTM_GATE_SELECTED = 0.98


# ==================================================================================================
# HAND-WRITTEN TEXT THAT CONTAINS NUMBERS
# --------------------------------------------------------------------------------------------------
# Each text below is copied into a table cell. A part in curly brackets, such as {sr_max:.2f},
# is filled in by the code from an input table (the comment above the text says by which
# function). Every other number in these texts was typed by hand: the code does not compute it.
# The comment above a text says where each hand-typed number can be looked up, so that a checker
# can compare them with the data.
#
# Short names used in these comments:
#   B:<name>   data/cohort_b/tables/<name>.csv
#   A:scores   data/cohort_a/scores/scores_scale15.csv and scores_scale12.csv
#   A:cases    data/cohort_a/cases.csv
#   A:master   data/cohort_a/master_comparison_table.csv
#   oof        results/tables/bound300_oof_predictions.csv (made by warning_evaluation.py)
#   upstream   a statement from a report of the upstream study; the number is not in data/
#
# Every text is one long line on purpose: it can be searched for as a whole. A reworded text
# changes the bytes of its table. That needs a deliberate update of results/MANIFEST.sha256
# (docs/PIPELINE.md, step 8) and of the claims in claims.yaml that quote the text.
# ==================================================================================================

# --- t3, column `reconciliation_note`: the 4 proteins that are in both cohorts (key = Cohort A name)
# The {...} parts of the t3 notes are filled in by `t3_note_numbers`.
T3_BRIDGE_NOTES: Dict[str, str] = {
    # 0.28x, "of the 6 decoy targets": B:stage4_phase3_decoys ratio_decoy_to_cognate_ah (GRIA2; 6 rows).
    # 0.66->1.00: B:stage4_mitigation_m3_multimsa var_ratio_pc1 (GRIA2), msa_full_k5 -> pool_best_iptm_k15.
    #   The pool puts the samples of three MSA depths together (full, d64, d16).
    # Filled in: B:stage4_phase2_arms var_ratio_pc1 (GRIA2, ablation_2c_msa, arm msa_d16), the d16 arm alone.
    # "s9": a section of the upstream stage4_failure_report.md.
    "GRIA2": "Consistent across cohorts: tracks crystal PC1, lowest decoy/cognate pocket-shift ratio of the 6 decoy targets (0.28x), and passes A/B switching in both step scales. The multi-MSA pool (full+d64+d16) var_PC1 gain (0.66->1.00; d16 alone {gria2_var_d16:.2f}) is exploratory and within upstream run-to-run drift (stage4_failure_report.md s9).",
    # prho=0.279: B:stage3_q2_per_residue prho_pred (MK14, atoms=all, variant=ident_matched).
    # 0.711, 1.34: B:stage4_subspace_pca abs_pearson_pc1, var_ratio_pc1 (MK14, atom_kind=ca).
    # 0.66 A, 2/5: A:scores own_pocket_rmsd, wrong_pocket (MAPK14, state A, arm scale15).
    "MAPK14": "Clears the Stage 3 target verdict (prho=0.279, |r(PC1)|=0.711, var_PC1=1.34) yet rank 0 lands on B for both ligands on the matched triple; the A pocket is sampled (0.66 A) in 2/5 scale15 draws and not selected. Single input; descriptive.",
    # 0.53 A: A:cases apo_B_A (EGFR). 3.73 A: A:cases A_B_A (EGFR).
    # 0/5: A:scores wrong_pocket (EGFR, state A, both arms).
    "EGFR": "apo and B crystals are 0.53 A apart, so B accuracy is also apo-likeness; the shifted A state (3.73 A) is 0/5 at both step scales. Secondary tier in Cohort B (crystal-form confound).",
    # 2 residues >1 A: B:stage1_verdicts n_moved_1p0 (HSP90A). 3.35 A: A:cases A_B_A (HSP90AA1).
    # "all 10 B draws": A:scores nearer_holo (HSP90AA1, state B, both arms).
    # pLDDT 97.6, ipTM 0.995: oof, mean of local_pocket_plddt and of ligand_iptm over those 10 samples.
    "HSP90AA1": "Control tier in Stage 1 because same-ligand lid switching across crystal forms inflates the floor (2 residues >1 A); on the 3.35 A matched triple all 10 B draws sit on the A pocket with no steric clash (pLDDT 97.6, ipTM 0.995). One input.",
}

# --- t3, column `reconciliation_note`: the 5 further Cohort B targets (key = Cohort B name)
T3_EXEMPLAR_NOTES: Dict[str, str] = {
    # 0.91-0.96: B:stage4_subspace_pca abs_pearson_pc1 (BACE1, atom_kind=ca: 0.91) and
    #   B:stage4_phase2_arms abs_pearson_pc1 (BACE1, msa_full: 0.96; the other BACE1 arms are 0.95-0.98).
    # Filled in: the largest Sr_matched of BACE1 over the arms of B:stage4_phase2_arms in the
    #   experiments T3_BACE1_SR_ABLATIONS (MSA depths; potentials and recycles 1-10) and the row
    #   pool_oracle_k15 of B:stage4_mitigation_m3_multimsa (the k=15 oracle).
    # 2.12x: B:stage4_phase3_decoys ratio_decoy_to_cognate_ah (BACE1). "seed 0", "H-Prior": upstream.
    "BACE1": "Pose accurate (|r(PC1)|=0.91-0.96) with amplitude shrinkage Sr<={bace1_sr_max:.2f} across MSA depths, recycles 1-10 and a k=15 oracle; decoy shift 2.12x. One target, seed 0; H-Prior was falsified upstream on this target, so the shrinkage is a stable observation, not a localized mechanism.",
    # 3/24->12/24: B:stage4_phase2_arms pose_success_rate x n_scored (INHA, ablation_2a_context,
    #   monomer_matched -> context_restored). ~0.01x: var_ratio_pc1 of the same two rows.
    # 7/10->2/10: B:stage4_phase3_push ejected (targets INHA_bare -> INHA_with_NAD). "H-Ctx-1": upstream.
    "INHA": "+NAD raises pose success 3/24->12/24 and lowers steric ejection 7/10->2/10 while backbone var_PC1 stays ~0.01x. Upstream pre-registered test H-Ctx-1 was NOT confirmed (misplacement criterion missed); exploratory.",
    # "0 false positives": B:stage3_q2_verdicts pass_ident_matched (PKM2) is False.
    # e3rd=0.03 A: B:stage4_mitigation_m3_multimsa excess_3rd (PKM2, pool_best_iptm_k15).
    # 141.5x: B:stage4_phase2_arms var_ratio_pc1 (PKM2, ablation_2c_msa, msa_empty).
    # "1 crystal residue moved >=1 A": B:stage1_verdicts n_moved_1p0 (PKM2). "2026-12-06 rerun": upstream.
    "PKM2": "Rigid negative control: 0 Boltz-2 false positives, stays null under d64/d16 multi-MSA (e3rd=0.03 A), large off-axis variance at msa_empty (141.5x). Note: after the upstream 2026-12-06 rerun PKM2 has 1 crystal residue moved >=1 A, not 0.",
    # "0 crystal moved residues": B:stage1_verdicts n_moved_1p0 (TP53).
    # "0 false positives": B:stage3_q2_verdicts pass_ident_matched (TP53) is False.
    # 0/18: B:stage4_phase3_null n_violations / n_edits (TP53).
    "TP53": "Rigid negative control: 0 crystal moved residues, 0 Boltz-2 false positives, 0/18 bioisostere null-edit violations.",
    # 3.05 A, "of 11", 2.0 A: B:stage4_mitigation_m1_stability holo_self_floor (PPARG), number of rows, threshold_A.
    # -5.89 A: B:stage4_mitigation_m1_stability med_delta_toward_xtal (PPARG).
    # 0/15, 9.10 A: B:stage4_phase3_null n_violations / n_edits, med_f_sample_p95 (PPARG).
    "PPARG": "Stochastic-instability false alarm: holo_self_floor=3.05 A (the only target of 11 above a 2.0 A cut-off chosen on the same panel), dPkt->xtal=-5.89 A, 0/15 null-edit violations against a 9.10 A self-noise ceiling.",
}
# The two experiments of B:stage4_phase2_arms (column `ablation`) that the BACE1 note of t3 covers.
T3_BACE1_SR_ABLATIONS: Tuple[str, ...] = ("ablation_2c_msa", "ablation_2d_inference")

# --- t4, row "Reverse-SDE Sampler" (Cohort A: step_scale 1.5 -> 1.2)
# 15: number of Cohort A proteins (rows of A:cases).
T4_SAMPLER_COHORT = "Cohort_A (15 triples)"
T4_SAMPLER_SCOPE = "All 15 moving targets"
# +38%: t2 arm_mean_peer_pocket_rmsd_A, scale12 divided by scale15, minus 1 (1.339 / 0.971).
T4_SAMPLER_SPREAD_CHANGE = "+38%"
# 20/30, 5/15: A:master bound_accurate_of_30, both_own_of_15 (oracle rows; 5/15 is arm scale12).
# 9/30: A:scores, inputs (protein x ligand) whose 5 samples all have wrong_pocket = 1 in both arms.
T4_SAMPLER_ORACLE_CEILING = "20/30 bound, 5/15 both_own, 9/30 inputs 0/5 in both arms"
# 12/15: t2 arm_proteins_higher_spread_12vs15. p=0.10 (Holm-adjusted): upstream.
# 0/5: see 9/30 above. "Seed 0 only." describes the two arms used here (the upstream study later
#   added seed 1); it is not a number from data/.
T4_SAMPLER_VERDICT = "Spread increases (12/15 proteins; Holm-adjusted p=0.10 upstream); accuracy unchanged; 0/5 inputs persist. Seed 0 only."

# --- t4, row "Prior / Conditioning" (Cohort B: predictions without and with the ligand)
# 8 primaries, 3 controls: B:stage4_phase2b_q1 tier.
T4_PRIOR_SCOPE = "8 primaries (+3 controls)"
# /8: primary rows of B:stage4_phase2b_q1. 0.09-0.29: range of apo_ensemble_to_xtal_pc1_z over the
# primary rows that are below APO_NEAR_CRYSTAL_MAX_SD. {n_close} is filled in by the code.
T4_PRIOR_BASELINE_TEMPLATE = "{n_close}/8 primaries have apo PC1 centroid within 0.09-0.29 SD of crystal holo mean"
# 6.4x, 3.5x, 2.1x: B:stage4_phase2b_q1 apo_self_floor / holo_self_floor (DOT1L, GRIA2, ABL1).
# -5.88 A: B:stage4_phase2b_q1 med_delta_toward_xtal (PPARG). {max_ratio} is filled in by the code.
T4_PRIOR_INTERVENED_TEMPLATE = "Ligand quenches spread up to {max_ratio:.1f}x (DOT1L 6.4x, GRIA2 3.5x, ABL1 2.1x); PPARG holo worsens pocket by -5.88 A"
# 2.96 A, 0.17 SD: B:stage4_phase2b_q1 apo_holo_rmsd, apo_ensemble_to_xtal_pc1_z (MK14). "H-Init-1": upstream.
T4_PRIOR_ORACLE_CEILING = "EXPLORATORY: upstream H-Init-1 NOT confirmed; the SD figures are 1-D crystal PC1 only (MK14 is 2.96 A away yet 0.17 SD)"
# 6/8: primary rows of B:stage4_phase2b_q1 with apo_ensemble_to_xtal_pc1_z below APO_NEAR_CRYSTAL_MAX_SD.
# 0.94-6.4x: range of apo_self_floor / holo_self_floor over the 8 primary rows (0.94 is INHA).
T4_PRIOR_VERDICT = "Apo and holo ensembles overlap on PC1 for 6/8 primaries; spread ratio apo/holo ranges 0.94-6.4x across the 8 (INHA reversed). Hypothesis, not a localized mechanism."

# --- t4, rows "Trunk Context Input" (Cohort B: a missing partner molecule is added to the input)
# One entry per target, in table order. `added` is the partner molecule that was added back.
# The {...} parts are filled in by `context_rows`.
T4_CONTEXT_TEXT: Dict[str, Dict[str, str]] = {
    "INHA": {
        "added": "+NAD",
        # Filled in: B:stage4_mitigation_m2_selection Sr_matched and var_ratio_pc1 (INHA, oracle_best_k5):
        #   the best of the 5 samples, picked with the crystal structure. (The +NAD arm itself is in
        #   the `intervened_metric` cell of the same row.)
        "oracle_ceiling": "INHA k=5 oracle stays Sr={inha_oracle_sr:.2f}, var_PC1={inha_oracle_var_pc1:.2f}",
        # 3/24->12/24: B:stage4_phase2_arms pose_success_rate x n_scored (monomer_matched -> context_restored).
        # ~0.01: var_ratio_pc1 of the same two rows. "H-Ctx-1": upstream.
        "ml_verdict": "EXPLORATORY (H-Ctx-1 NOT confirmed upstream): pose 3/24->12/24 on INHA while var_PC1 stays ~0.01",
    },
    "IDH1": {
        "added": "+NDP+homodimer",
        # n=24: B:stage4_phase2_arms n_scored. "seed 0": upstream.
        "oracle_ceiling": "Single target, seed 0, n=24 units",
        # 21/24->12/24: B:stage4_phase2_arms frac_misplaced_4A x n_scored (monomer_matched -> context_restored).
        "ml_verdict": "EXPLORATORY (H-Ctx-1 NOT confirmed): misplacement 21/24->12/24 after symmetry-matching fix",
    },
    "AKR1B1": {
        "added": "+NDP",
        # n=24: B:stage4_phase2_arms n_scored. "seed 0": upstream.
        "oracle_ceiling": "Single target, seed 0, n=24 units",
        "ml_verdict": "Control target: small pose gain, no change in Sr",
    },
}

# --- t4, rows "Trunk Evolutionary Prior (MSA)", column `ml_verdict` (one entry per target, in table order)
# The {...} parts are filled in by `msa_rows`, with the numbers of the target of that row.
T4_MSA_VERDICTS: Dict[str, str] = {
    # Filled in: the smallest and the largest Sr_matched of BACE1 over the four arms of
    #   ablation_2c_msa in B:stage4_phase2_arms (msa_full, msa_d64, msa_d16, msa_empty) and the row
    #   pool_oracle_k15 of B:stage4_mitigation_m3_multimsa. "H-Prior FALSIFIED": upstream.
    "BACE1": "H-Prior FALSIFIED upstream on this target: Sr flat ({sr_min:.2f}-{sr_max:.2f}) from full MSA to empty MSA and k=15 oracle",
    # 0.66->1.00, 0.69->0.91: B:stage4_mitigation_m3_multimsa var_ratio_pc1, abs_pearson_pc1 (GRIA2),
    #   msa_full_k5 -> pool_best_iptm_k15.
    # 0.75 vs 0.61: B:stage4_phase2_arms Sr_matched (GRIA2), arm holo_k5 vs arm msa_full.
    "GRIA2": "EXPLORATORY: d16 / multi-MSA pool raises var_PC1 0.66->1.00 and |r| 0.69->0.91, but the effect is within upstream run-to-run drift (holo_k5 vs msa_full Sr 0.75 vs 0.61)",
    # Filled in: B:stage4_mitigation_m3_multimsa spread_skill_ratio (DOT1L), msa_full_k5 -> pool_best_iptm_k15.
    #   The second value is also printed in the `intervened_metric` cell of the same row ("s/s=").
    "DOT1L": "Multi-MSA best_iptm raises spread/skill ({spread_skill_full:.2f}->{spread_skill_pool:.2f}); d16 alone drifts off-axis",
    # e3rd=0.03 A: B:stage4_mitigation_m3_multimsa excess_3rd (PKM2, pool_best_iptm_k15).
    # 141.5x: B:stage4_phase2_arms var_ratio_pc1 (PKM2, ablation_2c_msa, msa_empty).
    "PKM2": "Rigid control stays null under d64/d16 (e3rd=0.03 A); msa_empty produces large off-axis variance (141.5x)",
}

# --- t4, row "Trunk Recycling & Steering Potentials"
# +0.04: B:stage4_phase2_arms Sr_matched (BACE1, ablation_2d_inference), pot_off_r3 minus pot_on_r3.
# -33%: B:stage4_phase2_arms var_ratio_total (PPARG, ablation_2d_inference), pot_off_r3 / pot_on_r3 - 1.
# "H-Inf-1 triggered": upstream.
T4_INFERENCE_ORACLE_CEILING = "Protocol bridge: pot_off changes BACE1 Sr by +0.04 (one target); H-Inf-1 triggered on PPARG (var_ratio_total -33%)"

# --- t5, rows "Suite_3A_Steric_Push"
# ">4 A": the upstream definition of an ejected ligand (B:stage4_phase3_push ejected).
# 6-10: number of rows per target in B:stage4_phase3_push.
T5_PUSH_INTERPRETATION = "Monotonic step-vs-pocket response, damped amplitude; with potentials ON the ligand is displaced >4 A in a fraction of ladders (n per target is 6-10)"

# --- t5, row "Suite_3B_Bioisostere_Null_Edits"
# 7: number of rows (targets) in B:stage4_phase3_null.
T5_NULL_SCOPE = "All 7 targets (incl. PPARG)"
# 0/18, 2/18: B:stage4_phase3_null n_violations / n_edits (TP53, PKM2).
T5_NULL_NAMED_TARGETS = "TP53=0/18, PKM2=2/18"
# 0/15, 9.10 A: B:stage4_phase3_null n_violations / n_edits, med_f_sample_p95 (PPARG).
T5_NULL_INTERPRETATION = "Low violation rate overall; PPARG shows 0/15 against its own 9.10 A self-noise ceiling, consistent with stochastic instability rather than chemical oversensitivity"

# --- t5, rows "Suite_3C_CrossTarget_Decoys"
# The target with the lowest B:stage4_phase3_decoys ratio_decoy_to_cognate_ah. It gets its own text.
T5_DECOY_LOWEST_RATIO_TARGET = "GRIA2"
# n=10: B:stage4_phase3_decoys n_decoys.
T5_DECOY_INTERPRETATION_LOWEST = "Lowest decoy/cognate shift ratio (n=10 decoys)"
T5_DECOY_INTERPRETATION_OTHER = "ipTM separates decoys (n=10) while the pocket shift for decoys is comparable to cognates"

# --- t5, row "Phase4_M1a_ipTM_Decoy_Gate"
# 136: B:stage4_mitigation_m1_gate_sweep n_cognate + n_decoy for scope primary_4 (96 + 40).
T5_IPTM_GATE_N_CASES = 136
# tau=0.98: IPTM_GATE_SELECTED. 136: as above.
T5_IPTM_GATE_INTERPRETATION = "IN-SAMPLE: tau=0.98 selected from this sweep on the same 136 complexes it is scored on; no held-out targets were run upstream"

# --- t5, row "Phase4_M1b_SelfFloor_Stability_Gate"
# 11, 2.0 A: number of rows and threshold_A in B:stage4_mitigation_m1_stability.
T5_STABILITY_SCOPE = "All 11 panel targets (threshold > 2.0 A)"
# 1 of 11: B:stage4_mitigation_m1_stability flagged_unstable.
# 0.16-1.13 A: range of holo_self_floor over the 10 rows that are not flagged.
T5_STABILITY_SECONDARY = "1 of 11 targets flagged (PPARG); 10 others at 0.16-1.13 A; threshold chosen on this same panel, one positive, no held-out set"
# n=1: the one flagged row.
T5_STABILITY_INTERPRETATION = "Self-consistency flags the one unstable target in the panel; precision/recall are not estimable from n=1"

# --- t5, row "CohortA_PoseBusters_Clash_Audit"
# 300: rows of oof (15 proteins x 2 ligands x 2 arms x 5 samples).
T5_CLASH_AUDIT_N_SAMPLES = 300
T5_CLASH_AUDIT_SCOPE = "All 300 bound draws (highlight: GRIN1_B, CDK2_A)"
# 10/10: oof posebusters_clash_flag (GRIN1, state B, both arms). The {...} parts are filled in by the code.
T5_CLASH_AUDIT_GRIN1_TEMPLATE = "GRIN1_B: 10/10 PB clashes (min dist {min_distance:.2f} A, max ov {max_overlap:.2f} A) at ipTM={iptm_min:.3f}-{iptm_max:.3f}"
# >=0.25 A: SEVERE_CLASH_OVERLAP_A in clash_features.py.
# 2 inputs, 9 draws, 1 draw: oof severe_clash_flag = 1, counted per protein and ligand.
T5_CLASH_AUDIT_INTERPRETATION = "Severe overlaps (>=0.25 A) occur in 2 inputs (GRIN1_B: 9 draws, CDK2_A: 1 draw); threshold chosen in-sample; all are pocket errors"

# ==================================================================================================
# End of the hand-written text block.
# ==================================================================================================


# --- Picking rows out of a table ------------------------------------------------------------------


def first_row(table: pd.DataFrame, **wanted: object) -> pd.Series:
    """Return the first row of `table` in which every named column has the given value.

    first_row(arms, target="BACE1", arm="msa_full") is the same as
    arms[(arms["target"] == "BACE1") & (arms["arm"] == "msa_full")].iloc[0].
    """
    keep = pd.Series(True, index=table.index)
    for column, value in wanted.items():
        keep &= table[column] == value
    return table[keep].iloc[0]


def partial_rho_of_tier(per_tier: pd.DataFrame, tier: str, atoms: str) -> pd.Series:
    """Row of stage3_q2_per_tier.csv with the mean partial rho of the Boltz-2 predictions in one tier.

    `atoms` is "all" (every pocket atom) or "xtal_observed" (only atoms that are present in the
    crystal structures; crystal structures can lack atoms that could not be measured).
    """
    return first_row(per_tier, atoms=atoms, tier=tier, kind="level", metric="prho", score="pred")


def partial_rho_minus_plddt_of_tier(per_tier: pd.DataFrame, tier: str, atoms: str) -> pd.Series:
    """Row of stage3_q2_per_tier.csv with partial rho of the predictions minus partial rho of pLDDT.

    A positive mean says the predicted movement ranks the residues better than the confidence does.
    """
    return first_row(
        per_tier, atoms=atoms, tier=tier, kind="difference", metric="prho", score="pred", reference="plddt"
    )


def amplitude_ratio_of_tier(amplitude: pd.DataFrame, tier: str, arm: str, kind: str, crystal_pairs: str) -> pd.Series:
    """Row of stage4_audit_per_tier.csv with the Sr or Fr ratio of one tier.

    `kind` and `arm` go together: "Sr" with "S_matched" (signal, measured on the same pairs of
    units in the predictions and in the crystals) or "Fr" with "F_ident" (noise floor).
    `crystal_pairs` is "any" or "same_sg" (only pairs of crystals in which the molecules are
    packed in the same way, the same "space group").
    """
    return first_row(amplitude, tier=tier, arm=arm, kind=kind, sg=crystal_pairs)


def ablation_arm(arms: pd.DataFrame, ablation: str, arm: str, target: str) -> pd.Series:
    """Row of stage4_phase2_arms.csv: one target under one changed setting (`arm`) of one experiment."""
    return first_row(arms, ablation=ablation, arm=arm, target=target)


def strategy_result(table: pd.DataFrame, target: str, strategy: str) -> pd.Series:
    """Row of a stage4_mitigation_m2/m3 table: one target under one way of picking or pooling samples."""
    return first_row(table, target=target, strategy=strategy)


def rank0_sample(samples: pd.DataFrame) -> pd.Series:
    """Of the samples of one input, the row with rank 0 (the one Boltz-2 is most confident about)."""
    return samples.sort_values("rank").iloc[0]


def rounded_or_nan(by_target: pd.DataFrame, target: str, column: str) -> float:
    """Value of `column` for `target`, rounded to 3 decimals; NaN if the table has no row for the target."""
    if target not in by_target.index:
        return np.nan
    return round(float(by_target.loc[target, column]), 3)


# --- t1: Cohort B per tier ------------------------------------------------------------------------


def fisher_p_primary_vs_control(target_verdicts: pd.DataFrame) -> float:
    """p-value of the question "do more primary than control targets pass the Stage 3 check?".

    Fisher's exact test compares two pass/fail counts; one-sided ("greater" = primary passes more often).
    """
    primary = target_verdicts[target_verdicts["tier"] == "primary"]
    control = target_verdicts[target_verdicts["tier"] == "control"]
    primary_pass = int(primary["pass_ident_matched"].sum())
    control_pass = int(control["pass_ident_matched"].sum())
    _, p_value = fisher_exact(
        [[primary_pass, len(primary) - primary_pass], [control_pass, len(control) - control_pass]],
        alternative="greater",
    )
    return p_value


def stage1_crystal_columns(stage1_of_tier: pd.DataFrame) -> Dict[str, object]:
    """t1 columns from Stage 1 (crystal structures only): size of the tier and its signal-to-floor ratio."""
    return {
        "n_targets": int(len(stage1_of_tier)),
        "n_units": int(stage1_of_tier["n_units"].sum()),
        "n_pdb_entries": int(stage1_of_tier["n_entries"].sum()),
        "xtal_sf_median": round(float(stage1_of_tier["sf"].median()), 3),
        # Targets that still pass when only crystals with the same packing ("form") are compared.
        "xtal_same_form_pass": int((stage1_of_tier["same_form_rule"] == "pass").sum()),
    }


def stage2_flexibility_columns(stage2: pd.DataFrame, tier: str) -> Dict[str, object]:
    """t1 columns from Stage 2: the flexibility predictor Flexpert-3D, tested on the primary tier only.

    H1 is its rank correlation with the residues that move; H2 is that correlation minus the one of
    B-factors (a per-atom blur value that every crystal structure reports). Other tiers get NaN.
    """
    flexpert = first_row(stage2, hyp="H1", frame="core")
    flexpert_minus_bfactor = first_row(stage2, hyp="H2", frame="core")
    return {
        "stage2_flexpert3d_rho": round(float(flexpert["mean_exact"]), 3) if tier == "primary" else np.nan,
        "stage2_flexpert_minus_bfac": round(float(flexpert_minus_bfactor["mean_exact"]), 3) if tier == "primary" else np.nan,
    }


def stage3_pass_columns(target_verdicts: pd.DataFrame, tier: str, fisher_p: float) -> Dict[str, object]:
    """t1 columns from Stage 3: how many targets of the tier pass the upstream check of the Boltz-2 predictions."""
    verdicts_of_tier = target_verdicts[target_verdicts["tier"] == tier]
    return {
        "boltz2_target_pass": int(verdicts_of_tier["pass_ident_matched"].sum()),
        "boltz2_target_pass_rate": round(float(verdicts_of_tier["pass_ident_matched"].mean()), 3),
        "fisher_primary_vs_control_p": round(float(fisher_p), 4) if tier in ("primary", "control") else np.nan,
    }


def stage3_partial_rho_columns(per_tier: pd.DataFrame, tier: str) -> Dict[str, object]:
    """t1 columns from Stage 3: partial rho of the tier, alone and minus pLDDT, for two choices of atoms."""
    rho_all = partial_rho_of_tier(per_tier, tier, "all")
    rho_observed = partial_rho_of_tier(per_tier, tier, "xtal_observed")
    rho_minus_plddt_all = partial_rho_minus_plddt_of_tier(per_tier, tier, "all")
    rho_minus_plddt_observed = partial_rho_minus_plddt_of_tier(per_tier, tier, "xtal_observed")
    return {
        "boltz2_prho_atoms_all": round(float(rho_all["mean"]), 3),
        "boltz2_prho_atoms_all_p": round(float(rho_all["p"]), 4),
        "boltz2_prho_minus_plddt_all": round(float(rho_minus_plddt_all["mean"]), 3),
        "boltz2_prho_minus_plddt_all_p": round(float(rho_minus_plddt_all["p"]), 4),
        "boltz2_prho_xtal_obs": round(float(rho_observed["mean"]), 3),
        "boltz2_prho_minus_plddt_obs": round(float(rho_minus_plddt_observed["mean"]), 3),
        "boltz2_prho_minus_plddt_obs_p": round(float(rho_minus_plddt_observed["p"]), 4),
    }


def stage4_amplitude_columns(amplitude: pd.DataFrame, tier: str) -> Dict[str, object]:
    """t1 columns from Stage 4: the ratios Sr and Fr of the tier (geometric mean over its targets)."""
    signal_ratio = amplitude_ratio_of_tier(amplitude, tier, "S_matched", "Sr", "any")
    signal_ratio_same_packing = amplitude_ratio_of_tier(amplitude, tier, "S_matched", "Sr", "same_sg")
    floor_ratio = amplitude_ratio_of_tier(amplitude, tier, "F_ident", "Fr", "any")
    return {
        "stage4_pairmatched_Sr_geomean": round(float(signal_ratio["ratio_geomean"]), 3),
        "stage4_pairmatched_Sr_same_sg": round(float(signal_ratio_same_packing["ratio_geomean"]), 3),
        "stage4_pairmatched_Fr_geomean": round(float(floor_ratio["ratio_geomean"]), 3),
        "stage4_Sr_compressed_p": round(float(signal_ratio["p_below_1"]), 4),
    }


def build_t1_benchmark_grounding(paths: StudyPaths) -> pd.DataFrame:
    """Write t1: one row per Cohort B tier with the main number of each of the four upstream stages.

    Reads stage1_verdicts, stage2_primary, stage3_q2_verdicts, stage3_q2_per_tier, stage4_audit_per_tier.
    """
    stage1 = cohort_b_table(paths, "stage1_verdicts.csv")
    stage2 = cohort_b_table(paths, "stage2_primary.csv")
    target_verdicts = cohort_b_table(paths, "stage3_q2_verdicts.csv")
    per_tier = cohort_b_table(paths, "stage3_q2_per_tier.csv")
    amplitude = cohort_b_table(paths, "stage4_audit_per_tier.csv")

    target_verdicts = target_verdicts[target_verdicts["atoms"] == "all"]
    fisher_p = fisher_p_primary_vs_control(target_verdicts)

    rows: List[Dict[str, object]] = []
    for tier, stage1_class in STAGE1_CLASS_OF_TIER.items():
        row: Dict[str, object] = {"cohort": "Cohort_B_PDB_Ensembles", "tier": tier}
        row.update(stage1_crystal_columns(stage1[stage1["final_class"] == stage1_class]))
        row.update(stage2_flexibility_columns(stage2, tier))
        row.update(stage3_pass_columns(target_verdicts, tier, fisher_p))
        row.update(stage3_partial_rho_columns(per_tier, tier))
        row.update(stage4_amplitude_columns(amplitude, tier))
        rows.append(row)

    table = pd.DataFrame(rows)
    table.to_csv(paths.tables_dir / T1_CSV, index=False)
    return table


# --- t2: Cohort A selectors and arm summaries -----------------------------------------------------


def count_pool_misses(bound_scores: pd.DataFrame) -> Tuple[int, int]:
    """Count two kinds of failure over the pools (5 samples of one ligand-bound input) of one arm.

    Returns (pools in which none of the 5 samples has the right pocket,
             pools in which rank 0 has the wrong pocket although another sample has the right one).
    """
    n_no_sample_right = 0
    n_rank0_wrong_other_right = 0
    for _, pool in bound_scores.groupby(["protein", "state"]):
        pool_by_rank = pool.sort_values("rank")
        n_right = int((pool_by_rank["wrong_pocket"] == 0).sum())
        if n_right == 0:
            n_no_sample_right += 1
        elif int(pool_by_rank.iloc[0]["wrong_pocket"]) == 1:
            n_rank0_wrong_other_right += 1
    return n_no_sample_right, n_rank0_wrong_other_right


def build_t2_matched_triple_master(
    paths: StudyPaths,
    oof_df: pd.DataFrame,
) -> pd.DataFrame:
    """Write t2: the Cohort A selector comparison from upstream, plus summary columns for each arm.

    A selector is a rule that picks one of the 5 samples of an input. The added `arm_*` columns
    have the same value in every row of an arm: sample spread, error rate, clash counts, misses.
    `oof_df` is the per-sample table of warning_evaluation.py (300 ligand-bound samples).
    """
    master = pd.read_csv(paths.require(paths.cohort_a_dir / "master_comparison_table.csv"))
    all_scores = load_scores(paths)

    # Spread = how far the pocket of a sample is from the pockets of the other 4 samples of its
    # pool, averaged per protein. The Wilcoxon signed-rank test asks whether the 15 per-protein
    # values differ between the two arms (a paired test that does not assume normal data).
    spread_by_protein = oof_df.groupby(["arm", "protein"])["peer_pocket_rmsd_median"].mean().unstack(0)
    _, wilcoxon_p = wilcoxon(spread_by_protein["scale12"], spread_by_protein["scale15"])
    n_proteins_more_spread = int((spread_by_protein["scale12"] > spread_by_protein["scale15"]).sum())

    arm_columns: Dict[str, Dict[str, object]] = {}
    for arm in ARMS:
        bound_samples = oof_df[oof_df["arm"] == arm]
        bound_scores = all_scores[(all_scores["arm"] == arm) & (all_scores["state"].isin(list(BOUND_STATES)))]
        n_no_sample_right, n_rank0_wrong_other_right = count_pool_misses(bound_scores)
        arm_columns[arm] = {
            "arm_mean_peer_pocket_rmsd_A": round(float(spread_by_protein[arm].mean()), 3),
            "arm_spread_wilcoxon_p_12vs15": round(float(wilcoxon_p), 4),
            "arm_proteins_higher_spread_12vs15": f"{n_proteins_more_spread}/{N_COHORT_A_PROTEINS}",
            "arm_raw_bound_error_pct": round(100.0 * float(bound_samples["wrong_pocket"].mean()), 1),
            "arm_posebusters_clashes_of_150": int(bound_samples["posebusters_clash_flag"].sum()),
            "arm_severe_clashes_of_150": int(bound_samples["severe_clash_flag"].sum()),
            "arm_bound_0of5_sampling_misses": n_no_sample_right,
            "arm_bound_selection_misses_vs_r0": n_rank0_wrong_other_right,
        }

    table = master.copy()
    table.insert(0, "cohort", "Cohort_A_Matched_Triples")
    for column in next(iter(arm_columns.values())).keys():
        table[column] = table["setting"].map(lambda arm: arm_columns[str(arm)][column])

    table.to_csv(paths.tables_dir / T2_CSV, index=False)
    return table


# --- t3: the proteins that are in both cohorts ----------------------------------------------------


def load_cohort_b_by_target(paths: StudyPaths) -> Dict[str, pd.DataFrame]:
    """Read the seven Cohort B tables behind the t3 columns, each with one row per target (index = target name)."""
    target_verdicts = cohort_b_table(paths, "stage3_q2_verdicts.csv")
    per_residue = cohort_b_table(paths, "stage3_q2_per_residue.csv")
    pca = cohort_b_table(paths, "stage4_subspace_pca.csv")
    return {
        "stage1": cohort_b_table(paths, "stage1_verdicts.csv").set_index("target"),
        "target_verdicts": target_verdicts[target_verdicts["atoms"] == "all"].set_index("target"),
        "per_residue": per_residue[
            (per_residue["atoms"] == "all") & (per_residue["variant"] == "ident_matched")
        ].set_index("target"),
        # atom_kind "ca": the principal components were computed on one atom per residue (C-alpha).
        "pca": pca[pca["atom_kind"] == "ca"].set_index("target"),
        "calibration": cohort_b_table(paths, "stage4_calibration_targets.csv").set_index("target"),
        "apo_vs_holo": cohort_b_table(paths, "stage4_phase2b_q1.csv").set_index("target"),
        "decoys": cohort_b_table(paths, "stage4_phase3_decoys.csv").set_index("target"),
    }


def cohort_b_columns(target: str, cohort_b: Dict[str, pd.DataFrame]) -> Dict[str, object]:
    """t3 columns that describe one Cohort B target. A Stage 4 table without the target gives NaN."""
    stage1_row = cohort_b["stage1"].loc[target]
    verdict_row = cohort_b["target_verdicts"].loc[target]
    per_residue_row = cohort_b["per_residue"].loc[target]
    return {
        "cohortB_tier": str(verdict_row["tier"]),
        "cohortB_n_units": int(stage1_row["n_units"]),
        "cohortB_xtal_sf": round(float(stage1_row["sf"]), 2),
        "cohortB_boltz_pass": bool(verdict_row["pass_ident_matched"]),
        "cohortB_prho_pred": round(float(per_residue_row["prho_pred"]), 3),
        "cohortB_abs_r_pc1": rounded_or_nan(cohort_b["pca"], target, "abs_pearson_pc1"),
        "cohortB_var_ratio_pc1": rounded_or_nan(cohort_b["pca"], target, "var_ratio_pc1"),
        "cohortB_spread_skill": rounded_or_nan(cohort_b["calibration"], target, "spread_skill_ratio"),
        "cohortB_holo_self_floor_A": rounded_or_nan(cohort_b["apo_vs_holo"], target, "holo_self_floor"),
        "cohortB_decoy_ratio": rounded_or_nan(cohort_b["decoys"], target, "ratio_decoy_to_cognate_ah"),
    }


def cohort_a_columns(
    protein: str,
    cases: pd.DataFrame,
    all_scores: pd.DataFrame,
    oof_df: pd.DataFrame,
) -> Dict[str, object]:
    """t3 columns that describe one Cohort A protein.

    For each arm and each input (apo, A, B): the pocket error (`own_pocket_rmsd`, in Angstrom) of
    rank 0 and of the best of the 5 samples. `r0_pref` says which ligand-bound crystal the rank-0
    sample of input A and of input B is closer to, e.g. "B/B" = both look like the B crystal.
    """
    columns: Dict[str, object] = {
        # Pocket RMSD between the crystal structures with ligand A and with ligand B.
        "cohortA_A_vs_B_xtal_A": round(float(cases.loc[protein]["A_B_A"]), 2),
    }
    for arm_tag, arm in ARM_COLUMN_TAGS:
        arm_scores = all_scores[(all_scores["arm"] == arm) & (all_scores["protein"] == protein)]
        for state in INPUT_STATES:
            samples_by_rank = arm_scores[arm_scores["state"] == state].sort_values("rank")
            columns[f"cohortA_{arm_tag}_{state}_r0_A"] = round(float(samples_by_rank.iloc[0]["own_pocket_rmsd"]), 2)
            columns[f"cohortA_{arm_tag}_{state}_best_A"] = round(float(samples_by_rank["own_pocket_rmsd"].min()), 2)
        nearer_crystal_of_a = rank0_sample(arm_scores[arm_scores["state"] == "A"])["nearer_holo"]
        nearer_crystal_of_b = rank0_sample(arm_scores[arm_scores["state"] == "B"])["nearer_holo"]
        columns[f"cohortA_{arm_tag}_r0_pref"] = f"{nearer_crystal_of_a}/{nearer_crystal_of_b}"
    bound_samples = oof_df[oof_df["protein"] == protein]
    columns["cohortA_max_vdw_overlap_A"] = round(float(bound_samples["max_vdw_overlap_A"].max()), 3)
    columns["cohortA_mean_peer_rmsd_s12_A"] = round(float(bound_samples[bound_samples["arm"] == "scale12"]["peer_pocket_rmsd_median"].mean()), 3)
    return columns


def t3_note_numbers(paths: StudyPaths) -> Dict[str, float]:
    """The numbers that fill the {...} parts of the hand-written t3 notes.

    Reads stage4_phase2_arms and stage4_mitigation_m3_multimsa (the two tables that t4 also uses).
    """
    arms = cohort_b_table(paths, "stage4_phase2_arms.csv")
    multi_msa = cohort_b_table(paths, "stage4_mitigation_m3_multimsa.csv")
    bace1_arms = arms[(arms["target"] == "BACE1") & arms["ablation"].isin(T3_BACE1_SR_ABLATIONS)]
    bace1_oracle = strategy_result(multi_msa, "BACE1", "pool_oracle_k15")
    gria2_reduced_msa = ablation_arm(arms, "ablation_2c_msa", "msa_d16", "GRIA2")
    return {
        "bace1_sr_max": max(float(bace1_arms["Sr_matched"].max()), float(bace1_oracle["Sr_matched"])),
        "gria2_var_d16": float(gria2_reduced_msa["var_ratio_pc1"]),
    }


def build_t3_bridge_targets(
    paths: StudyPaths,
    oof_df: pd.DataFrame,
) -> pd.DataFrame:
    """Write t3: Cohort A and Cohort B numbers side by side for the proteins that are in both cohorts.

    4 rows for the shared proteins (BRIDGE_TARGETS) and 5 rows for further Cohort B targets
    (MECHANISTIC_EXEMPLARS; their Cohort A columns are empty). Each row ends with a hand-written
    note; the {...} parts of a note are filled in from `t3_note_numbers`.
    """
    cohort_b = load_cohort_b_by_target(paths)
    note_numbers = t3_note_numbers(paths)
    all_scores = load_scores(paths)
    cases = pd.read_csv(paths.require(paths.cohort_a_dir / "cases.csv")).set_index("case")

    rows: List[Dict[str, object]] = []
    for cohort_a_protein, cohort_b_target in BRIDGE_TARGETS:
        row: Dict[str, object] = {
            "role": "Shared_Bridge_Target",
            "cohortA_protein": cohort_a_protein,
            "cohortB_target": cohort_b_target,
        }
        row.update(cohort_b_columns(cohort_b_target, cohort_b))
        row.update(cohort_a_columns(cohort_a_protein, cases, all_scores, oof_df))
        row["reconciliation_note"] = T3_BRIDGE_NOTES[cohort_a_protein].format(**note_numbers)
        rows.append(row)

    for cohort_b_target in MECHANISTIC_EXEMPLARS:
        row = {
            "role": "CohortB_Mechanistic_or_Control_Exemplar",
            "cohortA_protein": "N/A",
            "cohortB_target": cohort_b_target,
        }
        row.update(cohort_b_columns(cohort_b_target, cohort_b))
        row["reconciliation_note"] = T3_EXEMPLAR_NOTES[cohort_b_target].format(**note_numbers)
        rows.append(row)

    table = pd.DataFrame(rows)
    table.to_csv(paths.tables_dir / T3_CSV, index=False)
    return table


# --- t4: one row per intervention -----------------------------------------------------------------
# Every row has the same eight cells: which part of Boltz-2 the intervention touches, what was
# changed, cohort, targets, the numbers before and after, an upper bound or caveat, and a comment.


def selector_row(t2_df: pd.DataFrame, arm: str, selector: str) -> pd.Series:
    """The row of t2 for one arm and one way of picking a sample (one of the SELECTOR_ names)."""
    return t2_df[(t2_df["setting"] == arm) & (t2_df["selector"] == selector)].iloc[0]


def sampler_row(t2_df: pd.DataFrame) -> Dict[str, object]:
    """t4 row for the sampler setting step_scale (Cohort A): arm scale15 against arm scale12."""
    rank0_scale15 = selector_row(t2_df, "scale15", SELECTOR_RANK0)
    rank0_scale12 = selector_row(t2_df, "scale12", SELECTOR_RANK0)
    iptm_scale12 = selector_row(t2_df, "scale12", SELECTOR_IPTM)
    return {
        "architectural_component": "Reverse-SDE Sampler",
        "intervention": "step_scale 1.5 -> 1.2 (k=5)",
        "cohort": T4_SAMPLER_COHORT,
        "target_scope": T4_SAMPLER_SCOPE,
        "baseline_metric": f"spread={rank0_scale15['arm_mean_peer_pocket_rmsd_A']} A; rank0={rank0_scale15['bound_accurate_of_30']}/30; clashes={rank0_scale15['arm_posebusters_clashes_of_150']}/150",
        "intervened_metric": f"spread={rank0_scale12['arm_mean_peer_pocket_rmsd_A']} A ({T4_SAMPLER_SPREAD_CHANGE}, p={rank0_scale12['arm_spread_wilcoxon_p_12vs15']}); ipTM={iptm_scale12['bound_accurate_of_30']}/30 (med {iptm_scale12['bound_median_rmsd_A']} A); clashes={rank0_scale12['arm_posebusters_clashes_of_150']}/150",
        "oracle_ceiling": T4_SAMPLER_ORACLE_CEILING,
        "ml_verdict": T4_SAMPLER_VERDICT,
    }


def prior_row(apo_vs_holo: pd.DataFrame) -> Dict[str, object]:
    """t4 row comparing Cohort B predictions without the ligand (apo) and with it (holo).

    Counts the primary targets whose apo predictions already lie close to the ligand-bound
    crystals, and reports how much the ligand narrows the spread of the samples.
    """
    primary = apo_vs_holo[apo_vs_holo["tier"] == "primary"]
    n_close = int((primary["apo_ensemble_to_xtal_pc1_z"] < APO_NEAR_CRYSTAL_MAX_SD).sum())
    spread_ratio_apo_to_holo = primary["apo_self_floor"] / primary["holo_self_floor"]
    # k = number of samples: the apo runs have 15 to 30 per target (column n_apo_draws), the holo runs 5.
    k_apo_min, k_apo_max = int(primary["n_apo_draws"].min()), int(primary["n_apo_draws"].max())
    return {
        "architectural_component": "Prior / Conditioning",
        "intervention": f"Matched-MSA Apo (k={k_apo_min}-{k_apo_max}) vs Holo (k=5)",
        "cohort": "Cohort_B (Phase 2B)",
        "target_scope": T4_PRIOR_SCOPE,
        "baseline_metric": T4_PRIOR_BASELINE_TEMPLATE.format(n_close=n_close),
        "intervened_metric": T4_PRIOR_INTERVENED_TEMPLATE.format(max_ratio=spread_ratio_apo_to_holo.max()),
        "oracle_ceiling": T4_PRIOR_ORACLE_CEILING,
        "ml_verdict": T4_PRIOR_VERDICT,
    }


def context_rows(arms: pd.DataFrame, selection: pd.DataFrame) -> List[Dict[str, object]]:
    """t4 rows for three targets predicted without and with a partner molecule they have in the crystals.

    pose = share of units whose ligand is placed correctly; mispl = share placed more than 4 A off.
    `selection` (stage4_mitigation_m2_selection) gives the k=5 oracle of INHA for its hand-written cell.
    """
    inha_oracle = strategy_result(selection, "INHA", "oracle_best_k5")
    text_numbers = {
        "inha_oracle_sr": float(inha_oracle["Sr_matched"]),
        "inha_oracle_var_pc1": float(inha_oracle["var_ratio_pc1"]),
    }
    rows: List[Dict[str, object]] = []
    for target, text in T4_CONTEXT_TEXT.items():
        without = ablation_arm(arms, "ablation_2a_context", "monomer_matched", target)
        restored = ablation_arm(arms, "ablation_2a_context", "context_restored", target)
        rows.append({
            "architectural_component": "Trunk Context Input",
            "intervention": f"Restore native {text['added']}",
            "cohort": "Cohort_B (Phase 2A)",
            "target_scope": target,
            "baseline_metric": f"pose={100*without['pose_success_rate']:.1f}%, mispl={100*without['frac_misplaced_4A']:.1f}%, Sr={without['Sr_matched']:.2f}, var_PC1={without['var_ratio_pc1']:.2f}",
            "intervened_metric": f"pose={100*restored['pose_success_rate']:.1f}%, mispl={100*restored['frac_misplaced_4A']:.1f}%, Sr={restored['Sr_matched']:.2f}, var_PC1={restored['var_ratio_pc1']:.2f}, |r|={restored['abs_pearson_pc1']:.2f}",
            "oracle_ceiling": text["oracle_ceiling"].format(**text_numbers),
            "ml_verdict": text["ml_verdict"],
        })
    return rows


def msa_rows(arms: pd.DataFrame, multi_msa: pd.DataFrame) -> List[Dict[str, object]]:
    """t4 rows for four targets predicted with a full, a reduced (d16) and an empty MSA.

    "pool" puts the samples of three MSA depths together (15 samples) and then picks one by
    ligand ipTM (pool_iptm), averages their coordinates (centroid) or picks the best by oracle.
    """
    rows: List[Dict[str, object]] = []
    for target, verdict in T4_MSA_VERDICTS.items():
        full = ablation_arm(arms, "ablation_2c_msa", "msa_full", target)
        reduced = ablation_arm(arms, "ablation_2c_msa", "msa_d16", target)
        empty = ablation_arm(arms, "ablation_2c_msa", "msa_empty", target)
        pool_iptm = strategy_result(multi_msa, target, "pool_best_iptm_k15")
        pool_centroid = strategy_result(multi_msa, target, "pool_centroid_k15")
        pool_oracle = strategy_result(multi_msa, target, "pool_oracle_k15")
        # The numbers that fill the {...} parts of the hand-written verdict of this target.
        msa_arms = arms[(arms["ablation"] == "ablation_2c_msa") & (arms["target"] == target)]
        sr_of_msa_arms_and_oracle = [float(sr) for sr in msa_arms["Sr_matched"]] + [float(pool_oracle["Sr_matched"])]
        verdict_numbers = {
            "sr_min": min(sr_of_msa_arms_and_oracle),
            "sr_max": max(sr_of_msa_arms_and_oracle),
            "spread_skill_full": float(strategy_result(multi_msa, target, "msa_full_k5")["spread_skill_ratio"]),
            "spread_skill_pool": float(pool_iptm["spread_skill_ratio"]),
        }
        rows.append({
            "architectural_component": "Trunk Evolutionary Prior (MSA)",
            "intervention": "MSA full -> d16 -> empty + pool(full+d64+d16, k=15)",
            "cohort": "Cohort_B (Phase 2C / M3)",
            "target_scope": target,
            "baseline_metric": f"full: Sr={full['Sr_matched']:.2f}, |r|={full['abs_pearson_pc1']:.2f}, var={full['var_ratio_pc1']:.2f}, s/s={full['spread_skill_ratio']:.2f}",
            "intervened_metric": f"d16: Sr={reduced['Sr_matched']:.2f}, var={reduced['var_ratio_pc1']:.2f}; empty: var={empty['var_ratio_pc1']:.2f}; pool_iptm: Sr={pool_iptm['Sr_matched']:.2f}, var={pool_iptm['var_ratio_pc1']:.2f}, s/s={pool_iptm['spread_skill_ratio']:.2f}; centroid Sr={pool_centroid['Sr_matched']:.2f}",
            "oracle_ceiling": f"pool_oracle_k15: Sr={pool_oracle['Sr_matched']:.2f}, var_PC1={pool_oracle['var_ratio_pc1']:.2f}, med_err={pool_oracle['med_pocket_err']:.2f} A",
            "ml_verdict": verdict.format(**verdict_numbers),
        })
    return rows


def inference_row(arms: pd.DataFrame) -> Dict[str, object]:
    """t4 row for two sampler settings on the target BACE1: potentials on/off and 1, 3 or 10 recycles.

    PIT_out = share of crystal values that fall outside the range of the samples.
    """
    potentials_on = ablation_arm(arms, "ablation_2d_inference", "pot_on_r3", "BACE1")
    potentials_off = ablation_arm(arms, "ablation_2d_inference", "pot_off_r3", "BACE1")
    one_recycle = ablation_arm(arms, "ablation_2d_inference", "pot_on_r1", "BACE1")
    ten_recycles = ablation_arm(arms, "ablation_2d_inference", "pot_on_r10", "BACE1")
    return {
        "architectural_component": "Trunk Recycling & Steering Potentials",
        "intervention": "pot_on vs pot_off; recycles 1 -> 3 -> 10",
        "cohort": "Cohort_B (Phase 2D)",
        "target_scope": "BACE1 (+MAPK1, DOT1L, PPARG, PKM2)",
        "baseline_metric": f"pot_on_r3: Sr={potentials_on['Sr_matched']:.2f}, s/s={potentials_on['spread_skill_ratio']:.2f}, PIT_out={potentials_on['pit_outside_frac']:.2f}",
        "intervened_metric": f"pot_off_r3: Sr={potentials_off['Sr_matched']:.2f}; r1: Sr={one_recycle['Sr_matched']:.2f}; r10: Sr={ten_recycles['Sr_matched']:.2f}, s/s={ten_recycles['spread_skill_ratio']:.2f}",
        "oracle_ceiling": T4_INFERENCE_ORACLE_CEILING,
        "ml_verdict": "Potentials and recycle count do not change BACE1 shrinkage; consistent with, but not proof of, a weight-level origin",
    }


def averaging_row(selection: pd.DataFrame) -> Dict[str, object]:
    """t4 row for three ways to turn the 5 samples of the target ABL1 into one structure.

    rank0 = the most confident sample; centroid = the average of the 5 coordinate sets;
    oracle_best_k5 = the sample closest to the crystal. med_err = median pocket error.
    """
    rank0 = strategy_result(selection, "ABL1", "rank0")
    centroid = strategy_result(selection, "ABL1", "centroid")
    oracle = strategy_result(selection, "ABL1", "oracle_best_k5")
    return {
        "architectural_component": "Loss Geometry (L2 Denoising)",
        "intervention": "Coordinate centroid averaging vs best_iptm vs oracle (k=5)",
        "cohort": "Cohort_B (Phase 4 M2)",
        "target_scope": "ABL1 (+BACE1, MK14, GRIA2)",
        "baseline_metric": f"ABL1 rank0: med_err={rank0['med_pocket_err']:.2f} A, Sr={rank0['Sr_matched']:.2f}, |r|={rank0['abs_pearson_pc1']:.2f}",
        "intervened_metric": f"ABL1 centroid: med_err={centroid['med_pocket_err']:.2f} A (better point err!), Sr={centroid['Sr_matched']:.2f} (worse shrinkage!)",
        "oracle_ceiling": f"ABL1 oracle_k5: med_err={oracle['med_pocket_err']:.2f} A, Sr={oracle['Sr_matched']:.2f}, |r|={oracle['abs_pearson_pc1']:.2f}",
        "ml_verdict": "Coordinate averaging lowers point error and lowers Sr, as expected arithmetically for any mean of samples; it does not by itself identify the training loss as the cause",
    }


def build_t4_intervention_table(
    paths: StudyPaths,
    t2_df: pd.DataFrame,
) -> pd.DataFrame:
    """Write t4: what changed when a setting or an input of Boltz-2 was changed, one row per case.

    The first row is from Cohort A (taken from t2, `t2_df`); the others are from Cohort B tables
    stage4_phase2_arms, stage4_phase2b_q1, stage4_mitigation_m2_selection and _m3_multimsa.
    """
    arms = cohort_b_table(paths, "stage4_phase2_arms.csv")
    apo_vs_holo = cohort_b_table(paths, "stage4_phase2b_q1.csv")
    selection = cohort_b_table(paths, "stage4_mitigation_m2_selection.csv")
    multi_msa = cohort_b_table(paths, "stage4_mitigation_m3_multimsa.csv")

    rows: List[Dict[str, object]] = [sampler_row(t2_df), prior_row(apo_vs_holo)]
    rows.extend(context_rows(arms, selection))
    rows.extend(msa_rows(arms, multi_msa))
    rows.append(inference_row(arms))
    rows.append(averaging_row(selection))

    table = pd.DataFrame(rows)
    table.to_csv(paths.tables_dir / T4_CSV, index=False)
    return table


# --- t5: tests with changed ligands (Cohort B) and clash counts (Cohort A) ------------------------


def steric_push_rows(push: pd.DataFrame) -> List[Dict[str, object]]:
    """t5 rows, one per target, for the "steric push" test.

    A "ladder" is one ligand redrawn with a group of atoms that grows in 6 steps. The test asks
    whether the predicted pocket shift (dPkt) grows with the step (Spearman rank correlation), and
    in how many ladders the ligand ends up more than 4 A away ("ejected").
    """
    rows: List[Dict[str, object]] = []
    for target, ladders in push.groupby("target", sort=True):
        rows.append({
            "suite": "Suite_3A_Steric_Push (potentials ON)",
            "cohort": "Cohort_B",
            "target_or_scope": str(target),
            "n_cases": int(len(ladders)),
            "primary_metric": f"med_rho={ladders['spearman_step_vs_pocket'].median():.3f}; med_step5_dPkt={ladders['d_pocket_step5'].median():.2f} A",
            "secondary_metric": f"ejected(>4A)={int(ladders['ejected'].sum())}/{len(ladders)} ({100*ladders['ejected'].mean():.0f}%); pass(1.5x floor)={int(ladders['sensitive_pass'].sum())}/{len(ladders)}",
            "ml_interpretation": T5_PUSH_INTERPRETATION,
        })
    return rows


def null_edit_row(null_edits: pd.DataFrame) -> Dict[str, object]:
    """t5 row for the "null edit" test: tiny ligand changes that should leave the pocket as it is.

    A violation is an edit that moved the predicted pocket by more than the noise between samples.
    """
    n_edits = int(null_edits["n_edits"].sum())
    n_violations = int(null_edits["n_violations"].sum())
    pparg = null_edits[null_edits["target"] == "PPARG"].iloc[0]
    return {
        "suite": "Suite_3B_Bioisostere_Null_Edits",
        "cohort": "Cohort_B",
        "target_or_scope": T5_NULL_SCOPE,
        "n_cases": n_edits,
        "primary_metric": f"violations={n_violations}/{n_edits} ({100*n_violations/n_edits:.1f}%); {T5_NULL_NAMED_TARGETS}",
        "secondary_metric": f"PPARG: {int(pparg['n_violations'])}/{int(pparg['n_edits'])} violations (dPkt={pparg['med_d_pocket']:.2f} A vs floor p95={pparg['med_f_sample_p95']:.2f} A)",
        "ml_interpretation": T5_NULL_INTERPRETATION,
    }


def decoy_rows(decoys: pd.DataFrame) -> List[Dict[str, object]]:
    """t5 rows, one per target, for the decoy test: the target is predicted with ligands of other proteins.

    ipTM_AUROC = how well ligand ipTM tells the real ligands from the decoys (1 = perfectly,
    0.5 = not at all). The ratio compares how far decoys and real ligands move the pocket.
    """
    rows: List[Dict[str, object]] = []
    for _, target_row in decoys.iterrows():
        is_lowest_ratio = target_row["target"] == T5_DECOY_LOWEST_RATIO_TARGET
        rows.append({
            "suite": "Suite_3C_CrossTarget_Decoys",
            "cohort": "Cohort_B",
            "target_or_scope": str(target_row["target"]),
            "n_cases": int(target_row["n_decoys"]),
            "primary_metric": f"ipTM_AUROC={target_row['auroc_iptm_cognate_vs_decoy']:.3f}; med_decoy_ipTM={target_row['med_decoy_iptm']:.3f}",
            "secondary_metric": f"decoy/cognate_dPkt={target_row['ratio_decoy_to_cognate_ah']:.2f}x ({target_row['decoy_apo_holo']:.2f} vs {target_row['cognate_apo_holo']:.2f} A)",
            "ml_interpretation": T5_DECOY_INTERPRETATION_LOWEST if is_lowest_ratio else T5_DECOY_INTERPRETATION_OTHER,
        })
    return rows


def iptm_gate_row(gate_sweep: pd.DataFrame) -> Dict[str, object]:
    """t5 row for the filter "reject a prediction if its ligand ipTM is below tau", at two values of tau.

    decoy_rej = share of decoys rejected; cognate_retention = share of real ligands kept.
    """
    by_threshold = gate_sweep[gate_sweep["scope"] == "primary_4"].set_index("threshold")
    loose = by_threshold.loc[IPTM_GATE_LOOSE]
    selected = by_threshold.loc[IPTM_GATE_SELECTED]
    return {
        "suite": "Phase4_M1a_ipTM_Decoy_Gate",
        "cohort": "Cohort_B",
        "target_or_scope": "primary_4 (BACE1, DOT1L, MAPK1, GRIA2)",
        "n_cases": T5_IPTM_GATE_N_CASES,
        "primary_metric": f"tau={IPTM_GATE_LOOSE:.2f}: decoy_rej={100*loose['decoy_rejection']:.0f}% (ratio={loose['gated_ratio_mean']:.2f}x) -> tau={IPTM_GATE_SELECTED:.2f}: decoy_rej={100*selected['decoy_rejection']:.0f}% (ratio={selected['gated_ratio_mean']:.3f}x)",
        "secondary_metric": f"tau={IPTM_GATE_SELECTED:.2f} cognate_retention={100*selected['cognate_retention']:.1f}%; balanced_acc={100*selected['balanced_accuracy']:.1f}%",
        "ml_interpretation": T5_IPTM_GATE_INTERPRETATION,
    }


def stability_gate_row(stability: pd.DataFrame) -> Dict[str, object]:
    """t5 row for the rule "a target is unstable if its predictions with one ligand differ by more than 2.0 A"."""
    pparg = stability[stability["target"] == "PPARG"].iloc[0]
    return {
        "suite": "Phase4_M1b_SelfFloor_Stability_Gate",
        "cohort": "Cohort_B",
        "target_or_scope": T5_STABILITY_SCOPE,
        "n_cases": len(stability),
        "primary_metric": f"PPARG holo_self_floor={pparg['holo_self_floor']:.2f} A (dPkt->xtal={pparg['med_delta_toward_xtal']:.2f} A)",
        "secondary_metric": T5_STABILITY_SECONDARY,
        "ml_interpretation": T5_STABILITY_INTERPRETATION,
    }


def wrong_pocket_share(samples: pd.DataFrame) -> str:
    """Text "<wrong>/<all> = <percent>% errors": how many of `samples` have the wrong pocket."""
    return f"{int(samples['wrong_pocket'].sum())}/{len(samples)} = {100*samples['wrong_pocket'].mean():.1f}% errors"


def cohort_a_clash_row(oof_df: pd.DataFrame) -> Dict[str, object]:
    """t5 row with the clash counts of the 300 ligand-bound Cohort A samples (predicted with potentials off).

    PB clash = any overlap by the PoseBusters rule; severe = overlap of at least 0.25 A (clash_features.py).
    """
    clashing = oof_df[oof_df["posebusters_clash_flag"] == 1]
    severe = oof_df[oof_df["severe_clash_flag"] == 1]
    grin1_b = oof_df[(oof_df["protein"] == "GRIN1") & (oof_df["state"] == "B")]
    return {
        "suite": "CohortA_PoseBusters_Clash_Audit (potentials OFF)",
        "cohort": "Cohort_A",
        "target_or_scope": T5_CLASH_AUDIT_SCOPE,
        "n_cases": T5_CLASH_AUDIT_N_SAMPLES,
        "primary_metric": f"PB clashes={len(clashing)}/{T5_CLASH_AUDIT_N_SAMPLES} ({wrong_pocket_share(clashing)}); severe(>={SEVERE_CLASH_OVERLAP_A}A)={len(severe)} ({wrong_pocket_share(severe)})",
        "secondary_metric": T5_CLASH_AUDIT_GRIN1_TEMPLATE.format(
            min_distance=grin1_b["min_interatomic_dist_A"].min(),
            max_overlap=grin1_b["max_vdw_overlap_A"].max(),
            iptm_min=grin1_b["ligand_iptm"].min(),
            iptm_max=grin1_b["ligand_iptm"].max(),
        ),
        "ml_interpretation": T5_CLASH_AUDIT_INTERPRETATION,
    }


def build_t5_counterfactuals_and_physics(
    paths: StudyPaths,
    oof_df: pd.DataFrame,
) -> pd.DataFrame:
    """Write t5: the Cohort B tests with changed ligands, two filters built on them, and the Cohort A clash counts.

    Reads stage4_phase3_push, stage4_phase3_null, stage4_phase3_decoys, stage4_mitigation_m1_gate_sweep
    and stage4_mitigation_m1_stability. `oof_df` is the per-sample table of warning_evaluation.py.
    """
    push = cohort_b_table(paths, "stage4_phase3_push.csv")
    null_edits = cohort_b_table(paths, "stage4_phase3_null.csv")
    decoys = cohort_b_table(paths, "stage4_phase3_decoys.csv")
    gate_sweep = cohort_b_table(paths, "stage4_mitigation_m1_gate_sweep.csv")
    stability = cohort_b_table(paths, "stage4_mitigation_m1_stability.csv")

    rows: List[Dict[str, object]] = steric_push_rows(push)
    rows.append(null_edit_row(null_edits))
    rows.extend(decoy_rows(decoys))
    rows.append(iptm_gate_row(gate_sweep))
    rows.append(stability_gate_row(stability))
    rows.append(cohort_a_clash_row(oof_df))

    table = pd.DataFrame(rows)
    table.to_csv(paths.tables_dir / T5_CSV, index=False)
    return table
