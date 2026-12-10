"""Draw the six figures of the study (fig1..fig6) as SVG files, with PNG copies.

What it does
    Every figure is written by hand as SVG text (see svg.py); no plotting library is used.
    Each `make_figN` function has the same three steps: read tables, turn the values into pixel
    positions, write the SVG tags. A figure has two or three panels and each panel has its own
    small function.
      fig1   the two cohorts (A), per-residue agreement in Cohort B (B), two-ligand outcomes in Cohort A (C)
      fig2   ways to pick one of 5 samples (A), rank-0 error and best-of-5 error of every bound input (B)
      fig3   three Cohort B experiments that change the input or the settings of Boltz-2
      fig4   Cohort B tests with foreign ligands (A), clashing and ejected ligands (B)
      fig5   how well each warning score finds wrong pockets (A), across proteins vs within one input (B)
      fig6   all 300 bound samples: agreement among the samples of an input against the real error

    What is read from tables, and what is not:
      - Every plotted mark (bar, dot, curve, diamond, triangle) and the number printed next to a
        mark is read from a table. The one exception is the top bar of fig1 panel C
        (FIG1_PILOT_ROW), whose three counts were typed by hand.
      - Texts with numbers (titles, notes, legends) are collected in the block "HAND-WRITTEN TEXT
        THAT CONTAINS NUMBERS" below. A part in curly brackets, such as {mean_rho:.3f}, is filled
        in from a table by the `figN_numbers` function of that figure. Every other number in
        those texts was typed by hand and is not computed; a comment names where it can be looked up.
      - The layout is chosen by hand: pixel positions, axis ranges, tick values, colours, and the
        positions of the callout lines in fig6. These are plain numbers next to the thing they place.

    The SVG files are compared byte by byte with results/MANIFEST.sha256, so a style value is
    written exactly as it is typed here: a font size 11.0 gives "11.0" and 11 gives "11" (see svg.py).

Words used below (cross_study_tables.py has the full list)
    sample, draw        one structure predicted by Boltz-2; every input is predicted 5 times.
    rank 0              of the 5 samples of one input, the one Boltz-2 is most confident about.
    arm                 one sampler setting: scale15 (step_scale 1.5, the default) or scale12 (1.2).
    apo / holo          the protein without a ligand / with a ligand (the small molecule bound to it).
    pocket              the part of the protein that touches the ligand.
    RMSD                root-mean-square distance between matched atoms, in Angstrom (A).
    wrong pocket        a sample whose pocket is more than 2.0 A (RMSD) from the crystal structure.
    oracle              a choice made with knowledge of the right answer; an upper bound only.
    ligand ipTM, pLDDT  confidence values that Boltz-2 reports itself (0..1 and 0..100).
    clash               protein and ligand atoms that overlap more than real atoms can; "severe"
                        from 0.25 A overlap (clash_features.py).
    AUROC               area under the ROC curve of a warning score: 1 = wrong pockets always get
                        the higher score, 0.5 = no better than chance.
    LOPO / LOFO         leave-one-protein-out / leave-one-superfamily-out cross-validation.
    partial rho (prho)  Cohort B: rank correlation between predicted and experimental movement
                        of the pocket residues, after removing each residue's general flexibility.
    PC1, var_PC1, Sr    Cohort B: the main direction in which a crystal pocket varies; predicted
                        variance along it and predicted signal, each divided by the crystal value.

Reads   results/tables/: t1, t2, t7, t8 and bound300_oof_predictions.csv (written by earlier steps)
        data/cohort_b/tables/: stage3_q2_per_residue, stage4_phase2b_q1, stage4_phase2_arms,
        stage4_mitigation_m3_multimsa, stage4_phase3_decoys, stage4_mitigation_m1_gate_sweep,
        stage4_phase3_push, stage4_mitigation_m1_stability (all .csv)
Writes  results/figures/fig1..fig6 as .svg, and as .png if the tool rsvg-convert is installed

Run     make figures
        = python -m combined_study.run_all --only figures
        (needs the steps `evaluate` and `tables` first; this module has no command line of its
        own, run_all calls generate_all_figures)
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import pandas as pd

from combined_study.clash_features import SEVERE_CLASH_OVERLAP_A
from combined_study.config import BRIDGE_TARGETS, StudyPaths
from combined_study.cross_study_tables import (
    APO_NEAR_CRYSTAL_MAX_SD,
    IPTM_GATE_LOOSE,
    IPTM_GATE_SELECTED,
    N_COHORT_A_PROTEINS,
    SELECTOR_IPTM,
    SELECTOR_ML_RISK,
    SELECTOR_ORACLE,
    SELECTOR_RANK0,
    T1_CSV,
    T2_CSV,
    T5_DECOY_LOWEST_RATIO_TARGET,
    selector_row,
)
from combined_study.loading import cohort_b_table
from combined_study.robustness import POCKET_CUTOFF_A
from combined_study.svg import (
    C_AMBER, C_AMBER_BG, C_AXIS, C_BLUE, C_BLUE_BG, C_GRID, C_MUTED, C_PANEL, C_PURPLE,
    C_PURPLE_BG, C_RED, C_RED_BG, C_SLATE, C_SUB, C_TEAL, C_TEAL_BG, C_TEXT, SVG_CLOSE,
    circle, f1, line, polygon, polyline, rect, save_fig, svg_open, text,
)
from combined_study.warning_evaluation import (
    OOF_PREDICTIONS_CSV,
    REGIME_COMPRESSIVE,
    REGIME_PERMISSIVE,
    REGIME_RANK0_ACCURATE,
    REGIME_SELECTION_MISS,
    T7_CSV,
    T8_CSV,
    count_oracle_catchable,
)

# What every make_figN returns: (path of the SVG file, path of the PNG file or None).
FigureFiles = Tuple[Path, Optional[Path]]
# The numbers that fill the {...} parts of the texts of one figure, by name.
Numbers = Dict[str, object]


# --- Constants shared by several figures ----------------------------------------------------------

# Width of every figure in pixels. The height differs per figure.
FIGURE_WIDTH = 1320

# Each Cohort A arm has 30 ligand-bound inputs: 15 proteins x 2 ligands (A and B).
N_BOUND_INPUTS = 30

# The SELECTOR_ names (the ways to pick one of the 5 samples of an input, column `selector` of
# t2) and `selector_row` are imported from cross_study_tables.py.

# The AUROC of a warning score that is no better than chance (the red dashed line in fig5).
CHANCE_AUROC = 0.5

# fig4: a bar is red when at least this share (percent) of the ligands of a target was pushed out.
EJECTION_MAJORITY_PCT = 50

# fig6: the samples of an input are called unstable when their spread is above this value (Angstrom).
# It is the cut-off of the upstream study (column threshold_A of stage4_mitigation_m1_stability.csv).
SPREAD_UNSTABLE_ABOVE_A = 2.0
# fig6: below this spread (Angstrom) the samples of an input agree closely. Wrong pockets left of
# this line are the "collapse" region of the figure. The value was chosen by hand.
SPREAD_TIGHT_BELOW_A = 0.75


# ==================================================================================================
# HAND-WRITTEN TEXT THAT CONTAINS NUMBERS
# --------------------------------------------------------------------------------------------------
# The texts below are printed in the figures. A part in curly brackets, such as {mean_rho:.3f},
# is filled in by the code (function figN_numbers of that figure). Every other number in these
# texts was typed by hand: the code does not compute it. The comment above a text says where each
# hand-typed number can be looked up, and where the filled-in numbers come from.
#
# Short names used in these comments (the same as in cross_study_tables.py):
#   B:<name>   data/cohort_b/tables/<name>.csv
#   A:scores   data/cohort_a/scores/scores_scale15.csv and scores_scale12.csv
#   A:cases    data/cohort_a/cases.csv
#   oof        results/tables/bound300_oof_predictions.csv (made by warning_evaluation.py)
#   t1, t2, t7, t8, t10   the table of that number in results/tables/
#   upstream   a statement from a report of the upstream study; the number is not in data/
# "Not reproduced" marks a number that the named column does not give with today's data/.
#
# Every text is one long line on purpose: it can be searched for as a whole. A reworded text
# changes the bytes of its SVG file. That needs a deliberate update of results/MANIFEST.sha256
# (docs/PIPELINE.md, step 8), of the PNG copy, and of the claims in claims.yaml that quote the text.
# ==================================================================================================

# --- fig1 -----------------------------------------------------------------------------------------
FIG1_TITLE = "Figure 1. Two-Scale Experimental Architecture and the Granularity Paradox"
# 1/256 = 0.5 ** 8 = 0.0039, the value of t1 boltz2_prho_atoms_all_p (row primary): with 8 targets
#   an exact test on their signs cannot give a smaller p-value. /15: rows of A:cases.
# Filled in: t1 boltz2_prho_atoms_all and fisher_primary_vs_control_p (row primary); the number of
#   plotted targets and how many of them have prho_pred > 0; t2 both_own_of_15 (scale15, rank 0).
FIG1_SUBTITLE = "Residue-level partial rho = {mean_rho:.3f} ({n_positive}/{n_primary} primaries; p = 1/256 is the test floor) vs {both_own_rank0}/15 rank-0 two-ligand switches in Cohort A (Fisher p = {fisher_p:.2f} at target level)"

# Panel A: one box per part of the study, as (top edge in pixels, background colour, border colour,
# title, line 1, line 2, line 3). Only {n_pdb_entries:,} is filled in by the code; every other
# number in these boxes was typed by hand.
FIG1_STUDY_BOXES: Tuple[Tuple[int, str, str, str, str, str, str], ...] = (
    # 5,714 units, 25 targets: B:stage1_verdicts, sum of n_units and number of rows.
    # Filled in: t1 n_pdb_entries, summed over the three tiers (= the sum of B:stage1_verdicts
    #   n_entries over the 25 targets, 3,508). The count is summed per target, so an entry that
    #   is used by two targets is counted twice. The upstream report says 3,507.
    # 8 | 6 | 11: t1 n_targets of the tiers primary, secondary and control. The middle group is
    #   called "confounded" here; column `confounded` of B:stage1_verdicts is True for 10 targets
    #   (5 of the 6 in this group and 5 controls).
    (142, C_BLUE_BG, C_BLUE, "Cohort B: PDB Noise-Floor Grounding (Stage 1-3)",
     "{n_pdb_entries:,} X-ray PDB entries -> 5,714 units (25 targets)",
     "Same-ligand & same-space-group noise floor (S/F):",
     "8 primary | 6 confounded | 11 controls (PKM2, TP53)"),
    # 15 triples: rows of A:cases. 45 crystals: three crystal structures per protein.
    # 44/45 pre-cutoff (published before the training cut-off of Boltz-2): upstream.
    # >=2.0 A: A:cases A_B_A, the pocket distance between the two ligand-bound crystals (smallest value 2.06).
    # 450: rows of A:scores (15 proteins x 3 inputs x 2 arms x 5 samples). H200 (the GPU model): upstream.
    (276, C_TEAL_BG, C_TEAL, "Cohort A: Matched-Triple Spine (Main Study)",
     "15 exact-sequence triples (45 crystals, 44/45 pre-cutoff)",
     "apo / holo A / holo B with >=2.0 A C-alpha shifts",
     "450 H200 draws (scale 1.5 vs 1.2 x 5) + LOPO/LOFO UQ"),
    # 1,495 jobs and 559 counterfactuals: upstream. 300: rows of oof.
    # The title is short on purpose: a longer one runs past the right edge of the box.
    (410, C_AMBER_BG, C_AMBER, "Bridge: Stage 4 Ablations (exploratory)",
     "1,495 Stage 4 trunk GPU jobs (MSA, NAD, recycles)",
     "559 counterfactuals (push, null, cross-target decoys)",
     "+ 300-model zero-leakage PoseBusters clash audit"),
)

# Filled in: the number of plotted targets.
FIG1_PANEL_B_SUBTITLE = "Partial Spearman rho (holding floor & disorder fixed, n={n_primary} primaries)"
# Filled in: t1 boltz2_prho_atoms_all and boltz2_prho_atoms_all_p (row primary).
FIG1_MEAN_LABEL = "mean {mean_rho:.3f} (p={mean_rho_p:.4f})"
# Filled in: t1 boltz2_prho_minus_plddt_all and boltz2_prho_minus_plddt_all_p (row primary).
FIG1_BOLTZ_LEGEND = "Boltz-2 excess (beats -pLDDT: {rho_minus_plddt:+.3f}, p={rho_minus_plddt_p:.3f})"
# Filled in: the mean of the grey bars (B:stage3_q2_per_residue prho_plddt over the plotted targets).
FIG1_PLDDT_LEGEND = "-pLDDT_apo confidence baseline (mean {mean_plddt_rho:.3f})"
# 15: rows of A:cases.
FIG1_PANEL_C_SUBTITLE = "Two-ligand preference across 15 matched triples (Cohort A)"
# The top row of panel C: (label, both own, both same, swap or tie), counted over the 15 proteins.
# 2, 13, 0: upstream; these counts are in no file under data/ (k=1: one sample per input).
FIG1_PILOT_ROW: Tuple[str, int, int, int] = ("Pilot (k=1)", 2, 13, 0)
# Filled in: t1 boltz2_target_pass and n_targets (rows primary and control), fisher_primary_vs_control_p.
FIG1_VERDICT_NOTE = "Cohort B target verdict: {pass_primary}/{n_primary} pri vs {pass_control}/{n_control} ctrl (p={fisher_p:.3f})"

# --- fig2 -----------------------------------------------------------------------------------------
FIG2_TITLE = "Figure 2. Reverse-SDE Drift Scaling (step_scale 1.5 vs. 1.2) and Support-vs.-Selection Breakdown"
# Holm-adjusted p=0.10: upstream. /150: bound samples per arm. /30: bound inputs per arm.
# "Seed 0 only." describes the two arms used here (the upstream study later added seed 1); it is
#   not a number from data/. The text must end before the right edge of the image (1320 pixels).
# Filled in from t2: arm_mean_peer_pocket_rmsd_A of both arms and their ratio minus 1,
#   arm_proteins_higher_spread_12vs15, arm_spread_wilcoxon_p_12vs15, arm_posebusters_clashes_of_150
#   of both arms, arm_bound_0of5_sampling_misses (scale12).
FIG2_SUBTITLE = "Lower step_scale raises mean spread {spread_change_pct:+.0f}% ({spread_15:.3f} -> {spread_12:.3f} A; {proteins_higher} proteins; Wilcoxon p={wilcoxon_p:.3f}, Holm-adjusted p=0.10), clashes flat ({clashes_15} vs {clashes_12}/150); {zero_of_5_inputs}/30 bound inputs stay 0/5. Seed 0 only."
# /15: rows of A:cases. Filled in from t2: apo_accurate_of_15 of the two oracle rows and
#   arm_raw_bound_error_pct of both arms (scale15 -> scale12).
FIG2_ORACLE_NOTE = "Apo Oracle jumps {apo_oracle_15}/15 -> {apo_oracle_12}/15 at step_scale 1.2; raw draw error {error_pct_15:.1f}% -> {error_pct_12:.1f}%."
# Filled in: N_BOUND_INPUTS.
FIG2_PANEL_B_TITLE = "B. Per-Input Sampling vs. Selection Landscape (scale 1.2, {n_inputs} Bound Inputs)"
# Filled in: POCKET_CUTOFF_A.
FIG2_PANEL_B_SUBTITLE = "Open diamond = Rank 0 (Boltz conf); filled dot = Oracle best-of-5; vertical dashed line = {cutoff:.1f} A cutoff"

# --- fig3 -----------------------------------------------------------------------------------------
FIG3_TITLE = "Figure 3. Stage 4 Ablations (Exploratory): Apo vs Holo Spread, Cofactor Context, MSA Depth and Oracle Ceiling"
# "not confirmed" and "falsified" (results of tests the upstream study planned in advance): upstream.
FIG3_SUBTITLE = "Cohort B Stage 4 interventions (exploratory: upstream pre-registered tests H-Ctx-1 / H-Init-1 not confirmed, H-Prior falsified); inference-time knobs do not remove the shrinkage on BACE1"
# Filled in: smallest and largest B:stage4_phase2b_q1 n_apo_draws of the plotted targets.
FIG3_APO_LEGEND = "Apo spread (k={k_apo_min}-{k_apo_max})"
# k=5 (samples per ligand-bound input): upstream. Filled in: APO_NEAR_CRYSTAL_MAX_SD.
FIG3_HOLO_LEGEND = "Holo spread (k=5); red = <{near_crystal_sd:.1f} SD prior"
# "H-Ctx-1 not confirmed": upstream.
FIG3_NOTE_TITLE = "Exploratory (INHA + NAD; H-Ctx-1 not confirmed):"
# Filled in from B:stage4_phase2_arms (INHA, ablation_2a_context), arm monomer_matched -> arm
#   context_restored: pose_success_rate x n_scored, n_scored, and pose_success_rate x 100.
FIG3_NOTE_POSE = "Pose success {pose_before}/{n_units} -> {pose_after}/{n_units} ({pose_before_pct:.1f}% -> {pose_after_pct:.1f}%),"
# seed 0: upstream. Filled in: var_ratio_pc1 and n_scored of the context_restored row.
#   The monomer_matched row has var_ratio_pc1 = 0.004, which would print as 0.00.
FIG3_NOTE_VARIANCE = "var_PC1 stays {var_pc1_after:.2f}x (n={n_units} units, seed 0)."
# crystal=1.0: var_PC1 is a ratio to the crystal value. k=15: as in the strategy names (pool_..._k15).
FIG3_PANEL_C_SUBTITLE = "var_PC1 (crystal=1.0) & pair-matched Sr across k=15 strategies"
# 1.0: where the dashed line of panel C is drawn. "on every primary": B:stage4_mitigation_m3_multimsa
#   Sr_matched is lower for pool_centroid_k15 than for msa_full_k5 on its 4 primary targets.
FIG3_PANEL_C_NOTE = "Dashed line = 1.0 (crystal parity). L2 centroid shrinks Sr on every primary."

# --- fig4 -----------------------------------------------------------------------------------------
FIG4_TITLE = "Figure 4. Counterfactual Stress-Tests: Head-vs.-Coordinate Decoupling and the Clash-vs.-Ejection Duality"
# 10 decoys per target: B:stage4_phase3_decoys n_decoys.
# AUROC 0.92-1.00, MAPK1 0.75: B:stage4_phase3_decoys auroc_iptm_cognate_vs_decoy
#   (PPARG 0.92, DOT1L 0.95, GRIA2 0.97, BACE1 1.00; MAPK1 0.75).
# 91-212%: B:stage4_phase3_decoys ratio_decoy_to_cognate_ah x 100 (PPARG 91, DOT1L 98, MAPK1 102,
#   BACE1 212). Not reproduced: GRIA2, which is also plotted, is 28.
# 2 inputs: oof severe_clash_flag = 1, counted per protein and ligand (GRIN1_B and CDK2_A).
FIG4_SUBTITLE = "ipTM separates 10 foreign decoys per target (AUROC 0.92-1.00; MAPK1 0.75) while pocket shift for decoys is 91-212% of cognate; severe clashes (pot OFF) occur in 2 Cohort A inputs"
# 60: B:stage4_phase3_decoys, sum of n_decoys over its 6 targets. The panel draws 5 of them (50 decoys).
FIG4_PANEL_A_SUBTITLE = "Top: Decoy-vs-Cognate pocket shift ratio & ipTM AUROC (60 foreign swaps) | Bottom: M1a gate sweep"
# 4 Primaries: the rows with scope = primary_4 of B:stage4_mitigation_m1_gate_sweep.
# Filled in: IPTM_GATE_LOOSE, IPTM_GATE_SELECTED, and decoy_rejection x 100 at these two cut-offs.
FIG4_SWEEP_TITLE = "M1a ipTM Decoy Gate Sweep (4 Primaries): tau={tau_loose:.2f} rejects {rejected_loose_pct:.0f}%; tau={tau_selected:.2f} rejects {rejected_selected_pct:.0f}%"
FIG4_REJECTION_LEGEND = "Decoy rejection ({rejected_loose_pct:.0f}% @ {tau_loose:.2f} -> {rejected_selected_pct:.0f}% @ {tau_selected:.2f})"
# Filled in: cognate_retention x 100 at IPTM_GATE_SELECTED.
FIG4_RETENTION_LEGEND = "Cognate retention ({kept_selected_pct:.0f}% @ {tau_selected:.2f})"
# No number. "pot" = potentials (see make_fig4). The sentence is a hypothesis of the authors: no
#   experiment here or upstream tests whether the two behaviours have one cause.
FIG4_PANEL_B_SUBTITLE = "Hypothesis (not tested): a stiff backbone prior gives steric overlap (pot OFF) or ejection (pot ON)"
# Filled in: rows of oof.
FIG4_CLASH_BOX_TITLE = "Regime 1: Potentials OFF (Cohort A, {n_samples} Bound Draws) -> Steric Clash"
# Filled in from oof, the samples of FIG4_CLASH_EXAMPLE: number of samples, sum of
#   posebusters_clash_flag, largest max_vdw_overlap_A, smallest and largest ligand_iptm.
FIG4_EXAMPLE_CLASH_NOTE = "GRIN1_B: {example_clashing}/{example_samples} draws clash (up to {example_max_overlap:.2f} A)"
FIG4_EXAMPLE_IPTM_NOTE = "ligand_iptm = {example_iptm_min:.3f}-{example_iptm_max:.3f}"
# "all wrong pocket": oof wrong_pocket is 1 for every sample with severe_clash_flag = 1.
# "in-sample cut-off": the cut-off was chosen on these same samples.
# Filled in: SEVERE_CLASH_OVERLAP_A; oof severe_clash_flag = 1, number of samples and of inputs.
# The text is short on purpose: it must end inside the plot (a longer one ran past the image edge).
FIG4_SEVERE_NOTE = ">={severe_overlap} A: {severe_samples} draws, {severe_inputs} inputs, all wrong (in-sample cut-off)"
# Filled in: oof wrong_pocket over the samples with posebusters_clash_flag = 1 (the plotted dots).
FIG4_SCATTER_KEY = "X: PoseBusters vdW overlap (A) | Y: ligand_iptm | Red = wrong ({clashing_wrong}/{clashing}), Teal = accurate ({clashing_right}/{clashing})"
# Filled in: rows of B:stage4_phase3_push.
FIG4_EJECTION_BOX_TITLE = "Regime 2: Potentials ON (Cohort B Suite 3A, {n_ladders} Ladders) -> Ligand Ejection"
# rho 0.57-0.71: the rho printed in each row of this box (median of B:stage4_phase3_push
#   spearman_step_vs_pocket per target), from INHA_bare 0.57 to BACE1 0.71. Not reproduced: ABL1 is 0.40.
# Filled in: the share of ejected ladders of INHA_bare and of INHA_with_NAD (the bars of these two rows).
FIG4_PUSH_NOTE = "H->Ph push: monotonic direction (rho 0.57-0.71), weak yield; +NAD cuts INHA ejection {inha_bare_ejected_pct:.0f}%->{inha_nad_ejected_pct:.0f}%."

# --- fig5 -----------------------------------------------------------------------------------------
FIG5_TITLE = "Figure 5. Selective Prediction Under Domain Shift (LOPO vs. LOFO) and the ligand_iptm Simpson Paradox"
# "deltas include 0": t10 delta_ci95_lo and delta_ci95_hi of the two contrasts "... minus Boltz conf".
# 4-6 coefficient: the three logistic regressions use 4, 5 and 6 features (warning_evaluation.py).
# 6 non-kinase proteins: SUPERFAMILY_MAP in config.py.
# Filled in: t7 pooled_auroc of risk_ml4_lofo (the 5- and 6-feature models have 0.53 and 0.59).
FIG5_SUBTITLE = "No feature set beats Boltz confidence (paired protein-bootstrap deltas include 0; t10); a 4-6 coefficient model fit on 6 non-kinase proteins (LOFO) does not transfer (AUROC {lofo_auroc:.2f})"
# "lowest pooled AUROC": t7 pooled_auroc of risk_neg_iptm is the lowest of all 12 rows of t7.
# "lowest regret of the 6 scores shown": t7 within_input_top1_regret_A is the lowest of the 6
#   scores plotted in panel B (FIG5_SCATTER_POINTS). Two scores of t7 that are not plotted are
#   lower (risk_ml6_phys_pose_lopo and risk_peer_rmsd), so the text does not say "best".
# Filled in: t7 pooled_auroc of risk_neg_iptm.
FIG5_PANEL_B_SUBTITLE = "ligand_iptm: lowest pooled AUROC ({iptm_auroc:.3f}), yet lowest regret of the 6 scores shown"
# Top 2 / 10: TOP_K_WARNINGS in warning_evaluation.py; a protein has 10 bound samples per arm.
# Filled in: t7 top2_warnings.
FIG5_BUDGET_TITLE = "Equal-Effort Budget (Top 2 / 10 per protein & arm = {n_warnings} warnings):"
# Filled in: t7 top2_tp / top2_warnings of risk_neg_conf, risk_ml4_lopo and risk_severe_clash_plus_conf.
FIG5_BUDGET_COMPARISON = "Boltz conf: {conf_hits} · ML4 (LOPO): {ml4_hits} · Clash+Conf: {gate_hits}"
# /30: bound inputs per arm. Filled in from t7, row risk_neg_iptm: top2_tp / top2_warnings,
#   scale12_bound_acc_of_30 and scale12_med_rmsd_A.
FIG5_BUDGET_IPTM = "ligand_iptm: {iptm_hits}, yet wins scale12 Best-of-5 ({iptm_scale12_accurate}/30, med {iptm_scale12_median:.3f} A)"
# Filled in: count_oracle_catchable(oof), and top2_warnings minus that count.
# "0-error blocks": a block is one protein in one arm. Of the 13 slots, 12 are in the 6 blocks
#   without a wrong sample and 1 is in a block with a single wrong sample.
FIG5_BUDGET_ORACLE = "Oracle catchable max = {catchable} errors; {wasted_slots}/{n_warnings} warning slots fall in 0-error blocks."

# --- fig6 -----------------------------------------------------------------------------------------
# Filled in: rows of oof.
FIG6_TITLE = "Figure 6. Ensemble Spread vs True Pocket Error ({n_samples} Bound Draws) with Descriptive Regime Labels"
# Filled in: rows of oof, and the number of pools in oof (a pool = the 5 samples of one input in one arm).
FIG6_SUBTITLE = "Ensemble spread vs true pocket error for {n_samples} draws; regime labels are descriptive categories of {n_pools} pools, not validated detectors"
# Filled in: the right end of the x axis; a larger spread is drawn at that end.
FIG6_X_LABEL = "Ensemble Disagreement: Peer Pocket C-alpha RMSD (A, clipped at {spread_axis_max:.1f} A)"
# Filled in: B:stage4_mitigation_m1_stability holo_self_floor (PPARG).
FIG6_ANCHOR_LABEL = "self_floor={anchor_spread:.2f} A"

# Callouts: a short line from a group of points to a label, as (line start: spread, error; line
# end: spread, error; colour; label). The positions are in Angstrom and were placed by hand.
# A label must end before the points to its right, so the labels are kept short.
FIG6_CALLOUTS: Tuple[Tuple[float, float, float, float, str, str], ...] = (
    # 9.2-10.1 A: oof own_pocket_rmsd, range over the 10 samples of AURKA with ligand B.
    # 0 clash: oof posebusters_clash_flag of these samples.
    (1.15, 9.55, 1.42, 9.55, C_RED, "AURKA_B (IIIb Permissive: 9.2-10.1 A, 0 clash)"),
    # Filled in: the mean of oof local_pocket_plddt over the 10 samples of HSP90AA1 with ligand B,
    #   then the same for PYL2 with ligand B (in this order). IIIb = permissive collapse: all 5
    #   samples of a pool are wrong and none has a clash (oof posebusters_clash_flag is 0 for both
    #   inputs). The label ends before the dashed 2.0 A line, which would otherwise cross a digit.
    (0.45, 3.26, 0.84, 4.85, C_RED, "HSP90AA1_B & PYL2_B (IIIb: pLDDT {plddt_hsp90aa1_b:.0f} / {plddt_pyl2_b:.0f})"),
    # 1.18 A: oof max_vdw_overlap_A, largest value of GRIN1 with ligand B. IIIa = compressive collapse.
    (0.32, 2.60, 0.84, 3.65, C_PURPLE, "GRIN1_B (IIIa: 1.18 A vdW overlap)"),
    # 0.66 A: oof own_pocket_rmsd of the best sample of MAPK14 with ligand A (arm scale15).
    (1.80, 0.80, 2.08, 1.25, C_AMBER, "MAPK14_A true minority (0.66 A, outvoted)"),
    # r0 = rank 0 (of REN with ligand B, arm scale12). No number.
    (1.23, 1.33, 1.48, 1.70, C_TEAL, "REN_B r0 outlier (rescued)"),
)

# The four cards of the summary panel, as (top edge in pixels, background colour, border colour,
# title, line 1, line 2). None of the numbers in these cards is computed by the code.
# A card is 326 pixels wide, so a line must stay below about 50 characters.
FIG6_REGIME_CARDS: Tuple[Tuple[int, str, str, str, str, str], ...] = (
    # > 2 A: SPREAD_UNSTABLE_ABOVE_A. 3.05 A: B:stage4_mitigation_m1_stability holo_self_floor (PPARG).
    # 1 of 11: flagged_unstable over the 11 rows of that table.
    # Not reproduced: "REN_B outlier". The largest oof peer_pocket_rmsd_median of REN with ligand B is 1.23 A.
    (148, C_BLUE_BG, C_BLUE, "Regime I: Aleatoric Instability (spread > 2 A)",
     "Examples: PPARG (3.05 A), REN_B outlier",
     "Flags PPARG, 1 of 11 (cut-off set on same panel)."),
    # 2/5 true, 3/5 wrong: oof wrong_pocket of MAPK14 with ligand A, arm scale15 (arm scale12 has 1/5 true).
    # n=1 pool: that one pool. "Top ligand_iptm draw is wrong": in that pool the sample with the
    #   highest oof ligand_iptm has wrong_pocket = 1; the two accurate samples are 3rd and 5th of 5.
    (238, C_AMBER_BG, C_AMBER, "Regime II: Bimodal Minority-Mode Trap",
     "Example: MAPK14_A (2/5 true, 3/5 wrong)",
     "Top ligand_iptm draw is wrong here (n=1 pool)."),
    # 0/5: t8 n_accurate_of_5. GRIN1_B, CDK2_A: t8 rows with regime Compressive_Collapse_0of5 in both
    #   arms (arm scale15 has a third such row, EGFR_A).
    # 2 inputs (10 draws): oof severe_clash_flag = 1 (GRIN1_B 9 samples, CDK2_A 1 sample).
    # "all wrong": oof wrong_pocket is 1 for each of these 10 samples.
    (328, C_PURPLE_BG, C_PURPLE, "Regime IIIa: Compressive Collapse (0/5)",
     "Examples: GRIN1_B, CDK2_A (wrong tight pocket)",
     "Severe clash in 2 inputs (10 draws), all wrong."),
    # 0/5: t8 n_accurate_of_5. HSP90AA1_B, AURKA_B, PYL2_B: t8 rows with regime Permissive_Collapse_0of5.
    #   BACE1 is a Cohort B target and has no row in t8.
    # 6 features: ML6_FEATURES in warning_evaluation.py.
    (418, C_RED_BG, C_RED, "Regime IIIb: Permissive Collapse (0/5)",
     "Examples: HSP90AA1_B, AURKA_B, PYL2_B, BACE1",
     "Not flagged by any of the 6 features tested."),
)

# Filled in: POCKET_CUTOFF_A.
FIG6_LEGEND_ACCURATE = "Accurate (<={cutoff:.0f} A)"
FIG6_LEGEND_ERROR = "Clash-free error (>{cutoff:.0f} A)"
# "all error": oof wrong_pocket is 1 for every sample with severe_clash_flag = 1.
# Filled in: SEVERE_CLASH_OVERLAP_A, and the number of inputs with a severe clash in oof.
# "Severe clash" is a PoseBusters clash with at least that overlap; the entry must end before the next one.
FIG6_LEGEND_SEVERE = "Severe clash (>={severe_overlap} A; {severe_inputs} inputs, all error)"
FIG6_LEGEND_MILD = "Mild clash error (<{severe_overlap} A)"

# ==================================================================================================
# End of the hand-written text block.
# ==================================================================================================


# ==================================================================================================
# Helpers used by all figures
# ==================================================================================================

def read_result_table(paths: StudyPaths, file_name: str) -> pd.DataFrame:
    """Read one table that an earlier pipeline step wrote to the tables directory."""
    return pd.read_csv(paths.tables_dir / file_name)


def severe_clash_counts(oof: pd.DataFrame) -> Tuple[int, int]:
    """How many samples have a severe clash, and in how many inputs (protein and ligand) they occur."""
    severe = oof[oof["severe_clash_flag"] == 1]
    return len(severe), severe.groupby(["protein", "state"]).ngroups


def start_figure(height: int, title: str, subtitle: str, title_size: float = 21) -> List[str]:
    """The first parts of a figure: SVG header, bold title line, grey subtitle line."""
    return [
        svg_open(FIGURE_WIDTH, height),
        text(36, 40, title, title_size, C_TEXT, weight=700),
        text(36, 64, subtitle, 13, C_SUB),
    ]


def finish_figure(paths: StudyPaths, name: str, parts: List[str]) -> FigureFiles:
    """Close the SVG and write `name`.svg (and `name`.png) to the figures directory."""
    return save_fig(paths.figures_dir, name, "".join(parts + [SVG_CLOSE]))


def panel_frame(x: int, y: int, width: int, height: int) -> str:
    """The light rounded box that frames one panel of a figure."""
    return rect(x, y, width, height, C_PANEL, rx=10, stroke=C_GRID, stroke_width=1.5)


def panel_title(x: int, y: int, title: str, size: float = 15) -> str:
    """The bold heading of a panel."""
    return text(x, y, title, size, C_TEXT, weight=700)


def legend_swatch(x: int, y: int, height: int, colour: str, label: str, label_x: int, label_y: int) -> List[str]:
    """One legend entry: a small coloured rectangle (12 pixels wide) at (x, y) and its label."""
    return [rect(x, y, 12, height, colour, rx=2), text(label_x, label_y, label, 11, C_TEXT)]


# ==================================================================================================
# Figure 1
# ==================================================================================================

# Panel C, the rows below the pilot row: (label, arm, selector name in t2, bold label).
FIG1_OUTCOME_ROWS: Tuple[Tuple[str, str, str, bool], ...] = (
    ("scale 1.5 rank 0", "scale15", SELECTOR_RANK0, False),
    ("scale 1.2 rank 0", "scale12", SELECTOR_RANK0, False),
    ("scale 1.2 ipTM", "scale12", SELECTOR_IPTM, True),
    ("scale 1.2 ML Risk", "scale12", SELECTOR_ML_RISK, False),
    ("scale 1.2 Oracle*", "scale12", SELECTOR_ORACLE, True),
)
# Panel B has room for this many rows (the 8 primary targets of Cohort B).
FIG1_TARGET_ROWS = 8


def fig1_numbers(primary_targets: pd.DataFrame, t1: pd.DataFrame, t2: pd.DataFrame) -> Numbers:
    """The numbers that fill the {...} parts of the fig1 texts. `t1` is indexed by tier."""
    primary, control = t1.loc["primary"], t1.loc["control"]
    return {
        "n_primary": len(primary_targets),
        "n_positive": int((primary_targets["prho_pred"] > 0).sum()),
        "mean_rho": float(primary["boltz2_prho_atoms_all"]),
        "mean_rho_p": float(primary["boltz2_prho_atoms_all_p"]),
        "rho_minus_plddt": float(primary["boltz2_prho_minus_plddt_all"]),
        "rho_minus_plddt_p": float(primary["boltz2_prho_minus_plddt_all_p"]),
        "mean_plddt_rho": float(primary_targets["prho_plddt"].mean()),
        "both_own_rank0": int(selector_row(t2, "scale15", SELECTOR_RANK0)["both_own_of_15"]),
        "pass_primary": int(primary["boltz2_target_pass"]),
        "pass_control": int(control["boltz2_target_pass"]),
        "n_control": int(control["n_targets"]),
        "fisher_p": float(primary["fisher_primary_vs_control_p"]),
        "n_pdb_entries": int(t1["n_pdb_entries"].sum()),
    }


def fig1_panel_study_parts(numbers: Numbers) -> List[str]:
    """Panel A: three text boxes (Cohort B, Cohort A, the Stage 4 experiments) joined by arrows."""
    parts = [panel_frame(36, 92, 404, 492), panel_title(56, 122, "A. Unified Two-Cohort Architecture")]
    for top, background, border, title, line_1, line_2, line_3 in FIG1_STUDY_BOXES:
        parts.append(rect(54, top, 368, 106, background, rx=8, stroke=border, stroke_width=1.8))
        parts.append(text(66, top + 24, title, 12.2, border, weight=700))
        parts.append(text(66, top + 46, line_1.format(**numbers), 11.0, C_TEXT))
        parts.append(text(66, top + 66, line_2.format(**numbers), 11.0, C_TEXT))
        parts.append(text(66, top + 86, line_3.format(**numbers), 10.6, C_SUB, weight=600))
    for arrow_top in (250, 384):  # a short downward arrow from each box to the next
        parts.append(line(238, arrow_top, 238, arrow_top + 20, C_SLATE, width=2.2))
        parts.append(polygon(f"232,{arrow_top + 16} 244,{arrow_top + 16} 238,{arrow_top + 24}", C_SLATE))

    # The proteins that are in both cohorts; the Cohort B name is added where it differs.
    bridge_names = ", ".join(a if a == b else f"{a} ({b})" for a, b in BRIDGE_TARGETS)
    parts.append(text(56, 544, f"{len(BRIDGE_TARGETS)} Shared Bridge Proteins:", 11.5, C_TEXT, weight=700))
    parts.append(text(56, 563, bridge_names, 11.5, C_SUB))
    return parts


def fig1_panel_residue_bars(primary_targets: pd.DataFrame, numbers: Numbers) -> List[str]:
    """Panel B: per primary Cohort B target, the partial rho of Boltz-2 (teal bar) and of pLDDT (grey bar).

    Partial rho is a rank correlation over the pocket residues of one target: do the residues
    that Boltz-2 moves between ligands also move between the crystal structures? The grey bar
    asks the same of the per-residue confidence pLDDT, as a baseline.
    """
    parts = [
        panel_frame(465, 92, 415, 492),
        panel_title(485, 122, "B. Micro Scale: Local Residue Sensitivity"),
        text(485, 142, FIG1_PANEL_B_SUBTITLE.format(**numbers), 11.5, C_SUB),
    ]
    bar_left, bar_right = 560, 845  # pixel x of rho = 0 and of rho = 1
    first_row_y, row_height = 175, 42
    axis_bottom = first_row_y + FIG1_TARGET_ROWS * row_height

    def x_of(rho: float) -> float:
        """Pixel x of a partial rho value."""
        return bar_left + rho * (bar_right - bar_left)

    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        parts.append(line(f1(x_of(tick)), first_row_y - 10, f1(x_of(tick)), axis_bottom, C_GRID, width=1))
        parts.append(text(f1(x_of(tick)), axis_bottom + 18, f"{tick:.2f}", 11, C_MUTED, anchor="middle"))
    # Dashed line at the mean partial rho of the plotted targets (the value printed in t1).
    mean_x = x_of(numbers["mean_rho"])
    parts.append(line(f1(mean_x), first_row_y - 12, f1(mean_x), axis_bottom, C_TEAL, width=1.8, dash="5,4"))
    parts.append(text(f1(mean_x + 4), first_row_y - 16, FIG1_MEAN_LABEL.format(**numbers), 11, C_TEAL, weight=700))

    for row, (_, target) in enumerate(primary_targets.iterrows()):
        y = first_row_y + row * row_height
        rho_boltz = float(target["prho_pred"])
        plddt_width = max(0.0, float(target["prho_plddt"])) * (bar_right - bar_left)
        boltz_width = max(0.0, rho_boltz) * (bar_right - bar_left)
        parts.append(rect(bar_left, y + 18, f1(plddt_width), 10, C_AXIS, rx=2))
        parts.append(rect(bar_left, y + 4, f1(boltz_width), 13, C_TEAL, rx=2))
        parts.append(text(bar_left - 8, y + 18, target["target"], 12, C_TEXT, weight=600, anchor="end"))
        parts.append(text(f1(bar_left + boltz_width + 6), y + 15, f"{rho_boltz:.2f}", 11, C_TEAL, weight=700))

    parts.append(rect(495, 546, 14, 10, C_TEAL, rx=2))
    parts.append(text(515, 555, FIG1_BOLTZ_LEGEND.format(**numbers), 11.5, C_TEXT))
    parts.append(rect(495, 564, 14, 10, C_AXIS, rx=2))
    parts.append(text(515, 573, FIG1_PLDDT_LEGEND.format(**numbers), 11.5, C_SUB))
    return parts


def fig1_outcome_bar(y: int, own: int, same: int, swap: int) -> List[str]:
    """One stacked bar of panel C: how many of the 15 proteins fall into each of the three outcomes."""
    bar_left, bar_width = 1045, 218
    own_width = bar_width * own / N_COHORT_A_PROTEINS
    same_width = bar_width * same / N_COHORT_A_PROTEINS
    swap_width = bar_width * swap / N_COHORT_A_PROTEINS
    same_left = bar_left + own_width
    swap_left = bar_left + own_width + same_width

    parts = [rect(f1(bar_left), y + 2, f1(own_width), 24, C_TEAL), rect(f1(same_left), y + 2, f1(same_width), 24, C_RED)]
    if swap > 0:
        parts.append(rect(f1(swap_left), y + 2, f1(swap_width), 24, C_PURPLE))
    # The count is printed in white in the middle of each segment that is not empty.
    for count, left, width in ((own, bar_left, own_width), (same, same_left, same_width), (swap, swap_left, swap_width)):
        if count > 0:
            parts.append(text(f1(left + width / 2), y + 18, count, 11, "white", weight=700, anchor="middle"))
    return parts


def fig1_panel_two_ligand_outcomes(t2: pd.DataFrame, numbers: Numbers) -> List[str]:
    """Panel C: for each way of picking a sample, the outcome over the 15 Cohort A proteins.

    Every protein has two ligand-bound inputs, A and B. "Both own": the picked sample of each
    input is nearer to its own crystal structure. "Collapsed": both picked samples are nearer
    to the same crystal structure. "Swap": each is nearer to the other one (or a tie).
    """
    parts = [
        panel_frame(904, 92, 380, 492),
        panel_title(924, 122, "C. Macro Scale: State-Switching Collapse"),
        text(924, 142, FIG1_PANEL_C_SUBTITLE, 11.5, C_SUB),
    ]
    rows: List[Tuple[str, int, int, int, bool]] = [(*FIG1_PILOT_ROW, False)]
    for label, arm, selector, bold in FIG1_OUTCOME_ROWS:
        counts = selector_row(t2, arm, selector)
        own, same, swap = (int(counts[column]) for column in ("both_own_of_15", "both_same_of_15", "swap_or_tie_of_15"))
        rows.append((label, own, same, swap, bold))

    label_right, first_row_y, row_height = 1035, 182, 52
    for row, (label, own, same, swap, bold) in enumerate(rows):
        y = first_row_y + row * row_height
        if row == len(rows) - 1:  # a dashed rule above the last row, the oracle
            parts.append(line(924, y - 10, 1264, y - 10, C_AXIS, dash="4,3"))
        parts.append(text(label_right, y + 18, label, 11.5, C_TEXT, weight=700 if bold else 500, anchor="end"))
        parts += fig1_outcome_bar(y, own, same, swap)

    legend = ((926, C_TEAL, "Both Own (A/B)"), (1046, C_RED, "Collapsed (A/A or B/B)"), (1200, C_PURPLE, "Swap"))
    for x, colour, label in legend:
        parts += legend_swatch(x, 514, 12, colour, label, x + 16, 524)
    parts.append(text(926, 550, "*Crystal oracle is retrospective upper bound (not usable).", 11, C_SUB))
    parts.append(text(926, 568, FIG1_VERDICT_NOTE.format(**numbers), 11, C_RED, weight=600))
    return parts


def make_fig1(paths: StudyPaths) -> FigureFiles:
    """Figure 1: parts of the study (A), per-residue agreement in Cohort B (B), two-ligand outcomes in Cohort A (C)."""
    per_residue = cohort_b_table(paths, "stage3_q2_per_residue.csv")
    is_plotted = (
        (per_residue["atoms"] == "all") & (per_residue["variant"] == "ident_matched") & (per_residue["tier"] == "primary")
    )
    primary_targets = per_residue[is_plotted].sort_values("prho_pred", ascending=True)
    t1 = read_result_table(paths, T1_CSV).set_index("tier")
    t2 = read_result_table(paths, T2_CSV)
    numbers = fig1_numbers(primary_targets, t1, t2)

    parts = start_figure(620, FIG1_TITLE, FIG1_SUBTITLE.format(**numbers))
    parts += fig1_panel_study_parts(numbers)
    parts += fig1_panel_residue_bars(primary_targets, numbers)
    parts += fig1_panel_two_ligand_outcomes(t2, numbers)
    return finish_figure(paths, "fig1_study_architecture_and_paradox", parts)


# ==================================================================================================
# Figure 2
# ==================================================================================================

# Panel A, top to bottom: (arm, selector name in t2, label, bar colour, bold label).
FIG2_SELECTOR_ROWS: Tuple[Tuple[str, str, str, str, bool], ...] = (
    ("scale15", SELECTOR_RANK0, "scale 1.5 · Rank 0 (Conf)", C_TEAL, False),
    ("scale15", SELECTOR_IPTM, "scale 1.5 · Ligand ipTM", C_AMBER, False),
    ("scale15", SELECTOR_ML_RISK, "scale 1.5 · ML Risk (LOPO)", C_BLUE, False),
    ("scale12", SELECTOR_RANK0, "scale 1.2 · Rank 0 (Conf)", C_TEAL, False),
    ("scale12", SELECTOR_IPTM, "scale 1.2 · Ligand ipTM", C_AMBER, True),
    ("scale12", SELECTOR_ML_RISK, "scale 1.2 · ML Risk (LOPO)", C_BLUE, False),
    ("scale15", SELECTOR_ORACLE, "scale 1.5 · Crystal Oracle*", C_SLATE, False),
    ("scale12", SELECTOR_ORACLE, "scale 1.2 · Crystal Oracle*", C_SLATE, True),
)
# A dashed rule is drawn above this row: it separates the two oracle rows from the usable selectors.
FIG2_FIRST_ORACLE_ROW = 6

# Panel B: the colour of each regime of t8, and the legend as (pixel x, regime, label).
# A regime describes the 5 samples of one input: rank 0 accurate; rank 0 wrong although an
# accurate sample exists ("selection miss"); or all 5 wrong, with clashes ("compressive") or
# without ("permissive"). See warning_evaluation.py.
REGIME_COLOURS: Dict[str, str] = {
    REGIME_RANK0_ACCURATE: C_TEAL,
    REGIME_SELECTION_MISS: C_AMBER,
    REGIME_COMPRESSIVE: C_PURPLE,
    REGIME_PERMISSIVE: C_RED,
}
FIG2_REGIME_LEGEND: Tuple[Tuple[int, str, str], ...] = (
    (618, REGIME_RANK0_ACCURATE, "Rank-0 Accurate"),
    (768, REGIME_SELECTION_MISS, "Selection Miss"),
    (908, REGIME_COMPRESSIVE, "Compressive Clash 0/5"),
    (1088, REGIME_PERMISSIVE, "Permissive 0/5"),
)


def fig2_numbers(t2: pd.DataFrame) -> Numbers:
    """The numbers that fill the {...} parts of the fig2 texts.

    The `arm_...` columns of t2 describe a whole arm and are repeated on every row of that arm,
    so they are taken from the rank-0 rows. "Spread" is the mean distance between the pockets
    of the 5 samples of one input.
    """
    arm_15, arm_12 = selector_row(t2, "scale15", SELECTOR_RANK0), selector_row(t2, "scale12", SELECTOR_RANK0)
    oracle_15, oracle_12 = selector_row(t2, "scale15", SELECTOR_ORACLE), selector_row(t2, "scale12", SELECTOR_ORACLE)
    spread_15 = float(arm_15["arm_mean_peer_pocket_rmsd_A"])
    spread_12 = float(arm_12["arm_mean_peer_pocket_rmsd_A"])
    return {
        "spread_15": spread_15,
        "spread_12": spread_12,
        "spread_change_pct": 100.0 * (spread_12 / spread_15 - 1.0),
        "proteins_higher": arm_12["arm_proteins_higher_spread_12vs15"],
        "wilcoxon_p": float(arm_12["arm_spread_wilcoxon_p_12vs15"]),
        "clashes_15": int(arm_15["arm_posebusters_clashes_of_150"]),
        "clashes_12": int(arm_12["arm_posebusters_clashes_of_150"]),
        "zero_of_5_inputs": int(arm_12["arm_bound_0of5_sampling_misses"]),
        "apo_oracle_15": int(oracle_15["apo_accurate_of_15"]),
        "apo_oracle_12": int(oracle_12["apo_accurate_of_15"]),
        "error_pct_15": float(arm_15["arm_raw_bound_error_pct"]),
        "error_pct_12": float(arm_12["arm_raw_bound_error_pct"]),
        "n_inputs": N_BOUND_INPUTS,
        "cutoff": POCKET_CUTOFF_A,
    }


def fig2_panel_selectors(t2: pd.DataFrame, numbers: Numbers) -> List[str]:
    """Panel A: one bar per way of picking a sample: how many of the 30 bound inputs get an accurate pocket."""
    parts = [panel_frame(36, 88, 540, 620), panel_title(56, 118, "A. Bound Pocket Accuracy (/30) & Median RMSD")]
    bar_left, bar_width = 278, 220  # the full bar width stands for 30 of 30 inputs
    first_row_y, row_height = 154, 62
    n_rows = len(FIG2_SELECTOR_ROWS)
    for tick in (0, 10, 20, 30):
        tick_x = f1(bar_left + bar_width * tick / N_BOUND_INPUTS)
        parts.append(line(tick_x, first_row_y - 14, tick_x, first_row_y + n_rows * row_height - 16, C_GRID, width=1))
        parts.append(text(tick_x, first_row_y + n_rows * row_height, f"{tick}/30", 11, C_MUTED, anchor="middle"))

    for row, (arm, selector, label, colour, bold) in enumerate(FIG2_SELECTOR_ROWS):
        result = selector_row(t2, arm, selector)
        y = first_row_y + row * row_height
        if row == FIG2_FIRST_ORACLE_ROW:
            parts.append(line(56, y - 14, 554, y - 14, C_AXIS, dash="4,3"))
        n_accurate = int(result["bound_accurate_of_30"])
        median_rmsd = float(result["bound_median_rmsd_A"])
        both_own = int(result["both_own_of_15"])
        width = bar_width * n_accurate / N_BOUND_INPUTS
        opacity = 0.65 if selector == SELECTOR_ORACLE else 0.92  # the oracle is not a usable selector: drawn paler
        parts.append(text(bar_left - 12, y + 16, label, 12, C_TEXT, weight=700 if bold else 500, anchor="end"))
        parts.append(rect(bar_left, y, f1(width), 24, colour, rx=4, opacity=opacity))
        parts.append(text(f1(bar_left + width + 8), y + 16, f"{n_accurate}/30", 11.5, C_TEXT, weight=700))
        parts.append(text(bar_left, y + 39, f"med RMSD {median_rmsd:.2f} A · both_own {both_own}/15", 10.8, C_SUB))

    parts.append(text(56, 676, FIG2_ORACLE_NOTE.format(**numbers), 11, C_SUB))
    parts.append(text(56, 694, "*Retrospective crystal oracle kept separate from prediction-time selectors.", 11, C_SUB))
    return parts


def fig2_panel_inputs(scale12_inputs: pd.DataFrame, numbers: Numbers) -> List[str]:
    """Panel B: per bound input of arm scale12, the error of the rank-0 sample (diamond) and of the best of 5 (dot)."""
    parts = [
        panel_frame(598, 88, 686, 620),
        panel_title(618, 118, FIG2_PANEL_B_TITLE.format(**numbers)),
        text(618, 138, FIG2_PANEL_B_SUBTITLE.format(**numbers), 11.5, C_SUB),
    ]
    sorted_inputs = scale12_inputs.sort_values(
        ["oracle_best_rmsd_A", "rank0_rmsd_A"], ascending=[False, False]
    ).reset_index(drop=True)
    axis_left, axis_right = 746, 1256
    first_row_y, row_height = 158, 16.8
    axis_max = 10.2  # Angstrom at the right end of the axis; a larger error is drawn at that end
    axis_bottom = first_row_y + N_BOUND_INPUTS * row_height

    def x_of(rmsd: float) -> float:
        """Pixel x of a pocket error in Angstrom."""
        return axis_left + min(rmsd, axis_max) / axis_max * (axis_right - axis_left)

    for tick in (0, 2, 4, 6, 8, 10):
        is_cutoff = tick == POCKET_CUTOFF_A  # the 2.0 A line between an accurate and a wrong pocket
        parts.append(line(f1(x_of(tick)), first_row_y - 6, f1(x_of(tick)), axis_bottom + 2,
                          C_RED if is_cutoff else C_GRID, width=1.8 if is_cutoff else 1, dash="5,3" if is_cutoff else None))
        parts.append(text(f1(x_of(tick)), axis_bottom + 18, f"{tick} A", 11, C_RED if is_cutoff else C_MUTED, anchor="middle"))

    diamond = 4.2  # half the width and height of the rank-0 diamond, in pixels
    for row, (_, pool) in enumerate(sorted_inputs.iterrows()):
        # y is not rounded here: the published SVG has the full value, e.g. 315.20000000000005.
        y = first_row_y + row * row_height + 6
        colour = REGIME_COLOURS[str(pool["regime"])]
        rank0_x = x_of(float(pool["rank0_rmsd_A"]))
        best_x = x_of(float(pool["oracle_best_rmsd_A"]))
        label_colour = colour if pool["regime"] != REGIME_RANK0_ACCURATE else C_TEXT
        input_name = f"{pool['protein']}_{pool['state']}"
        parts.append(text(axis_left - 8, y + 4, input_name, 10.2, label_colour, weight=600, anchor="end"))
        parts.append(line(f1(best_x), y, f1(rank0_x), y, colour, width=2.0))
        parts.append(circle(f1(best_x), y, 4.0, colour))
        corners = (
            f"{f1(rank0_x)},{f1(y - diamond)} {f1(rank0_x + diamond)},{f1(y)} "
            f"{f1(rank0_x)},{f1(y + diamond)} {f1(rank0_x - diamond)},{f1(y)}"
        )
        parts.append(polygon(corners, "white", stroke=colour, stroke_width=1.6))

    for x, regime, label in FIG2_REGIME_LEGEND:
        n_inputs = int((scale12_inputs["regime"] == regime).sum())
        parts.append(circle(x + 5, 692, 4.5, REGIME_COLOURS[regime]))
        parts.append(text(x + 14, 696, f"{label} ({n_inputs})", 11, C_TEXT, weight=600))
    return parts


def make_fig2(paths: StudyPaths) -> FigureFiles:
    """Figure 2: accuracy of each way to pick a sample (A) and the error of every bound input in arm scale12 (B)."""
    t2 = read_result_table(paths, T2_CSV)
    t8 = read_result_table(paths, T8_CSV)
    scale12_inputs = t8[t8["arm"] == "scale12"]
    numbers = fig2_numbers(t2)

    parts = start_figure(740, FIG2_TITLE, FIG2_SUBTITLE.format(**numbers))
    parts += fig2_panel_selectors(t2, numbers)
    parts += fig2_panel_inputs(scale12_inputs, numbers)
    return finish_figure(paths, "fig2_matched_triple_sde_and_support", parts)


# ==================================================================================================
# Figure 3
# ==================================================================================================

# Panel B: the three targets whose missing partner molecule was added back to the input, as
# (target, what was added, pixel x of its group of bars).
FIG3_CONTEXT_TARGETS: Tuple[Tuple[str, str, int], ...] = (
    ("INHA", "+NAD", 516),
    ("IDH1", "+NDP+dimer", 630),
    ("AKR1B1", "+NDP", 744),
)
# The target that the note box of panel B describes; its third bar is drawn in red.
FIG3_NOTE_TARGET = "INHA"

# Panel C: the ways of using several MSAs (sets of related protein sequences given to Boltz-2), as
# (strategy name in the table, label, bar colour). k is the number of samples per input.
FIG3_STRATEGIES: Tuple[Tuple[str, str, str], ...] = (
    ("msa_full_k5", "msa_full (k=5)", C_AXIS),
    ("pool_centroid_k15", "L2 centroid (k=15)", C_AMBER),
    ("pool_best_iptm_k15", "pool best_ipTM (k=15)", C_TEAL),
    ("pool_oracle_k15", "pool Oracle* (k=15)", C_PURPLE),
)
# Panel C: one block of bars per target, as (target, top edge in pixels, column to plot, heading).
FIG3_STRATEGY_BLOCKS: Tuple[Tuple[str, int, str, str], ...] = (
    ("GRIA2", 182, "var_ratio_pc1", "GRIA2 (var_PC1; within run drift)"),
    ("BACE1", 322, "Sr_matched", "BACE1 (pair-matched Sr)"),
    ("DOT1L", 458, "spread_skill_ratio", "DOT1L (Calibration: s/s)"),
)


def fig3_numbers(primary_targets: pd.DataFrame, context_arms: pd.DataFrame) -> Numbers:
    """The numbers that fill the {...} parts of the fig3 texts (the note box is about FIG3_NOTE_TARGET)."""
    of_target = context_arms[context_arms["target"] == FIG3_NOTE_TARGET].set_index("arm")
    before, after = of_target.loc["monomer_matched"], of_target.loc["context_restored"]
    n_units = int(after["n_scored"])
    return {
        "k_apo_min": int(primary_targets["n_apo_draws"].min()),
        "k_apo_max": int(primary_targets["n_apo_draws"].max()),
        "near_crystal_sd": APO_NEAR_CRYSTAL_MAX_SD,
        "n_units": n_units,
        "pose_before": round(float(before["pose_success_rate"]) * n_units),
        "pose_after": round(float(after["pose_success_rate"]) * n_units),
        "pose_before_pct": 100.0 * float(before["pose_success_rate"]),
        "pose_after_pct": 100.0 * float(after["pose_success_rate"]),
        "var_pc1_after": float(after["var_ratio_pc1"]),
    }


def fig3_panel_apo_holo_spread(primary_targets: pd.DataFrame, numbers: Numbers) -> List[str]:
    """Panel A: per primary target, the spread of the predictions without (blue) and with the ligand (teal).

    The number at the right is the distance of the ligand-free (apo) predictions from the
    ligand-bound crystal structures along PC1, in standard deviations of those crystals.
    It is red when it is below APO_NEAR_CRYSTAL_MAX_SD.
    """
    parts = [
        panel_frame(36, 90, 414, 496),
        panel_title(54, 120, "A. Holo-Prior Bias & Variance Quenching", size=14.5),
        text(54, 139, "Apo vs. Holo self-spread (A) & apo centroid distance to holo PC1", 11.2, C_SUB),
    ]
    bar_left, bar_width = 122, 236
    first_row_y, row_height, n_rows = 166, 46, 8
    axis_max = 3.8  # Angstrom at the right end of the bars
    for tick in (0, 1, 2, 3):
        tick_x = f1(bar_left + bar_width * tick / axis_max)
        parts.append(line(tick_x, first_row_y - 8, tick_x, first_row_y + n_rows * row_height - 6, C_GRID))
        parts.append(text(tick_x, first_row_y + n_rows * row_height + 12, f"{tick} A", 10.5, C_MUTED, anchor="middle"))

    for row, (_, target) in enumerate(primary_targets.iterrows()):
        y = first_row_y + row * row_height
        apo_spread = float(target["apo_self_floor"])
        holo_spread = float(target["holo_self_floor"])
        distance_sd = float(target["apo_ensemble_to_xtal_pc1_z"])
        parts.append(text(bar_left - 8, y + 18, target["target"], 11.5, C_TEXT, weight=600, anchor="end"))
        parts.append(rect(bar_left, y + 3, f1(bar_width * apo_spread / axis_max), 11, C_BLUE, rx=2))
        parts.append(rect(bar_left, y + 16, f1(bar_width * holo_spread / axis_max), 11, C_TEAL, rx=2))
        distance_colour = C_RED if distance_sd < APO_NEAR_CRYSTAL_MAX_SD else C_SLATE
        parts.append(text(372, y + 18, f"{distance_sd:.2f} SD", 10.8, distance_colour, weight=700))
    parts.append(text(366, first_row_y - 12, "PC1 z (1-D)", 10.5, C_SUB, weight=700))
    parts += legend_swatch(54, 556, 10, C_BLUE, FIG3_APO_LEGEND.format(**numbers), 72, 565)
    parts += legend_swatch(206, 556, 10, C_TEAL, FIG3_HOLO_LEGEND.format(**numbers), 224, 565)
    return parts


def fig3_panel_context(context_arms: pd.DataFrame, numbers: Numbers) -> List[str]:
    """Panel B: per target, how often the ligand is placed correctly before and after a partner molecule is added.

    The third bar is var_PC1 after the addition: how much of the real pocket movement the
    predictions show (100% = as much as the crystal structures).
    """
    parts = [
        panel_frame(472, 90, 364, 496),
        panel_title(488, 120, "B. Cofactor Context: Pose vs Backbone", size=13.5),
        text(490, 139, "Restoring +NAD / +NDP+homodimer (Phase 2A)", 11.2, C_SUB),
    ]
    axis_top, axis_bottom = 190, 440  # pixel y of 100% and of 0%
    for tick in (0, 25, 50, 75, 100):
        tick_y = axis_bottom - (axis_bottom - axis_top) * tick / 100.0
        parts.append(line(504, f1(tick_y), 820, f1(tick_y), C_GRID))
        parts.append(text(498, f1(tick_y + 4), f"{tick}%", 10.5, C_MUTED, anchor="end"))

    for target, added, group_x in FIG3_CONTEXT_TARGETS:
        before = context_arms[(context_arms["arm"] == "monomer_matched") & (context_arms["target"] == target)].iloc[0]
        after = context_arms[(context_arms["arm"] == "context_restored") & (context_arms["target"] == target)].iloc[0]
        bars = (
            (float(before["pose_success_rate"]) * 100.0, C_AXIS),
            (float(after["pose_success_rate"]) * 100.0, C_BLUE),
            (float(after["var_ratio_pc1"]) * 100.0, C_RED if target == FIG3_NOTE_TARGET else C_TEAL),
        )
        for position, (percent, colour) in enumerate(bars):
            height = max(2.0, (axis_bottom - axis_top) * min(percent, 100.0) / 100.0)  # at least 2 pixels, so 0% stays visible
            x = group_x + position * 24
            parts.append(rect(x, f1(axis_bottom - height), 20, f1(height), colour, rx=2))
            parts.append(text(x + 10, f1(axis_bottom - height - 5), f"{percent:.0f}%", 9.5,
                              colour if colour != C_AXIS else C_SUB, weight=700, anchor="middle"))
        parts.append(text(group_x + 34, axis_bottom + 18, target, 12, C_TEXT, weight=700, anchor="middle"))
        parts.append(text(group_x + 34, axis_bottom + 34, f"({added})", 10.5, C_SUB, anchor="middle"))

    parts.append(rect(492, 496, 324, 72, C_RED_BG, rx=6, stroke=C_RED, stroke_width=1.2))
    parts.append(text(504, 516, FIG3_NOTE_TITLE, 11.5, C_RED, weight=700))
    parts.append(text(504, 534, FIG3_NOTE_POSE.format(**numbers), 11, C_TEXT))
    parts.append(text(504, 551, FIG3_NOTE_VARIANCE.format(**numbers), 11, C_TEXT))
    return parts


def fig3_panel_msa_strategies(multi_msa: pd.DataFrame) -> List[str]:
    """Panel C: for three targets, one bar per MSA strategy. 1.0 (dashed line) means equal to the crystal structures."""
    parts = [
        panel_frame(858, 90, 426, 496),
        panel_title(876, 120, "C. Multi-MSA Pooling vs. L2 Centroid vs. Oracle", size=14.5),
        text(876, 139, FIG3_PANEL_C_SUBTITLE, 11.2, C_SUB),
    ]
    bar_left, full_width = 964, 290
    axis_max = 1.25  # value at the right end of the bars; a larger value is drawn at that length

    def width_of(value: float) -> float:
        """Bar length in pixels of a plotted value."""
        return full_width * min(value, axis_max) / axis_max

    for target, top, metric, heading in FIG3_STRATEGY_BLOCKS:
        parts.append(text(876, top - 8, heading, 12, C_TEXT, weight=700))
        parity_x = f1(bar_left + width_of(1.0))
        parts.append(line(parity_x, top, parity_x, top + 92, C_SLATE, dash="3,3"))
        for position, (strategy, label, colour) in enumerate(FIG3_STRATEGIES):
            found = multi_msa[(multi_msa["target"] == target) & (multi_msa["strategy"] == strategy)]
            if found.empty or pd.isna(found.iloc[0][metric]):
                continue  # this strategy has no value in this column: no bar
            value = float(found.iloc[0][metric])
            y = top + position * 22
            parts.append(text(bar_left - 8, y + 13, label, 10.2, C_SUB, anchor="end"))
            parts.append(rect(bar_left, y + 2, f1(width_of(value)), 14, colour, rx=2))
            parts.append(text(f1(bar_left + width_of(value) + 6), y + 13, f"{value:.2f}", 10.5, C_TEXT, weight=700))
    parts.append(text(876, 566, FIG3_PANEL_C_NOTE, 10.0, C_SUB))
    return parts


def make_fig3(paths: StudyPaths) -> FigureFiles:
    """Figure 3: three Cohort B experiments: no ligand (A), a missing partner molecule added (B), several MSAs (C)."""
    apo_vs_holo = cohort_b_table(paths, "stage4_phase2b_q1.csv")
    is_primary = apo_vs_holo["tier"] == "primary"
    primary_targets = apo_vs_holo[is_primary].sort_values("apo_ensemble_to_xtal_pc1_z", ascending=True)
    all_arms = cohort_b_table(paths, "stage4_phase2_arms.csv")
    context_arms = all_arms[all_arms["ablation"] == "ablation_2a_context"]
    multi_msa = cohort_b_table(paths, "stage4_mitigation_m3_multimsa.csv")
    numbers = fig3_numbers(primary_targets, context_arms)

    parts = start_figure(620, FIG3_TITLE, FIG3_SUBTITLE, title_size=19.5)
    parts += fig3_panel_apo_holo_spread(primary_targets, numbers)
    parts += fig3_panel_context(context_arms, numbers)
    parts += fig3_panel_msa_strategies(multi_msa)
    return finish_figure(paths, "fig3_causal_trunk_localization_and_oracle_wall", parts)


# ==================================================================================================
# Figure 4
# ==================================================================================================

# Panel A, top: this target of the decoy table is not drawn (a rigid control; the panel has 5 rows).
FIG4_DECOY_TARGET_NOT_DRAWN = "PKM2"
# Right end of the decoy bars: a decoy/cognate ratio of 2.25; a larger ratio is drawn at that length.
FIG4_RATIO_AXIS_MAX = 2.25
# Panel A, bottom: the cut-offs (tau) of the ipTM filter that are drawn, left to right and evenly
# spaced, and the positions in this list that get a tick label (the others would overlap).
FIG4_SWEEP_TAUS = [0.70, 0.80, 0.85, 0.90, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98]
FIG4_SWEEP_LABELLED_POSITIONS = (0, 1, 3, 5, 7, 8, 9)
# Panel B, top: the input (protein, ligand) that the two red notes in the scatter plot describe.
FIG4_CLASH_EXAMPLE = ("GRIN1", "B")
# Panel B, top: axis ranges of the scatter plot. Overlap 0..1.25 A; ligand ipTM 0.75..1.02.
# A value outside a range is drawn at the end of the axis.
FIG4_OVERLAP_AXIS_MAX_A = 1.25
FIG4_IPTM_AXIS_MIN = 0.75
FIG4_IPTM_AXIS_SPAN = 0.27


def ejection_by_target(push: pd.DataFrame) -> pd.DataFrame:
    """Per target of the push test: median rank correlation (med_rho) and the share of ejected ligands in percent.

    In the push test a ligand is made larger step by step (a "ladder"). `spearman_step_vs_pocket`
    says whether the predicted pocket moves more with every step; `ejected` marks a ladder in
    which Boltz-2 put the ligand outside the pocket instead.
    """
    return push.groupby("target", sort=True).agg(
        med_rho=("spearman_step_vs_pocket", "median"),
        eject_pct=("ejected", lambda s: 100.0 * s.mean()),
    ).reset_index()


def fig4_numbers(gate_sweep: pd.DataFrame, oof: pd.DataFrame, push: pd.DataFrame, ejection: pd.DataFrame) -> Numbers:
    """The numbers that fill the {...} parts of the fig4 texts."""
    at_loose = gate_sweep[gate_sweep["threshold"] == IPTM_GATE_LOOSE].iloc[0]
    at_selected = gate_sweep[gate_sweep["threshold"] == IPTM_GATE_SELECTED].iloc[0]
    protein, ligand = FIG4_CLASH_EXAMPLE
    example = oof[(oof["protein"] == protein) & (oof["state"] == ligand)]
    clashing = oof[oof["posebusters_clash_flag"] == 1]
    n_clashing_wrong = int(clashing["wrong_pocket"].sum())
    severe_samples, severe_inputs = severe_clash_counts(oof)
    ejected_pct = ejection.set_index("target")["eject_pct"]
    return {
        "tau_loose": IPTM_GATE_LOOSE,
        "tau_selected": IPTM_GATE_SELECTED,
        "rejected_loose_pct": 100.0 * float(at_loose["decoy_rejection"]),
        "rejected_selected_pct": 100.0 * float(at_selected["decoy_rejection"]),
        "kept_selected_pct": 100.0 * float(at_selected["cognate_retention"]),
        "n_samples": len(oof),
        "example_samples": len(example),
        "example_clashing": int(example["posebusters_clash_flag"].sum()),
        "example_max_overlap": float(example["max_vdw_overlap_A"].max()),
        "example_iptm_min": float(example["ligand_iptm"].min()),
        "example_iptm_max": float(example["ligand_iptm"].max()),
        "severe_overlap": SEVERE_CLASH_OVERLAP_A,
        "severe_samples": severe_samples,
        "severe_inputs": severe_inputs,
        "clashing": len(clashing),
        "clashing_wrong": n_clashing_wrong,
        "clashing_right": len(clashing) - n_clashing_wrong,
        "n_ladders": len(push),
        "inha_bare_ejected_pct": float(ejected_pct["INHA_bare"]),
        "inha_nad_ejected_pct": float(ejected_pct["INHA_with_NAD"]),
    }


def fig4_decoy_bars(decoys: pd.DataFrame) -> List[str]:
    """Top of panel A: per target, how far a foreign ligand (decoy) moves the pocket, relative to the real ligand.

    A ratio near 1 (red dashed line) means that Boltz-2 reshapes the pocket for a ligand that
    does not bind as much as for the one that does. AUROC: how well ligand ipTM tells the two apart.
    """
    drawn = decoys[decoys["target"] != FIG4_DECOY_TARGET_NOT_DRAWN].sort_values("ratio_decoy_to_cognate_ah", ascending=False)
    bar_left, full_width = 148, 300
    first_row_y, row_height, n_rows = 166, 36, 5
    parts = []
    for tick in (0.0, 0.5, 1.0, 1.5, 2.0):
        tick_x = f1(bar_left + full_width * tick / FIG4_RATIO_AXIS_MAX)
        is_parity = tick == 1.0
        parts.append(line(tick_x, first_row_y - 6, tick_x, first_row_y + n_rows * row_height - 4,
                          C_RED if is_parity else C_GRID, dash="4,3" if is_parity else ""))
        parts.append(text(tick_x, first_row_y + n_rows * row_height + 12, f"{tick:.1f}x", 10.5, C_MUTED, anchor="middle"))

    for row, (_, target) in enumerate(drawn.iterrows()):
        y = first_row_y + row * row_height
        ratio = float(target["ratio_decoy_to_cognate_ah"])
        auroc = float(target["auroc_iptm_cognate_vs_decoy"])
        decoy_iptm = float(target["med_decoy_iptm"])
        colour = C_TEAL if target["target"] == T5_DECOY_LOWEST_RATIO_TARGET else C_RED
        width = full_width * min(ratio, FIG4_RATIO_AXIS_MAX) / FIG4_RATIO_AXIS_MAX
        parts.append(text(bar_left - 10, y + 16, target["target"], 11.5, C_TEXT, weight=700, anchor="end"))
        parts.append(rect(bar_left, y + 3, f1(width), 18, colour, rx=3, opacity=0.88))
        parts.append(text(f1(bar_left + width + 6), y + 16, f"{ratio:.2f}x", 10.8, colour, weight=700))
        parts.append(text(514, y + 16, f"AUROC {auroc:.2f} (ipTM {decoy_iptm:.3f})", 10.8, C_BLUE))
    return parts


def fig4_gate_sweep(gate_sweep: pd.DataFrame, numbers: Numbers) -> List[str]:
    """Bottom of panel A: the filter "reject a prediction whose ligand ipTM is below tau", for rising tau.

    Red curve: share of the decoys that is rejected. Teal curve: share of the real (cognate)
    ligands that is kept.
    """
    plot_left, plot_right = 104, 628
    plot_top, plot_bottom = 398, 536  # pixel y of 100% and of 0%
    parts = [text(56, 382, FIG4_SWEEP_TITLE.format(**numbers), 12, C_TEXT, weight=700)]

    def y_of(share: float) -> float:
        """Pixel y of a share between 0 and 1."""
        return plot_bottom - share * (plot_bottom - plot_top)

    for share in (0.0, 0.5, 1.0):
        parts.append(line(plot_left, f1(y_of(share)), plot_right, f1(y_of(share)), C_GRID))
        parts.append(text(plot_left - 8, f1(y_of(share) + 4), f"{int(share * 100)}%", 10.5, C_MUTED, anchor="end"))

    drawn = gate_sweep[gate_sweep["threshold"].isin(FIG4_SWEEP_TAUS)].reset_index(drop=True)
    rejection_points: List[Tuple[str, str]] = []
    retention_points: List[Tuple[str, str]] = []
    for position, (_, at_tau) in enumerate(drawn.iterrows()):
        x = f1(plot_left + position * (plot_right - plot_left) / (len(drawn) - 1))
        rejection_points.append((x, f1(y_of(float(at_tau["decoy_rejection"])))))
        retention_points.append((x, f1(y_of(float(at_tau["cognate_retention"])))))
        if position in FIG4_SWEEP_LABELLED_POSITIONS:
            parts.append(text(x, plot_bottom + 16, f"{at_tau['threshold']:.2f}", 10.2, C_MUTED, anchor="middle"))
    curves = ((rejection_points, C_RED), (retention_points, C_TEAL))
    for points, colour in curves:
        parts.append(polyline(" ".join(f"{x},{y}" for x, y in points), colour, 2.5))
    for points, colour in curves:
        parts += [circle(x, y, 3.5, colour) for x, y in points]

    parts += [rect(108, 560, 12, 4, C_RED), text(126, 566, FIG4_REJECTION_LEGEND.format(**numbers), 11, C_TEXT)]
    parts += [rect(404, 560, 12, 4, C_TEAL), text(422, 566, FIG4_RETENTION_LEGEND.format(**numbers), 11, C_TEXT)]
    return parts


def fig4_clash_scatter(oof: pd.DataFrame, numbers: Numbers) -> List[str]:
    """Top box of panel B: every Cohort A sample with a clash, as overlap (x) against ligand ipTM (y). Red = wrong pocket."""
    parts = [
        rect(708, 158, 556, 196, "white", rx=8, stroke=C_PURPLE, stroke_width=1.5),
        text(724, 180, FIG4_CLASH_BOX_TITLE.format(**numbers), 13, C_PURPLE, weight=700),
    ]
    plot_left, plot_right = 768, 1236
    plot_top, plot_bottom = 200, 322

    def x_of(overlap: float) -> float:
        """Pixel x of an overlap in Angstrom."""
        return plot_left + min(overlap, FIG4_OVERLAP_AXIS_MAX_A) / FIG4_OVERLAP_AXIS_MAX_A * (plot_right - plot_left)

    def y_of(iptm: float) -> float:
        """Pixel y of a ligand ipTM value."""
        above_min = max(0.0, min(iptm - FIG4_IPTM_AXIS_MIN, FIG4_IPTM_AXIS_SPAN))
        return plot_bottom - above_min / FIG4_IPTM_AXIS_SPAN * (plot_bottom - plot_top)

    for tick in (0.0, 0.25, 0.5, 0.75, 1.0, 1.2):
        is_severe_line = tick == SEVERE_CLASH_OVERLAP_A
        parts.append(line(f1(x_of(tick)), plot_top, f1(x_of(tick)), plot_bottom,
                          C_RED if is_severe_line else C_GRID, dash="4,3" if is_severe_line else ""))
        parts.append(text(f1(x_of(tick)), plot_bottom + 15, f"{tick:.2f} A", 10,
                          C_RED if is_severe_line else C_MUTED, anchor="middle"))
    for tick in (0.80, 0.90, 1.00):
        parts.append(line(plot_left, f1(y_of(tick)), plot_right, f1(y_of(tick)), C_GRID))
        parts.append(text(plot_left - 6, f1(y_of(tick) + 4), f"{tick:.2f}", 10, C_MUTED, anchor="end"))

    clashing = oof[oof["posebusters_clash_flag"] == 1]
    for _, sample in clashing.iterrows():
        colour = C_RED if int(sample["wrong_pocket"]) == 1 else C_TEAL
        parts.append(circle(f1(x_of(float(sample["max_vdw_overlap_A"]))), f1(y_of(float(sample["ligand_iptm"]))), 4.5,
                            colour, opacity=0.85, stroke="white", stroke_width=0.7))

    parts.append(text(900, 274, FIG4_EXAMPLE_CLASH_NOTE.format(**numbers), 10.8, C_RED, weight=700))
    parts.append(text(900, 290, FIG4_EXAMPLE_IPTM_NOTE.format(**numbers), 10.5, C_TEXT))
    parts.append(text(874, 314, FIG4_SEVERE_NOTE.format(**numbers), 10.5, C_RED, weight=700))
    parts.append(text(724, 346, FIG4_SCATTER_KEY.format(**numbers), 10.0, C_SUB))
    return parts


def fig4_ejection_bars(ejection: pd.DataFrame, numbers: Numbers) -> List[str]:
    """Bottom box of panel B: per target of the Cohort B push test, the share of ladders in which the ligand was ejected."""
    parts = [
        rect(708, 370, 556, 198, "white", rx=8, stroke=C_AMBER, stroke_width=1.5),
        text(724, 392, FIG4_EJECTION_BOX_TITLE.format(**numbers), 12.0, C_AMBER, weight=700),
    ]
    bar_left, full_width = 838, 220  # the full width stands for 100%
    first_row_y, row_height = 414, 24
    for row, (_, target) in enumerate(ejection.iterrows()):
        y = first_row_y + row * row_height
        ejected_pct = float(target["eject_pct"])
        width = max(2.0, full_width * ejected_pct / 100.0)  # at least 2 pixels, so 0% stays visible
        parts.append(text(bar_left - 10, y + 13, target["target"], 11, C_TEXT, weight=600, anchor="end"))
        parts.append(rect(bar_left, y + 2, f1(width), 14, C_RED if ejected_pct >= EJECTION_MAJORITY_PCT else C_AMBER, rx=2))
        parts.append(text(f1(bar_left + width + 6), y + 13, f"{ejected_pct:.0f}% ejected", 10.5, C_TEXT, weight=700))
        parts.append(text(1156, y + 13, f"rho={float(target['med_rho']):.2f}", 10.5, C_TEAL))
    parts.append(text(724, 560, FIG4_PUSH_NOTE.format(**numbers), 9.8, C_SUB))
    return parts


def make_fig4(paths: StudyPaths) -> FigureFiles:
    """Figure 4: Cohort B tests with decoy ligands (A); clashing ligands in Cohort A and ejected ligands in Cohort B (B).

    "Potentials" are optional correction terms in the sampler of Boltz-2 that push clashing
    atoms apart. Cohort A was run without them (clashes can remain), the Cohort B push test with
    them (a ligand that does not fit can be pushed out of the pocket).
    """
    decoys = cohort_b_table(paths, "stage4_phase3_decoys.csv")
    all_sweeps = cohort_b_table(paths, "stage4_mitigation_m1_gate_sweep.csv")
    gate_sweep = all_sweeps[all_sweeps["scope"] == "primary_4"].sort_values("threshold")
    push = cohort_b_table(paths, "stage4_phase3_push.csv")
    oof = read_result_table(paths, OOF_PREDICTIONS_CSV)
    ejection = ejection_by_target(push)
    numbers = fig4_numbers(gate_sweep, oof, push, ejection)

    parts = start_figure(620, FIG4_TITLE, FIG4_SUBTITLE)
    parts.append(panel_frame(36, 90, 632, 496))
    parts.append(panel_title(56, 120, "A. Forced-Occupancy Decoy Swaps & Upper-Tail ipTM Saturation"))
    parts.append(text(56, 140, FIG4_PANEL_A_SUBTITLE, 11.5, C_SUB))
    parts += fig4_decoy_bars(decoys)
    parts += fig4_gate_sweep(gate_sweep, numbers)
    parts.append(panel_frame(688, 90, 596, 496))
    parts.append(panel_title(708, 120, "B. The Physics Duality Under Frozen Protein Backbones"))
    parts.append(text(708, 140, FIG4_PANEL_B_SUBTITLE, 11.5, C_SUB))
    parts += fig4_clash_scatter(oof, numbers)
    parts += fig4_ejection_bars(ejection, numbers)
    return finish_figure(paths, "fig4_counterfactuals_and_clash_ejection_duality", parts)


# ==================================================================================================
# Figure 5
# ==================================================================================================

# Panel A, top to bottom: (label, score column tested with LOPO, the same score tested with LOFO).
# A score that needs no training has the same column twice. LR = logistic regression.
FIG5_SCORE_ROWS: Tuple[Tuple[str, str, str], ...] = (
    ("Boltz confidence (zero-train)", "risk_neg_conf", "risk_neg_conf"),
    ("Severe Clash + Conf (zero-train)", "risk_severe_clash_plus_conf", "risk_severe_clash_plus_conf"),
    ("ML Risk + Clash (5-feat LR)", "risk_ml5_phys_lopo", "risk_ml5_phys_lofo"),
    ("ML Risk (4-feat internal LR)", "risk_ml4_lopo", "risk_ml4_lofo"),
    ("Local pocket pLDDT (zero-train)", "risk_neg_plddt", "risk_neg_plddt"),
    ("Boltz ligand_iptm (zero-train)", "risk_neg_iptm", "risk_neg_iptm"),
)
# Panel A: the AUROC axis starts at 0.4 and is 0.55 long (it ends at 0.95).
FIG5_AUROC_AXIS_MIN = 0.4
FIG5_AUROC_AXIS_SPAN = 0.55

# Panel B: one dot per score, as (score column, label, colour, label offset x, label offset y in pixels).
# The offsets were chosen by hand so that no label touches another label or a dot.
FIG5_SCATTER_POINTS: Tuple[Tuple[str, str, str, int, int], ...] = (
    ("risk_neg_conf", "Boltz conf", C_BLUE, -52, 22),
    ("risk_severe_clash_plus_conf", "Clash+Conf", C_PURPLE, -40, -12),
    ("risk_ml4_lopo", "ML4 (LOPO)", C_TEAL, -80, 6),
    ("risk_ml5_phys_lopo", "ML5+Clash", C_TEAL, -50, -12),
    ("risk_neg_plddt", "Pocket pLDDT", C_SLATE, -36, -12),
    ("risk_neg_iptm", "ligand_iptm", C_AMBER, 10, 4),
)


def top2_hits_text(score: pd.Series) -> str:
    """Hits of the top-2 warnings of one t7 row as text, e.g. "31/60 (51.7%)"."""
    n_hits, n_warnings = int(score["top2_tp"]), int(score["top2_warnings"])
    return f"{n_hits}/{n_warnings} ({100.0 * n_hits / n_warnings:.1f}%)"


def fig5_numbers(t7: pd.DataFrame, oof: pd.DataFrame) -> Numbers:
    """The numbers that fill the {...} parts of the fig5 texts. `t7` is indexed by score column.

    Top-2 warnings: in every arm, the 2 highest-risk samples of the 10 bound samples of a protein
    are flagged; a hit is a flagged sample with a wrong pocket. "Oracle catchable" is the largest
    number of hits that any score could reach this way.
    """
    iptm = t7.loc["risk_neg_iptm"]
    n_warnings = int(iptm["top2_warnings"])
    catchable = count_oracle_catchable(oof)
    return {
        "lofo_auroc": float(t7.loc["risk_ml4_lofo", "pooled_auroc"]),
        "iptm_auroc": float(iptm["pooled_auroc"]),
        "n_warnings": n_warnings,
        "conf_hits": top2_hits_text(t7.loc["risk_neg_conf"]),
        "ml4_hits": top2_hits_text(t7.loc["risk_ml4_lopo"]),
        "gate_hits": top2_hits_text(t7.loc["risk_severe_clash_plus_conf"]),
        "iptm_hits": top2_hits_text(iptm),
        "iptm_scale12_accurate": int(iptm["scale12_bound_acc_of_30"]),
        "iptm_scale12_median": float(iptm["scale12_med_rmsd_A"]),
        "catchable": catchable,
        "wasted_slots": n_warnings - catchable,
    }


def fig5_panel_auroc_bars(t7: pd.DataFrame) -> List[str]:
    """Panel A: three AUROC bars per warning score: pooled with LOPO (blue), pooled with LOFO (red), within one protein (teal).

    "Pooled" ranks all 300 samples together. "Within protein" computes the AUROC inside each
    protein and averages, so it ignores that some proteins are harder than others.
    """
    parts = [
        panel_frame(36, 90, 688, 496),
        panel_title(56, 120, "A. Global LOPO vs. Superfamily LOFO vs. Within-Protein AUROC", size=13.5),
    ]
    bar_left, full_width = 292, 370
    first_row_y, row_height = 160, 62
    n_rows = len(FIG5_SCORE_ROWS)

    def width_of(auroc: float) -> float:
        """Bar length in pixels of an AUROC value."""
        return full_width * (auroc - FIG5_AUROC_AXIS_MIN) / FIG5_AUROC_AXIS_SPAN

    for tick in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        tick_x = f1(bar_left + width_of(tick))
        is_chance = tick == CHANCE_AUROC
        parts.append(line(tick_x, first_row_y - 12, tick_x, first_row_y + n_rows * row_height - 14,
                          C_RED if is_chance else C_GRID, dash="4,3" if is_chance else ""))
        parts.append(text(tick_x, first_row_y + n_rows * row_height + 4, f"{tick:.1f}", 10.8, C_MUTED, anchor="middle"))

    for row, (label, lopo_score, lofo_score) in enumerate(FIG5_SCORE_ROWS):
        y = first_row_y + row * row_height
        bars = (
            (float(t7.loc[lopo_score, "pooled_auroc"]), C_BLUE),
            (float(t7.loc[lofo_score, "pooled_auroc"]), C_RED),
            (float(t7.loc[lopo_score, "macro_within_protein_auroc"]), C_TEAL),
        )
        parts.append(text(bar_left - 10, y + 22, label, 11.5, C_TEXT, weight=600, anchor="end"))
        for position, (auroc, colour) in enumerate(bars):
            width = max(2.0, width_of(auroc))  # at least 2 pixels wide
            parts.append(rect(bar_left, y + position * 14, f1(width), 11, colour, rx=2))
            parts.append(text(f1(bar_left + width + 5), y + position * 14 + 9.5, f"{auroc:.3f}", 10.2, colour, weight=700))

    legend = (
        (56, C_BLUE, "Pooled LOPO AUROC"),
        (218, C_RED, "Superfamily LOFO AUROC (kinases held out)"),
        (496, C_TEAL, "Macro Within-Protein AUROC"),
    )
    for x, colour, label in legend:
        parts += legend_swatch(x, 556, 10, colour, label, x + 16, 565)
    return parts


def fig5_scatter(t7: pd.DataFrame) -> List[str]:
    """The scatter plot of panel B: pooled AUROC of a score (x) against its top-1 regret (y, smaller is better, at the top).

    Top-1 regret: pick the lowest-risk sample of each input by this score; the regret is how
    much larger its pocket error is than that of the best sample of the input, on average.
    """
    plot_left, plot_right = 824, 1244
    plot_top, plot_bottom = 172, 434
    auroc_min, auroc_span = 0.45, 0.42  # the x axis starts at AUROC 0.45 and is 0.42 long
    regret_min, regret_span = 0.30, 0.22  # the y axis starts at 0.30 A (top) and is 0.22 A long

    def x_of(auroc: float) -> float:
        """Pixel x of an AUROC value."""
        return plot_left + (auroc - auroc_min) / auroc_span * (plot_right - plot_left)

    def y_of(regret: float) -> float:
        """Pixel y of a regret in Angstrom (small values at the top)."""
        return plot_top + (regret - regret_min) / regret_span * (plot_bottom - plot_top)

    parts = [rect(plot_left, plot_top, plot_right - plot_left, plot_bottom - plot_top, "white", stroke=C_AXIS)]
    for tick in (0.5, 0.6, 0.7, 0.8):
        parts.append(line(f1(x_of(tick)), plot_top, f1(x_of(tick)), plot_bottom, C_GRID))
        parts.append(text(f1(x_of(tick)), plot_bottom + 16, f"{tick:.1f}", 10.5, C_MUTED, anchor="middle"))
    for tick in (0.30, 0.35, 0.40, 0.45, 0.50):
        parts.append(line(plot_left, f1(y_of(tick)), plot_right, f1(y_of(tick)), C_GRID))
        parts.append(text(plot_left - 8, f1(y_of(tick) + 4), f"{tick:.2f} A", 10.5, C_MUTED, anchor="end"))
    x_label = "Global Pooled Warning AUROC (higher = better across proteins)"
    y_label = "Top-1 Regret vs. Oracle (A, top = better)"
    parts.append(text(f1((plot_left + plot_right) / 2), plot_bottom + 34, x_label, 11.5, C_TEXT, weight=600, anchor="middle"))
    parts.append(text(772, f1((plot_top + plot_bottom) / 2), y_label, 11.5, C_TEXT, weight=600, anchor="middle", rotate=True))

    for score, label, colour, label_dx, label_dy in FIG5_SCATTER_POINTS:
        x = x_of(float(t7.loc[score, "pooled_auroc"]))
        y = y_of(float(t7.loc[score, "within_input_top1_regret_A"]))
        parts.append(circle(f1(x), f1(y), 6.5, colour, stroke="white", stroke_width=1.5))
        parts.append(text(f1(x + label_dx), f1(y + label_dy), label, 10.5, colour, weight=700))
    return parts


def fig5_panel_across_vs_within(t7: pd.DataFrame, numbers: Numbers) -> List[str]:
    """Panel B: the scatter plot and a text box that compares the scores at the same number of warnings."""
    parts = [
        panel_frame(746, 90, 538, 496),
        panel_title(766, 120, "B. Simpson Paradox: Global Warning vs. Within-Pool Ranking", size=13.8),
        text(766, 140, FIG5_PANEL_B_SUBTITLE.format(**numbers), 11.5, C_SUB),
    ]
    parts += fig5_scatter(t7)
    parts.append(rect(766, 486, 498, 84, C_BLUE_BG, rx=6, stroke=C_BLUE, stroke_width=1.2))
    parts.append(text(780, 506, FIG5_BUDGET_TITLE.format(**numbers), 11.0, C_BLUE, weight=700))
    parts.append(text(780, 525, FIG5_BUDGET_COMPARISON.format(**numbers), 11.2, C_TEXT))
    parts.append(text(780, 543, FIG5_BUDGET_IPTM.format(**numbers), 11.2, C_TEXT))
    parts.append(text(780, 560, FIG5_BUDGET_ORACLE.format(**numbers), 10.8, C_SUB))
    return parts


def make_fig5(paths: StudyPaths) -> FigureFiles:
    """Figure 5: how well each warning score finds wrong pockets, across proteins (A) and within one input (B)."""
    t7 = read_result_table(paths, T7_CSV).set_index("score_col")
    oof = read_result_table(paths, OOF_PREDICTIONS_CSV)
    numbers = fig5_numbers(t7, oof)

    parts = start_figure(620, FIG5_TITLE, FIG5_SUBTITLE.format(**numbers))
    parts += fig5_panel_auroc_bars(t7)
    parts += fig5_panel_across_vs_within(t7, numbers)
    return finish_figure(paths, "fig5_selective_prediction_lopo_lofo_simpson", parts)


# ==================================================================================================
# Figure 6
# ==================================================================================================

# The Cohort B target drawn as a blue square in the scatter plot of Cohort A samples.
FIG6_ANCHOR_TARGET = "PPARG"
# Axis ranges of the scatter plot: spread 0..3.5 A (x) and pocket error 0..10.6 A (y).
# A larger value is drawn at the end of its axis.
FIG6_SPREAD_AXIS_MAX_A = 3.5
FIG6_ERROR_AXIS_MAX_A = 10.6

# A function that turns a value in Angstrom into a pixel position.
Scale = Callable[[float], float]


def fig6_numbers(oof: pd.DataFrame, stability: pd.DataFrame) -> Numbers:
    """The numbers that fill the {...} parts of the fig6 texts. `stability` is indexed by target."""
    _, severe_inputs = severe_clash_counts(oof)

    def mean_pocket_plddt(protein: str, state: str) -> float:
        """Mean local pocket pLDDT over the samples of one input (both arms: 10 samples)."""
        return float(oof[(oof["protein"] == protein) & (oof["state"] == state)]["local_pocket_plddt"].mean())

    return {
        "n_samples": len(oof),
        "n_pools": oof.groupby(["arm", "protein", "state"]).ngroups,
        "spread_axis_max": FIG6_SPREAD_AXIS_MAX_A,
        "anchor_spread": float(stability.loc[FIG6_ANCHOR_TARGET, "holo_self_floor"]),
        "cutoff": POCKET_CUTOFF_A,
        "severe_overlap": SEVERE_CLASH_OVERLAP_A,
        "severe_inputs": severe_inputs,
        "plddt_hsp90aa1_b": mean_pocket_plddt("HSP90AA1", "B"),
        "plddt_pyl2_b": mean_pocket_plddt("PYL2", "B"),
    }


def fig6_background(x_of: Scale, y_of: Scale, left: int, right: int, top: int, bottom: int, numbers: Numbers) -> List[str]:
    """Shaded regions, frame, grid lines and axis labels of the scatter plot.

    Regions: wrong pocket and tight spread (red), wrong pocket and medium spread (amber),
    unstable spread (blue, any error), accurate pocket (teal).
    """
    tight_x, unstable_x, cutoff_y = x_of(SPREAD_TIGHT_BELOW_A), x_of(SPREAD_UNSTABLE_ABOVE_A), y_of(POCKET_CUTOFF_A)
    parts = [
        rect(left, top, f1(tight_x - left), f1(cutoff_y - top), C_RED_BG, opacity=0.55),
        rect(f1(tight_x), top, f1(unstable_x - tight_x), f1(cutoff_y - top), C_AMBER_BG, opacity=0.45),
        rect(f1(unstable_x), top, f1(right - unstable_x), f1(bottom - top), C_BLUE_BG, opacity=0.45),
        rect(left, f1(cutoff_y), f1(unstable_x - left), f1(bottom - cutoff_y), C_TEAL_BG, opacity="0.30"),
        rect(left, top, right - left, bottom - top, "none", stroke=C_AXIS, stroke_width=1.5),
    ]
    for tick in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5):
        is_cutoff = tick == SPREAD_UNSTABLE_ABOVE_A
        parts.append(line(f1(x_of(tick)), top, f1(x_of(tick)), bottom, C_BLUE if is_cutoff else C_GRID,
                          width=1.8 if is_cutoff else 1, dash="5,3" if is_cutoff else None))
        parts.append(text(f1(x_of(tick)), bottom + 18, f"{tick:.1f} A", 11, C_BLUE if is_cutoff else C_MUTED, anchor="middle"))
    for tick in (0, 2, 4, 6, 8, 10):
        is_cutoff = tick == POCKET_CUTOFF_A
        parts.append(line(left, f1(y_of(tick)), right, f1(y_of(tick)), C_RED if is_cutoff else C_GRID,
                          width=1.8 if is_cutoff else 1, dash="5,3" if is_cutoff else None))
        parts.append(text(left - 8, f1(y_of(tick) + 4), f"{tick} A", 11, C_RED if is_cutoff else C_MUTED, anchor="end"))
    x_label, y_label = FIG6_X_LABEL.format(**numbers), "True Pocket Error vs. Crystal (A)"
    parts.append(text(f1((left + right) / 2), bottom + 42, x_label, 12.5, C_TEXT, weight=700, anchor="middle"))
    parts.append(text(32, f1((top + bottom) / 2), y_label, 12.5, C_TEXT, weight=700, anchor="middle", rotate=True))
    return parts


def triangle(x: float, y: float, half_width: float, below: float, colour: str, outline_width: float) -> str:
    """An upward triangle around (x, y) with a white outline: tip `half_width` above y, base `below` y."""
    corners = f"{f1(x)},{f1(y - half_width)} {f1(x + half_width)},{f1(y + below)} {f1(x - half_width)},{f1(y + below)}"
    return polygon(corners, colour, stroke="white", stroke_width=outline_width)


def fig6_sample_marks(oof: pd.DataFrame, x_of: Scale, y_of: Scale) -> List[str]:
    """One mark per sample at (spread among the 5 samples of its input, its own pocket error).

    Purple triangle: severe clash. Amber triangle: milder clash and wrong pocket.
    Red dot: wrong pocket without such a clash. Teal dot: accurate pocket.
    """
    parts = []
    for _, sample in oof.iterrows():
        x = x_of(float(sample["peer_pocket_rmsd_median"]))
        y = y_of(float(sample["own_pocket_rmsd"]))
        has_severe_clash = int(sample["severe_clash_flag"]) == 1
        has_clash = int(sample["posebusters_clash_flag"]) == 1
        is_wrong = int(sample["wrong_pocket"]) == 1
        if has_severe_clash:
            parts.append(triangle(x, y, 5.8, 4.5, C_PURPLE, 0.9))
        elif has_clash and is_wrong:
            parts.append(triangle(x, y, 4.8, 3.8, C_AMBER, 0.8))
        elif is_wrong:
            parts.append(circle(f1(x), f1(y), 4.0, C_RED, opacity=0.78, stroke="white", stroke_width=0.6))
        else:
            parts.append(circle(f1(x), f1(y), 3.6, C_TEAL, opacity=0.65))
    return parts


def fig6_anchor_and_callouts(stability: pd.DataFrame, x_of: Scale, y_of: Scale, numbers: Numbers) -> List[str]:
    """The blue square of the Cohort B target FIG6_ANCHOR_TARGET, and the hand-placed callout lines with labels.

    The square is drawn at (spread of the target's predictions, size of its `med_delta_toward_xtal`).
    That column is how much nearer to the crystal structures the pocket gets when the ligand is
    added; for this target it is negative (-5.89 A: the pocket gets worse). It is rounded to two
    decimals, as in the PPARG note of t3, and drawn as a positive number on the error axis.
    """
    anchor_x = x_of(numbers["anchor_spread"])
    anchor_y = y_of(round(abs(float(stability.loc[FIG6_ANCHOR_TARGET, "med_delta_toward_xtal"])), 2))
    parts = [
        rect(f1(anchor_x - 7), f1(anchor_y - 7), 14, 14, C_BLUE, stroke="white", stroke_width=1.5),
        text(f1(anchor_x - 10), f1(anchor_y - 12), f"{FIG6_ANCHOR_TARGET} (Cohort B)", 11, C_BLUE, weight=700, anchor="end"),
        text(f1(anchor_x - 10), f1(anchor_y + 2), FIG6_ANCHOR_LABEL.format(**numbers), 10.2, C_BLUE, anchor="end"),
    ]
    for start_spread, start_error, end_spread, end_error, colour, label in FIG6_CALLOUTS:
        end_x, end_y = x_of(end_spread), y_of(end_error)
        parts.append(line(f1(x_of(start_spread)), f1(y_of(start_error)), f1(end_x), f1(end_y), colour, width=1.3))
        parts.append(text(f1(end_x + 4), f1(end_y + 4), label.format(**numbers), 10.6, colour, weight=700))
    return parts


def fig6_summary_panel() -> List[str]:
    """The panel at the right: one text card per regime (see FIG6_REGIME_CARDS)."""
    parts = [panel_frame(930, 104, 358, 436), panel_title(948, 132, "Regime summary (descriptive)", size=14.5)]
    for top, background, border, title, line_1, line_2 in FIG6_REGIME_CARDS:
        parts.append(rect(946, top, 326, 78, background, rx=7, stroke=border, stroke_width=1.5))
        parts.append(text(958, top + 22, title, 11.5, border, weight=700))
        parts.append(text(958, top + 43, line_1, 10.8, C_TEXT))
        parts.append(text(958, top + 62, line_2, 10.8, C_SUB, weight=600))
    return parts


def fig6_legend(numbers: Numbers) -> List[str]:
    """The legend below the scatter plot: one entry per kind of mark."""
    return [
        circle(104, 606, 4.5, C_TEAL), text(116, 610, FIG6_LEGEND_ACCURATE.format(**numbers), 11, C_TEXT),
        circle(242, 606, 4.5, C_RED), text(254, 610, FIG6_LEGEND_ERROR.format(**numbers), 11, C_TEXT),
        polygon("414,600 420,611 408,611", C_PURPLE), text(428, 610, FIG6_LEGEND_SEVERE.format(**numbers), 11, C_TEXT),
        polygon("736,601 741,610 731,610", C_AMBER), text(748, 610, FIG6_LEGEND_MILD.format(**numbers), 11, C_TEXT),
        rect(936, 600, 11, 11, C_BLUE), text(954, 610, f"Cohort B stability anchor ({FIG6_ANCHOR_TARGET})", 11, C_TEXT),
    ]


def make_fig6(paths: StudyPaths) -> FigureFiles:
    """Figure 6: every bound Cohort A sample: spread among the 5 samples of its input (x) against its pocket error (y)."""
    oof = read_result_table(paths, OOF_PREDICTIONS_CSV)
    stability = cohort_b_table(paths, "stage4_mitigation_m1_stability.csv").set_index("target")
    numbers = fig6_numbers(oof, stability)

    left, right = 94, 910  # pixel x of spread 0 and of the right end of the x axis
    top, bottom = 104, 540  # pixel y of the top end of the y axis and of error 0

    def x_of(spread: float) -> float:
        """Pixel x of a spread in Angstrom."""
        return left + min(spread, FIG6_SPREAD_AXIS_MAX_A) / FIG6_SPREAD_AXIS_MAX_A * (right - left)

    def y_of(error: float) -> float:
        """Pixel y of a pocket error in Angstrom."""
        return bottom - min(error, FIG6_ERROR_AXIS_MAX_A) / FIG6_ERROR_AXIS_MAX_A * (bottom - top)

    parts = start_figure(640, FIG6_TITLE.format(**numbers), FIG6_SUBTITLE.format(**numbers))
    parts += fig6_background(x_of, y_of, left, right, top, bottom, numbers)
    parts += fig6_sample_marks(oof, x_of, y_of)
    parts += fig6_anchor_and_callouts(stability, x_of, y_of, numbers)
    parts += fig6_summary_panel()
    parts += fig6_legend(numbers)
    return finish_figure(paths, "fig6_three_regime_uq_and_collapse_taxonomy", parts)


def generate_all_figures(paths: StudyPaths) -> List[FigureFiles]:
    """Draw all six figures; returns one (SVG path, PNG path or None) pair per figure."""
    return [
        make_fig1(paths),
        make_fig2(paths),
        make_fig3(paths),
        make_fig4(paths),
        make_fig5(paths),
        make_fig6(paths),
    ]
