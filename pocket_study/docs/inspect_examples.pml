# PyMOL inspection script for three of the four REPORT section 6 case studies.
# Numbering here: CASE 1 = REPORT case 1, CASE 2 = REPORT case 3 (REN_B), CASE 3 = REPORT case 4 (MAPK14_A).
# REPORT case 2 (pose pathology, GRIN1_B and CDK2_A) is not in this script.
# Run from the repository root:  pymol docs/inspect_examples.pml

# --- CASE 1: Confident Consensus Collapse (HSP90AA1_B, scale15) ---
# All 5 draws collapse tightly onto crystal A (scale15 mean 3.25 A, range 3.20-3.29 A; pLDDT 97.4-97.8,
# ipTM 0.994-0.996; rigid-core peer RMSD 0.14-0.20 A on the union predicted pocket (0.18-0.23 A on the crystal pocket mask),
# all-nonpocket peer RMSD 0.34-1.11 A; scale12 0.37-0.49 A; see results/supplementary/g_core_frame_diversity.csv)
load data/structures/3R4M.cif.gz, hsp90_cryst_A
load data/structures/5J64.cif.gz, hsp90_cryst_B
load runs/scale15/boltz_results_inputs/predictions/HSP90AA1_B/HSP90AA1_B_model_0.cif, hsp90_B_r0
load runs/scale15/boltz_results_inputs/predictions/HSP90AA1_B/HSP90AA1_B_model_1.cif, hsp90_B_r1
load runs/scale15/boltz_results_inputs/predictions/HSP90AA1_B/HSP90AA1_B_model_2.cif, hsp90_B_r2
load runs/scale15/boltz_results_inputs/predictions/HSP90AA1_B/HSP90AA1_B_model_3.cif, hsp90_B_r3
load runs/scale15/boltz_results_inputs/predictions/HSP90AA1_B/HSP90AA1_B_model_4.cif, hsp90_B_r4

# --- CASE 2: ML Risk Selection Win via Peer Consensus (REN_B, scale12) ---
# rank 0 (1.33 A, outlier peer RMSD 1.23 A) vs rank 1 (0.61 A, tight peer RMSD 0.24 A, picked by ML risk)
load data/structures/4GJ5.cif.gz, ren_cryst_B
load runs/scale12/boltz_results_inputs/predictions/REN_B/REN_B_model_0.cif, ren_B_r0_conf
load runs/scale12/boltz_results_inputs/predictions/REN_B/REN_B_model_1.cif, ren_B_r1_ml

# --- CASE 3: Sampling Worked, Selection Missed (MAPK14_A, scale15) ---
# rank 0 (3.24 A, wrong B shape) vs rank 2 (0.66 A, true A shape found in minority cluster)
load data/structures/3ZYA.cif.gz, mapk14_cryst_A
load runs/scale15/boltz_results_inputs/predictions/MAPK14_A/MAPK14_A_model_0.cif, mapk14_A_r0_wrong
load runs/scale15/boltz_results_inputs/predictions/MAPK14_A/MAPK14_A_model_2.cif, mapk14_A_r2_right

bg_color white
hide everything
show cartoon, polymer
show sticks, organic
color gray70, *_cryst_*
color marine, hsp90_B_r*
color firebrick, ren_B_r0_conf or mapk14_A_r0_wrong
color forest, ren_B_r1_ml or mapk14_A_r2_right

# Align each case onto its crystal reference for visual inspection.
# Note: PyMOL's `align` uses iterative all-CA outlier rejection for fast visual superposition,
# whereas quantitative benchmark scoring (analysis/score_samples.py) uses fixed-mask `core_positions`
# Kabsch superposition from data/cases/moving/*.json.
align hsp90_cryst_B and chain A and name CA, hsp90_cryst_A and chain A and name CA
align hsp90_B_r0 and chain A and name CA, hsp90_cryst_A and chain A and name CA
align hsp90_B_r1 and chain A and name CA, hsp90_cryst_A and chain A and name CA
align hsp90_B_r2 and chain A and name CA, hsp90_cryst_A and chain A and name CA
align hsp90_B_r3 and chain A and name CA, hsp90_cryst_A and chain A and name CA
align hsp90_B_r4 and chain A and name CA, hsp90_cryst_A and chain A and name CA

align ren_B_r0_conf and chain A and name CA, ren_cryst_B and chain A and name CA
align ren_B_r1_ml and chain A and name CA, ren_cryst_B and chain A and name CA

align mapk14_A_r0_wrong and chain A and name CA, mapk14_cryst_A and chain A and name CA
align mapk14_A_r2_right and chain A and name CA, mapk14_cryst_A and chain A and name CA

# Start view on REN_B (Case 2)
disable all
enable ren_cryst_B or ren_B_r0_conf or ren_B_r1_ml
zoom ren_cryst_B and organic, 8
