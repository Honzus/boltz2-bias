# Can Boltz choose the right pocket when the ligand changes?

Open **student_project_brief.pdf** for the question, attribution and the three student roles. **baseline/prediction_gallery.pdf** shows the completed one-prediction pilot for all 15 proteins. Start with Aurora A on page 2. The new experiment is the assignment.

| In this packet | Use |
|---|---|
| cases.csv and reference_origins.csv | The 15 proteins, experimental identifiers and source of each reference |
| cases/moving and structures | Experimental PyMOL views, fixed pocket and core residue lists, and the 45 reference coordinates |
| baseline/gallery_sessions | Rotate the experimental and predicted structures in PyMOL |
| baseline/models and baseline/pilot_scores.csv | One previously generated prediction per state, the confidence values and pocket errors |
| sampling/README.md and sampling/inputs | Commands for the uniform experiment and its 45 ready-to-run inputs |
| sampling/pocket_warning.md | Student 3’s model, held-out tests and required comparisons |

Four of these proteins came from the student screen (EGFR, GluA2, Hsp90α and p38α). Instructor-assisted PDB mining added eleven proteins and supplied 37 of the 45 experimental references. Eight of the final references were already in the deposit. We matched identical protein construct sequences and the same binding site. The pocket was defined by resolved protein residues within 5 Å of either bound ligand. Each main triple has an apo–A and an A–B pocket backbone change of at least 2 Å after fitting a separate protein core. Report findings for these deliberately selected proteins.

## Where the pilot came from

The pilot combines 11 matching student models with 34 locally generated models. Both protocols used Boltz-2, seed 0, one sample, 200 diffusion steps and three recycles. The local runs used Boltz 2.2.1, step scale 1.5, a 256-sequence alignment cap, and inference potentials off. The archive declares potentials on, server alignments for ligand-bound inputs and precomputed alignments for apo. Its exact package version and step scale were not recorded. The archive's confidence records in baseline/models were reconstructed from the students’ prediction tables by matching coordinate files; the tables contain rounded values.

The pilot and its 13/15 observation motivate the new experiment. Use the two freshly generated, equally sampled settings for comparisons between settings or model-selection methods. The number of independent proteins is 15. Baseline coordinates were previously collected or generated; all empirical claims about the new sampling and ML tasks must come from the students' runs.
