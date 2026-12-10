# Cohort B inputs (copied from `ml-project2`)

## What these files are

Cohort B is a separate, larger benchmark: 25 protein targets with many crystal structures each
from the Protein Data Bank, analysed in four stages. This repository does not rerun any of it.
It only reads the finished summary tables of that project, which are the 22 CSV files in
`tables/`:

| Files | Stage of the upstream project |
|---|---|
| `stage1_verdicts.csv` | Stage 1: how much each target's pocket differs between crystal structures with different ligands, compared with the experimental noise floor. |
| `stage2_primary.csv` | Stage 2: tests of a learned flexibility predictor (Flexpert-3D) against a crystallographic B-factor baseline. |
| `stage3_*.csv` (5 files) | Stage 3: Boltz-2 predictions compared with the crystal structures, per target and per residue. |
| `stage4_*.csv` (15 files) | Stage 4: exploratory follow-up experiments on Boltz-2 (changed inputs, synthetic ligands, attempted mitigations). |

Five of the 22 tables are kept as a record and are not read by any code here:
`stage3_q1_apo_tier.csv`, `stage3_specificity.csv`, `stage4_audit_per_target.csv`,
`stage4_hygiene_pr_pass.csv` and `stage4_backbone_sidechain.csv`.

## Where they come from

- Upstream repository: `ml-project2` (origin remote `https://github.com/floribau/ml-project2`).
- Copied on 2026-12-10 from the working tree of a checkout on branch `stage3`, whose last commit
  was `cb58844f9ad8f47c761cd387de35386b65b043df`.
- **These tables are not committed upstream.** They existed only as files in the working tree of
  that checkout. 20 of the 22 files were untracked (never added to git). The other 2,
  `stage1_verdicts.csv` and `stage2_primary.csv`, were tracked but had uncommitted modifications,
  so the copies here differ from the versions in commit `cb58844`. None of the 22 files can
  therefore be retrieved from the upstream git history; this directory is their only versioned
  copy. `REPORT.md` section 7 discloses this limitation.
- The 22 files have the SHA-256 checksums that this repository recorded on 2026-12-07, when the
  published tables and figures were generated.
- The copy is made by `python -m combined_study.sync_inputs`, whose `PATH_MAP` is the
  authoritative version of the table below. Checksums of all files are in `data/MANIFEST.sha256`
  (`make check-inputs`).

| Upstream path | Local path |
|---|---|
| `reports/tables/stage1_verdicts.csv` | `data/cohort_b/tables/stage1_verdicts.csv` |
| `reports/tables/stage2_primary.csv` | `data/cohort_b/tables/stage2_primary.csv` |
| `reports/tables/stage3_q1_apo_tier.csv` | `data/cohort_b/tables/stage3_q1_apo_tier.csv` |
| `reports/tables/stage3_q2_verdicts.csv` | `data/cohort_b/tables/stage3_q2_verdicts.csv` |
| `reports/tables/stage3_q2_per_residue.csv` | `data/cohort_b/tables/stage3_q2_per_residue.csv` |
| `reports/tables/stage3_q2_per_tier.csv` | `data/cohort_b/tables/stage3_q2_per_tier.csv` |
| `reports/tables/stage3_specificity.csv` | `data/cohort_b/tables/stage3_specificity.csv` |
| `reports/tables/stage4_audit_per_tier.csv` | `data/cohort_b/tables/stage4_audit_per_tier.csv` |
| `reports/tables/stage4_audit_per_target.csv` | `data/cohort_b/tables/stage4_audit_per_target.csv` |
| `reports/tables/stage4_hygiene_pr_pass.csv` | `data/cohort_b/tables/stage4_hygiene_pr_pass.csv` |
| `reports/tables/stage4_backbone_sidechain.csv` | `data/cohort_b/tables/stage4_backbone_sidechain.csv` |
| `reports/tables/stage4_subspace_pca.csv` | `data/cohort_b/tables/stage4_subspace_pca.csv` |
| `reports/tables/stage4_calibration_targets.csv` | `data/cohort_b/tables/stage4_calibration_targets.csv` |
| `reports/tables/stage4_phase2_arms.csv` | `data/cohort_b/tables/stage4_phase2_arms.csv` |
| `reports/tables/stage4_phase2b_q1.csv` | `data/cohort_b/tables/stage4_phase2b_q1.csv` |
| `reports/tables/stage4_phase3_push.csv` | `data/cohort_b/tables/stage4_phase3_push.csv` |
| `reports/tables/stage4_phase3_null.csv` | `data/cohort_b/tables/stage4_phase3_null.csv` |
| `reports/tables/stage4_phase3_decoys.csv` | `data/cohort_b/tables/stage4_phase3_decoys.csv` |
| `reports/tables/stage4_mitigation_m1_gate_sweep.csv` | `data/cohort_b/tables/stage4_mitigation_m1_gate_sweep.csv` |
| `reports/tables/stage4_mitigation_m1_stability.csv` | `data/cohort_b/tables/stage4_mitigation_m1_stability.csv` |
| `reports/tables/stage4_mitigation_m2_selection.csv` | `data/cohort_b/tables/stage4_mitigation_m2_selection.csv` |
| `reports/tables/stage4_mitigation_m3_multimsa.csv` | `data/cohort_b/tables/stage4_mitigation_m3_multimsa.csv` |
