# Academic-rigour audit of the Protein Pocket Benchmark repository

**Date:** 2026-12-07 · **Scope:** every file in this repository (data, code, results, figures, the three narrative documents and the slide outline) · **Standard applied:** would a BioML reviewer accept each quantitative statement as reproducible from an artifact in the repository, and each methodological choice as sound or at least disclosed?

**Headline:** the experiment, the geometry, the labels and the leave-one-protein-out (LOPO) model are correct and reproduce byte-for-byte. The pre-audit documents, however, quoted roughly two-thirds of their statistics from computations that existed nowhere in the repository, mis-stated several case-study ranges, rested one claimed ML win on a 0.008 Å margin, and described hardware and timing with no supporting artifact. All of that is now fixed or disclosed: 39 textual corrections were applied by a reproducible script (REPORT.md: 23, report_2.md: 7, PRESENTATION_OUTLINE.md: 6, scripts/inspect_examples.pml: 2), every statistic now has a generating script, and `scripts/check_report_claims.py` verifies **191 / 191** quantitative claims (including 41 regenerated table rows) against their source tables.

---

## 1. What was audited and how

| Area | Method |
|---|---|
| Geometry & labels (`scripts/triple.py`, `scripts/score_samples.py`) | Code review of Kabsch superposition, residue mapping, alt-loc handling, tie rule; re-scored all 450 models from the CIFs and compared with `scores_*.csv` (≤ 5 × 10⁻⁶ Å); re-derived the pocket masks from the 5 Å rule; direct-fit vs. shared-frame check (`results/supplementary/g_reference_frame_check.csv`). |
| Feature extraction & ML (`pocket_warning/`) | Leakage audit (imports, data flow, fold membership of the peer feature); re-ran features → LOPO → analysis and diffed every output (identical, `results/provenance/pre_audit_checksums.txt`); checked specification compliance against `sampling/pocket_warning.md` and the brief. |
| Statistics in the documents | Enumerated every number in `REPORT.md`, `report_2.md`, `PRESENTATION_OUTLINE.md` and `scripts/inspect_examples.pml`; located its generating code or recomputed it; see §3. |
| Provenance | `sacct` accounting for the inference jobs, `hparams.yaml` diff, `processed/manifest.json`, file timestamps, MSA hashes, environment freeze (`results/provenance/`). |
| External facts | RCSB Data API for the 45 PDB entries; Boltz-2 training cutoff checked against the published text (PMC12262699: PDB entries released before 2023-06-01); Boltz 2.2.1 source (`boltz/model/modules/diffusionv2.py`) for the step-scale update equation and the quoted sampler constants (`noise_scale = 1.003`, `gamma_0 = 0.8`). |

## 2. Findings

Severity: **Major** = a reader could be misled or could not reproduce a central claim; **Moderate** = a false or unsupported secondary statement; **Minor** = hygiene; **Disclosed** = a methodological limitation that cannot be fixed with these data but must be stated.

| ID | Severity | Location | Finding | Evidence | Action | Status |
|---|---|---|---|---|---|---|
| P1 | Major | REPORT §1, §4, §5, §8 | ~2/3 of quoted statistics (bootstrap CIs, Wilcoxon/McNemar/sign-test p-values, within-protein AUROC, calibration, ablations, VIF, sequence identity, PDB dates, clash and Jaccard analyses, cutoff sweep, frame check) had no generating code. | `grep` of `scripts/` and `pocket_warning/` for any statistical test or bootstrap: none; only `roc_auc_score`, `average_precision_score`, `brier_score_loss`. | New package `scripts/supplementary/` (sections a–k) recomputes all of them with a fixed seed; documents cite the output tables; checker enforces agreement. Values that changed: ΔAUROC CI `[+0.019, +0.122]` → `[+0.017, +0.125]` (seeded bootstrap); AUROC/P@2 CIs shifted in the 3rd decimal; within-protein AUROC `0.607/0.607` → `0.6065/0.6074`; VIF `2.76` → `2.75`; arm-specific AUROC `0.741` → `0.7405`; scale12 confidence AUROC `0.807` → `0.806`; ECE binning now stated (5 equal-width bins). | Fixed |
| P1b | Major | REPORT §1, §5 | p = 0.157 and p = 0.131 for ML vs. ipTM / pLDDT warnings reproduce under no standard paired test (exact McNemar on errors caught 0.38 / 0.34; sign test on blocks 0.22 / 0.13; Wilcoxon on blocks 0.08 / 0.05). | `results/supplementary/b_paired_tests.csv`, summary section b. | Replaced by the exact McNemar values with the test named. | Corrected (original values unrecoverable) |
| P1c | Major | REPORT §8 | "All pairwise global sequence identities < 22% (max 21.5%, EGFR–MET)" is false: kinase–kinase pairs are 26–42% identical over aligned columns (FGFR1–MET 42%, EGFR–MET 41%); GRIA2–GRIN1 35%. | `results/supplementary/i_pairwise_sequence_identity.csv` (Biopython global, BLOSUM62, −10/−0.5). | Sentence rewritten; the fold-dominance caveat is strengthened, not weakened. | Fixed |
| P2 | Major | REPORT §1 item 4, §6; slides 8; `report_2.md` §6; Fig. 4 callouts | Confident-collapse cases described with "pLDDT 88–98", "tight core consensus", "peer RMSD < 0.6 Å", "3.26–9.65 Å", "ipTM 0.98–0.995", "conf 0.93–0.95". Actual: local pLDDT HSP90AA1_B 97.4–97.8, PYL2_B 93.6–94.8, CSNK2A1_A 91.4–94.6, **AURKA_B 82.2–88.7**; AURKA_B peer RMSD 0.83–1.21 Å (not tight); errors 3.13–10.05 Å; ipTM 0.976–0.996; HSP90AA1_B confidence 0.923–0.936. | `results/pocket_warning/heldout_risk_scores.csv`; claims `aurka_*`, `pyl2_*`, `csnk_*`, `sl_*`. | All ranges recomputed and rewritten; AURKA_B reclassified as a confident miss rather than a consensus collapse; Fig. 4 callouts are now computed from the data. | Fixed |
| P3 | Major | REPORT §1, §5, §6; `report_2.md` §5–6; slide 8 | The "+1 two-ligand win" (REN A/A → A/B at scale12) depends on the rank-0 REN_B model being "nearer A" by 0.0077 Å (1.32098 vs 1.32864 Å) under a 10⁻⁶ Å tie rule; with any band ≥ 0.01 Å the baseline is a tie and the ML selector gains nothing. | `results/supplementary/g_tie_band_sensitivity.csv`, `g_narrow_nearer_holo_margins.csv`. | Claim demoted everywhere to "one tie-rule-dependent change"; margin and sensitivity table cited. | Fixed |
| P4 | Moderate | REPORT §5 | Stated that unit tests "confirm all 300 bound rows … 0 empty pockets / 0 incomplete features"; `test_features.py` only checks 30 pilot models. | Test source. | Sentence corrected; new `pocket_warning/test_pipeline.py` (9 tests) asserts the 300-row facts, join integrity, rank/confidence monotonicity, absence of ties, Kabsch reflection handling, score reproduction and LOPO reproduction. | Fixed |
| P5 | Moderate | REPORT §3; slide 3 | Hardware/timing claims (H200 `h200-02`, driver 580.95.05, 500 s / 489 s / 43 s, 0 failures) had no artifact. | `sacct` confirms node `h200-02`, jobs 329931 (4 m 42 s) and 329935 (16 m 44 s), exit 0; file timestamps give ≈492 s / ≈480 s per arm; no GPU visible from the login node and the compute node was busy during the audit, so the driver version is unverifiable. | `scripts/collect_provenance.py` → `results/provenance/`; text now quotes sacct and timestamp values and marks the driver version unverified. | Fixed / partly unverifiable |
| P6a | Moderate | REPORT §3 | MSA provenance undisclosed: 12 alignments are the local pilot alignments, 3 (GRIA2, HSP90AA1, MAPK14) are new ColabFold alignments. | `sampling/msa_manifest.csv`, `results/provenance/msa_manifest_check.csv` (all hashes match). | Disclosed. | Fixed |
| P6b | Moderate | REPORT §1 | "+38% diversity" is the bound-only warning feature itself (non-pocket superposition that the report itself calls inflatable). | Section g recomputes diversity on the rigid crystal core incl. apo: +27%, 13/15 proteins, p = 0.007. | Metric named; robustness check added; Holm-adjusted p (0.10) reported. | Fixed |
| P6c | Minor | REPORT §3 | "Python 3.11 suggested by the brief" — the brief is silent; the suggestion is in `sampling/README.md`. | Brief PDF. | Corrected. | Fixed |
| P6d | Moderate | REPORT §2 | "4 proteins (8 of 45 references) … 11 proteins (37 of 45)" conflates proteins with coordinate files. | `reference_origins.csv`: 8 files from the deposit, 37 mined, 4 of which belong to the original proteins. | Rewritten with the tabulation (section k). | Fixed |
| P6e | Minor | REPORT §3 | `hparams.yaml` contains `use_templates: true`, which a reader could read as contradicting "zero templates". | `processed/manifest.json`: 0 inputs with templates/constraints/affinity. | Explained in text and in `hparams_diff.txt`. | Fixed |
| P7 | Minor | code | Literal `2.0` in `score_samples.py`; hard-coded `cases.csv` path; no eligibility/coverage/rank-order checks; two different tie-break rules (warnings: larger rank; selection: smaller rank); chain IDs fixed to A/B; no OOD guard in `predict.py`; figure text hard-coded; `__pycache__` committed; no README/requirements/Makefile/.gitignore; absolute home path in the PyMOL script. | Code review. | `pocket_warning/selection.py` is the single rule source (smaller rank everywhere; no ties exist, outputs unchanged); `score_samples.py` takes `--cases-csv`/`--cutoff`, checks eligibility, mask coverage and confidence ordering; `features.py`/`predict.py` take chain arguments; the model bundle stores training ranges and `predict.py` flags out-of-range features and peer-count mismatch; figure text is computed; scaffolding added. | Fixed |
| P8 | Disclosed | REPORT §8 | N = 15 with 9 homologous kinases; apo ≈ B (< 1.1 Å) in 9/15 triples and eligibility ignores apo–B; TNKS2/REN clear eligibility by < 0.2 Å; no multiplicity control; pooled OOF AUROC mixes fold-specific probability scales; Precision@2 ceiling is 47/60; best selector chosen post hoc; 15-cluster bootstrap intervals are approximate. | `g_crystal_eligibility_margins.csv`; `b_paired_tests.csv` (Holm). | New limitation bullets; "significantly" removed where the Holm-adjusted p > 0.05. | Disclosed |

### Verified correct (no change needed)

* Kabsch superposition in both implementations (centering, SVD, proper-rotation correction) and the `label_seq_id` residue mapping, which is required because author numbering offsets differ between crystals of EGFR, GRIA2 and REN.
* Pocket masks reproduce from the 5 Å union rule; all crystal cross-distances in `cases.csv` reproduce; every triple satisfies the ≥ 2 Å apo–A and A–B rule (TNKS2 and REN only barely).
* `scores_scale15.csv`, `scores_scale12.csv` and `baseline/pilot_scores.csv` reproduce from the model files; `wrong_pocket` equals `own_pocket_rmsd > 2.0` for all 450 rows; rank 0 is the highest-confidence sample in all 90 groups; no exact ties anywhere.
* LOPO protocol follows `sampling/pocket_warning.md` exactly (4 features, `StandardScaler` + L2 logistic regression `C = 1`, scaler fit inside each fold, whole protein held out, export after evaluation); no crystal information reaches the features; the peer feature only uses models from the held-out protein's own fold.
* Every number in the master table (§4), the sampling table (§4), the equal-effort table (§5, except the one rounding corrected above) and the 15-row per-protein table (§7) matches the results CSVs.
* `hparams.yaml` of the two arms differ only in `step_scale`; 450 CIFs and 450 confidence JSONs present; 15 MSAs × 256 sequences with matching SHA-256; the diffusion-update equation and constants quoted in §3 match the installed Boltz 2.2.1 source; 44/45 crystals were released before the Boltz-2 cutoff (RCSB metadata), and the cutoff date is as stated in the Boltz-2 paper.

## 3. Claim verification

`scripts/check_report_claims.py` reads `audit/claims.yaml` (150 claims) and regenerates the four REPORT.md tables (41 rows) from the results CSVs. Result: **191 / 191 verified** (`results/supplementary/claim_verification.csv`). Each claim records the document, the literal snippet, the source file and key, and the formatted value; a claim fails if the snippet is absent, or the formatted source value differs from the quoted number. Values stored at 4 decimals that sit on a rounding half-point are quoted at 4 decimals in the text.

Reproduction status of the statistics that previously had no code:

| Statistic | Reproduced? | Note |
|---|---|---|
| Protein-clustered bootstrap CIs (AUROC, P@2, ΔAUROC) | Yes, to the 2nd–3rd decimal | Original seed unknown; the repository now fixes seed 20251206, B = 5000, resampling OOF rows by protein without refitting. |
| Wilcoxon p = 0.026 (diversity), 0.639 (RMSD), McNemar 0.5, sign test 0.5 | Yes, exactly | Test units documented (per-protein means; n = 15). Holm-adjusted p-values added. |
| p = 0.157 / 0.131 (warning comparisons) | **No** | Replaced by exact McNemar on errors caught (0.38 / 0.34). |
| Between-protein Spearman, within-protein macro AUROC, within-input Spearman and regret | Yes | ml_risk Spearman (+0.731) was missing from the table and is now filled in. |
| Univariate LOPO 0.783, climatology Brier 0.2468, BSS 0.193, slope 0.776, ECE 0.086 | Yes | ECE reproduces only with 5 equal-width bins; stated. |
| Arm-specific LOPO 0.730 / 0.741 | 0.730 / 0.7405 | Quoted at 4 dp. |
| Leave-one-superfamily-out 0.554 / Brier 0.292 / kinases 0.553 | Yes | Grouping now explicit in `e_superfamily_groups.csv`. |
| VIF 2.76 / 3.11, r = 0.795 | 2.75 / 3.11 / 0.795 | |
| Direct-fit vs A-frame ≤ 0.0015 Å, 0 flips; cutoff sweep; 19 near-cutoff draws | Yes, exactly | |
| Jaccard 0.740 (0.759 / 0.716) | Yes, with the benchmark union-pocket definition | Own-ligand definition gives 0.818; both reported with definitions. |
| GRIN1_B clashes 6/10 at 1.37–1.83 Å; CDK2_A displacement 5.9–10.7 Å; SMILES heavy-atom match | Yes, exactly | |
| Sequence identity < 22% | **No** | See P1c. |
| 44/45 pre-cutoff; resolution 1.20–3.31, median 2.10 | Yes | "1989–April 2023" corrected to deposited 1992–May 2022 / released 1994–April 2023. |
| Rigid-core peer RMSD 0.18–0.25 Å (HSP90AA1_B) | 0.14–0.20 Å (union pocket) / 0.18–0.23 Å (crystal mask) | Definition now stated. |

## 4. Methodological assessment

**Dataset and selection.** The 15 triples are internally consistent (same construct, verified residue-by-residue; three distinct PDB entries; rigid cores with 0.08–0.42 Å crystal-to-crystal RMSD). The ≥ 2 Å eligibility rule is applied to apo–A and A–B only; apo–B is unconstrained and is below 1.1 Å in 9 triples, so for those proteins an apo-shaped prediction counts as an accurate B pocket. The documents now say so and point to the two-ligand preference metric as the discriminating test. Nine of fifteen proteins are kinases with 26–42% pairwise identity, so the effective number of independent folds is six, which the leave-one-superfamily-out ablation makes visible. The core residue lists cannot be regenerated from code in the repository (they were curated by the instructor); this is recorded as a provenance gap rather than an error, because the cores are demonstrably rigid.

**Sampling design.** The two arms are a clean single-factor comparison (only `step_scale` differs; same seed, MSAs, device, steps, recycles, potentials off). Five samples per input is small for ensemble statistics, which the report acknowledges. The within-call samples share one trunk pass, so "five samples" are five diffusion draws, not five independent predictions; this is correctly described.

**Geometry.** Superposing every structure on crystal A's core and comparing in that frame is a defensible, disclosed convention; the direct-fit check bounds its effect at 0.0015 Å. The 10⁻⁶ Å tie rule is far below coordinate precision; the audit added a tie-band sensitivity analysis and the one outcome that depends on it is now flagged. The 2.0 Å accuracy cutoff is inherited from the brief; the sweep shows the headline counts move with it, and 19 draws sit within 0.15 Å of it.

**Selection and warning metrics.** All selectors draw from identical pools with one tie rule; the crystal oracle is kept separate. Precision@2 with a fixed budget is a fair equal-effort comparison, but 13 of the 60 warnings are unavoidable false alarms (blocks with fewer than two errors), so the ceiling is 47/60; the report quotes "% of oracle maximum" for this reason. Pooled out-of-fold AUROC penalises the ML model relative to a raw score because fifteen separately fitted models contribute probabilities on different scales; the report decomposes this correctly.

**ML model.** Specification-compliant, leakage-free and fully reproducible (LOPO re-run matches to 10⁻¹⁶). Given four features on 280 training rows per fold, the finding that `confidence_score` alone is as good or better is credible and is the honest conclusion. The suppressor sign flip of `local_pocket_plddt` is correctly attributed to collinearity.

**Statistics.** With N = 15 the study can only support directional statements. After the audit the documents (i) report every test's unit and p-value, (ii) apply Holm adjustment across the four pre-specified arm/selector comparisons, (iii) state that only the confidence-vs-ML pooled AUROC gap has a protein-clustered interval excluding zero, and (iv) label the best selector × arm cell as an observed maximum rather than a hypothesis test. Bootstrap percentile intervals from 15 clusters are approximate and are labelled as such.

**Provenance and reproducibility.** Everything from the scored CSVs onward is reproducible with `make all` in the pinned environment; scoring from the CIFs is reproducible with `make score`. Inference itself is reproducible in principle from `sampling/README.md` (same version, seed, MSAs) but depends on GPU determinism.

**Writing.** The corrected documents no longer contain a quantitative statement without a source table. "Significantly" is used only where an interval excludes zero or an adjusted p < 0.05.

## 5. What remains unverifiable from the repository

* GPU model and driver version (no GPU visible on the login node; `srun` to `h200-02` could not be scheduled during the audit). `sacct` confirms the node and partition (`h200`).
* The Boltz-printed per-arm wall times (500 s / 489 s / 43 s) that the original report quoted; the repository now quotes `sacct` and file-timestamp values instead.
* The exact bootstrap seed and the two p-values (0.157 / 0.131) used in the pre-audit text.
* How the core residue lists in `cases/moving/*.json` were curated.

## 6. Change log

Every textual change was applied by `audit/apply_report_corrections.py` from the `.orig` copies; the full before/after text of each change is in `audit/change_log.json`.

| ID | Document | Finding | Reason |
|---|---|---|---|
| C01 | `REPORT.md` | P6d | Attribution counts cite reference_origins.csv: 8 crystal files came from the student deposit; the 4 original proteins contribute 12 references, 4 of which were mined. |
| C02 | `REPORT.md` | P1/P6b | Diversity claim: report Holm-adjusted p, name the metric, and add the core-frame robustness check (section g). |
| C03 | `REPORT.md` | P1 | State that the diversity increase is the only arm effect with unadjusted p < 0.05 and that it does not survive Holm adjustment on the primary metric. |
| C04 | `REPORT.md` | P1/P3 | Executive summary item 4: reproducible CI, the REN change is not robust to the tie rule, honest within-protein AUROC rounding, corrected pLDDT/consensus ranges. |
| C05 | `REPORT.md` | P5 | Timing/hardware claims now point at SLURM accounting and file timestamps; driver version marked unverifiable; MSA provenance and the Python-version source corrected; hparams use_templates flag explained. |
| C06 | `REPORT.md` | P1 | Cutoff sweep and frame check now cite the supplementary tables that compute them. |
| C07 | `REPORT.md` | P4 | The unit tests did not check the 300 production rows; the new pipeline tests do. |
| C08 | `REPORT.md` | P3 | Per-protein audit: McNemar p-values replace unreproducible values. |
| C09 | `REPORT.md` | P3 | Selection bullet: the REN two-ligand change is a single, tie-rule-dependent protein. |
| C10 | `REPORT.md` | P1 | VIF rounded from the computed 2.755. |
| C11 | `REPORT.md` | P1 | Statistics table: reproducible bootstrap CIs (seeded), ml_risk Spearman filled in, within-protein AUROC at 4 dp. |
| C12 | `REPORT.md` | P1 | Header of the statistics section: name the script, seed and multiplicity policy. |
| C13 | `REPORT.md` | P1 | Within-protein tie wording, ECE binning stated, arm-specific AUROC at 4 dp. |
| C14 | `REPORT.md` | P1 | LOSO grouping is now an explicit table. |
| C15 | `REPORT.md` | P2 | Case study 1: corrected per-input ranges; rigid-core peer RMSD now computed (section g). |
| C16 | `REPORT.md` | P1 | Pose pathology numbers: state which Jaccard definition is quoted and cite the table. |
| C17 | `REPORT.md` | P1 | Sequence-identity claim corrected: the kinases share ~40% identity, which strengthens, not weakens, the fold-dominance caveat. |
| C18 | `REPORT.md` | P1 | PDB date audit now computed from RCSB metadata; cutoff cited; year range corrected. |
| C19 | `REPORT.md` | P8 | Add the eligibility-margin, apo≈B confound, post-hoc selector and multiplicity caveats. |
| C20 | `REPORT.md` | P1 | Reproduction block lists provenance, supplementary statistics, tests and the claim checker. |
| C21 | `REPORT.md` | P1 | Reference 1 now points at the peer-reviewed Boltz-2 text that states the cutoff. |
| C22 | `REPORT.md` | P1 | Top-1 regret quoted at 4 dp because two values sit at a rounding half-point. |
| C23 | `REPORT.md` | P1 | scale12 Boltz-confidence AUROC is 0.80649 (rounds to 0.806, not 0.807). |
| C24 | `REPORT.md` | P5 | Driver version could not be verified from any artifact; sacct confirms only the node. |
| C25 | `report_2.md` | P1 | Lay report: diversity sentence carries the multiplicity caveat and the robustness check. |
| C26 | `report_2.md` | P1/P3 | Lay report: CI from the seeded bootstrap; Renin rescue marked as tie-rule dependent. |
| C27 | `report_2.md` | P3 | Lay report: Renin selection win is not robust. |
| C28 | `report_2.md` | P3 | Lay report Story 2: state the fragility explicitly. |
| C29 | `report_2.md` | P2 | Lay report Story 1: computed ranges; AURKA is not a tight ensemble; rigid-core agreement corrected. |
| C30 | `report_2.md` | P8 | Lay report closing caveats: diversity is not multiplicity-robust; kinases are homologous. |
| C31 | `report_2.md` | P8 | Lay report: kinase homology. |
| C32 | `PRESENTATION_OUTLINE.md` | P5 | Slide 3: provenance-backed run description. |
| C33 | `PRESENTATION_OUTLINE.md` | P1 | Slide 3: diversity claim with robustness check. |
| C34 | `PRESENTATION_OUTLINE.md` | P1 | Slide 7: VIF value. |
| C35 | `PRESENTATION_OUTLINE.md` | P2 | Slide 8: computed ranges; AURKA_B is not tight. |
| C36 | `PRESENTATION_OUTLINE.md` | P3 | Slide 8: Renin is tie-rule dependent. |
| C37 | `PRESENTATION_OUTLINE.md` | P8 | Slide 9: honest statistics line. |
| C38 | `scripts/inspect_examples.pml` | P7 | Repository-relative instructions and computed rigid-core numbers. |
| C39 | `scripts/inspect_examples.pml` | P1 | Rigid-core peer RMSD values from results/supplementary/g_core_frame_diversity.csv. |

## 7. Reproduce the audit

```bash
make reports        # regenerate the corrected documents from *.orig
make all            # provenance, features, LOPO, tables, supplementary statistics, figures, tests, claim check
make verify         # tests + claim check only
```

New or changed code: `pocket_warning/selection.py`, `pocket_warning/test_pipeline.py`, `scripts/supplementary/*`, `scripts/collect_provenance.py`, `scripts/check_report_claims.py`, `audit/apply_report_corrections.py`, `audit/claims.yaml`, `Makefile`, `requirements.txt`, `README.md`, `.gitignore`; edits to `scripts/score_samples.py`, `scripts/analyze_benchmark.py`, `scripts/make_figures.py`, `pocket_warning/features.py`, `pocket_warning/train_eval.py`, `pocket_warning/predict.py`. No result CSV or JSON changed (`results/provenance/pre_audit_checksums.txt`, enforced by `test_pipeline.py`); the model bundle `pocket_warning_model.joblib` was re-exported with identical coefficients plus training-range metadata.
