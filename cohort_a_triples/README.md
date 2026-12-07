# Protein Pocket Benchmark — Can Boltz-2 find the right pocket when the ligand changes?

A 15-protein benchmark of ligand-induced pocket rearrangement (apo / holo A / holo B, all ≥ 2 Å
apart), 450 Boltz-2 predictions (two `step_scale` arms × 5 diffusion samples), and a
leave-one-protein-out pocket-error warning model. `REPORT.md` is the technical report,
`report_2.md` the lay-audience version, `PRESENTATION_OUTLINE.md` the slide plan, and
`AUDIT.md` the academic-rigour audit that produced the current versions of those documents.

## Layout

| Path | Contents |
|---|---|
| `student_project_brief.pdf`, `START_HERE.md` | The assignment and packet guide |
| `cases.csv`, `cases/moving/*.json`, `structures/*.cif.gz` | 15 triples, frozen core/pocket residue masks, 45 crystal structures |
| `sampling/inputs/*.yaml`, `sampling/msa/*.a3m`, `sampling/msa_manifest.csv` | 45 Boltz inputs and their fixed alignments |
| `runs/scale15`, `runs/scale12` | Raw Boltz-2 outputs (225 CIFs + confidence JSONs per arm) |
| `scores_scale15.csv`, `scores_scale12.csv` | Crystal-scored pocket errors for all 450 models |
| `scripts/triple.py`, `scripts/score_samples.py` | Geometry: core superposition, pocket Cα RMSD, two-ligand preference |
| `pocket_warning/` | Feature extraction, LOPO training/evaluation, shared selection rules, CLI predictor, tests |
| `scripts/analyze_benchmark.py`, `scripts/make_figures.py` | Master tables and figures |
| `scripts/supplementary/` | Every statistic quoted in the reports (bootstrap, paired tests, calibration, ablations, geometry, pose pathology, sequence identity, PDB metadata) |
| `scripts/collect_provenance.py` | SLURM accounting, environment freeze, hparams diff, file inventory |
| `scripts/check_report_claims.py`, `audit/claims.yaml` | Verifies every number in the documents against its source table |
| `audit/apply_report_corrections.py`, `audit/change_log.json` | Reproducible corrections from the `.orig` documents |
| `results/` | `benchmark/`, `pocket_warning/`, `supplementary/`, `provenance/`, `figures/` |
| `baseline/` | The earlier one-sample pilot (models, scores, gallery) |

## Environment

Python 3.12 with the pinned packages in `requirements.txt` (Boltz 2.2.1, gemmi 0.6.5,
scikit-learn 1.6.1, …). The Makefile defaults to `/home/richtj28/boltz-env/bin/python`;
override with `make PY=python …`. `rsvg-convert` is needed for PNG figures. Section j of the
supplementary analysis queries the public RCSB Data API once and caches the responses.

## Reproduce

```bash
make all          # provenance → features → LOPO → tables → supplementary stats → figures → tests + claim check
make score        # re-score the 450 models from the CIFs (optional; outputs are byte-identical to the committed CSVs)
make verify       # unit + pipeline tests, then check every quoted number against its source
make reports      # regenerate REPORT.md, report_2.md, PRESENTATION_OUTLINE.md from the .orig files + change log
```

The Boltz inference commands themselves are in `sampling/README.md`.

## Key definitions

* **Pocket error**: Cα RMSD over the frozen pocket residues after Kabsch superposition on the
  disjoint rigid core; accurate if ≤ 2.0 Å.
* **Selectors** choose one of five samples per input with exact ties broken toward the smaller
  Boltz rank (`pocket_warning/selection.py`); the crystal oracle is reported separately.
* **Two-ligand preference**: which holo crystal each selected bound model is nearer to; a swap
  or a tie (|ΔRMSD| ≤ 1e-6 Å by default; sensitivity in `results/supplementary/g_tie_band_sensitivity.csv`)
  counts as neither.
