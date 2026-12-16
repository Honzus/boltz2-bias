"""(k) Tabulate the provenance of the 45 reference structures and 45 pilot predictions.

Section k of ``make supplementary``. Reads data/reference_origins.csv, data/jobs.csv, sampling/msa_manifest.csv. Writes no CSV; its numbers go to supplementary_summary.json.
Run one section alone: ``PYTHONPATH=. python -m analysis.supplementary.run_all --only k``.
"""
from __future__ import annotations

from typing import Dict

import pandas as pd

from .common import ROOT


def run(out_dir) -> Dict:
    """Section k. Count how many reference structures and pilot predictions came from the student deposit versus
    were mined or generated here, from data/reference_origins.csv, data/jobs.csv and sampling/msa_manifest.csv.
    Returns a dict of counts for the summary JSON; writes no file.
    """
    ro = pd.read_csv(ROOT / "data" / "reference_origins.csv")
    jobs = pd.read_csv(ROOT / "data" / "jobs.csv")
    msa = pd.read_csv(ROOT / "sampling" / "msa_manifest.csv")
    student_proteins = sorted(ro.loc[ro.experimental_coordinates_in_student_deposit == 1, "protein"].unique())
    return {"n_references": int(len(ro)),
            "experimental_coordinates_from_student_deposit": int(ro.experimental_coordinates_in_student_deposit.sum()),
            "experimental_coordinates_from_pdb_mining": int((ro.experimental_coordinates_in_student_deposit == 0).sum()),
            "proteins_with_any_student_coordinates": student_proteins,
            "references_of_those_proteins_total": int(ro.protein.isin(student_proteins).sum()),
            "references_of_those_proteins_mined": int((ro.protein.isin(student_proteins) & (ro.experimental_coordinates_in_student_deposit == 0)).sum()),
            "pilot_predictions_archived_from_students": int(ro.prediction_in_student_deposit.sum()),
            "pilot_predictions_generated_locally": int((ro.prediction_in_student_deposit == 0).sum()),
            "jobs_csv_archived_flag_sum": int(jobs.archived.sum()),
            "msa_sources": msa.source.value_counts().to_dict(),
            "msa_proteins_new_colabfold": sorted(msa.loc[msa.source.str.contains("ColabFold"), "protein"].tolist())}
