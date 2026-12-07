"""(k) Tabulate the provenance of the 45 reference structures and 45 pilot predictions."""
from __future__ import annotations

from typing import Dict

import pandas as pd

from .common import ROOT, r4


def run(out_dir) -> Dict:
    ro = pd.read_csv(ROOT / "reference_origins.csv")
    jobs = pd.read_csv(ROOT / "jobs.csv")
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
