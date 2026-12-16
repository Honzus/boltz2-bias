"""(a) Protein-clustered bootstrap confidence intervals.

The 300 ligand-bound rows are clustered in 15 proteins, so proteins (not rows) are the
resampling unit. Each replicate draws 15 proteins with replacement and concatenates all
their out-of-fold rows; no model is refit (the OOF risk of each row is fixed), so a
replicate measures sampling variability of the evaluation only. Percentile intervals
with 15 clusters are approximate and somewhat anti-conservative.

Section a of ``make supplementary``. Reads results/pocket_warning/heldout_risk_scores.csv. Writes a_bootstrap_ci.csv to results/supplementary/.
Run one section alone: ``PYTHONPATH=. python -m analysis.supplementary.run_all --only a``.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .common import PROTEINS, RISK_SCORES, SEED, r4, risk_values, write_csv


def _per_protein_blocks(oof: pd.DataFrame, k: int = 2) -> pd.DataFrame:
    """TP of the top-k flags per (arm, protein) block for each score (smaller-rank tie-break)."""
    from pocket_warning.selection import flag_top_k
    rows = []
    for protein in PROTEINS:
        row = {"protein": protein}
        for name in RISK_SCORES:
            col, sign = RISK_SCORES[name]
            sub = oof[oof["protein"] == protein]
            flagged = flag_top_k(sub, col, ascending=(sign < 0), k=k)
            row[f"tp_{name}"] = int(flagged["wrong_pocket"].sum())
            row["n_flags"] = int(len(flagged))
        rows.append(row)
    return pd.DataFrame(rows).set_index("protein")


def run(oof: pd.DataFrame, out_dir, n_boot: int = 5000, seed: int = SEED) -> Dict:
    """Section a. Bootstrap 95% intervals (``n_boot`` resamples of the 15 proteins, random ``seed``) for AUROC and
    Top-2 warning precision of each risk score. ``oof`` is results/pocket_warning/heldout_risk_scores.csv
    (300 bound predictions, each scored by a model that never saw its protein).
    Writes a_bootstrap_ci.csv to ``out_dir``; returns the point estimates and intervals.
    """
    rng = np.random.default_rng(seed)
    by_protein = {p: oof[oof["protein"] == p] for p in PROTEINS}
    blocks = _per_protein_blocks(oof)
    names = list(RISK_SCORES)

    point = {}
    y = oof["wrong_pocket"].to_numpy(int)
    for name in names:
        point[f"auroc_{name}"] = roc_auc_score(y, risk_values(oof, name))
        point[f"precision_at_2_{name}"] = blocks[f"tp_{name}"].sum() / blocks["n_flags"].sum()
    point["delta_auroc_confidence_minus_ml"] = point["auroc_confidence_score"] - point["auroc_ml_risk"]

    draws = {k: [] for k in point}
    n_skipped = 0
    for _ in range(n_boot):
        sample = rng.choice(PROTEINS, size=len(PROTEINS), replace=True)
        rep = pd.concat([by_protein[p] for p in sample], ignore_index=True)
        yy = rep["wrong_pocket"].to_numpy(int)
        if yy.min() == yy.max():
            n_skipped += 1
            continue
        aucs = {}
        for name in names:
            aucs[name] = roc_auc_score(yy, risk_values(rep, name))
            draws[f"auroc_{name}"].append(aucs[name])
            tp = sum(blocks.loc[p, f"tp_{name}"] for p in sample)
            n = sum(blocks.loc[p, "n_flags"] for p in sample)
            draws[f"precision_at_2_{name}"].append(tp / n)
        draws["delta_auroc_confidence_minus_ml"].append(aucs["confidence_score"] - aucs["ml_risk"])

    rows = []
    summary = {"n_boot": n_boot, "n_replicates_skipped_single_class": n_skipped, "seed": seed, "unit": "protein"}
    for key, values in draws.items():
        arr = np.asarray(values)
        lo, hi = np.percentile(arr, [2.5, 97.5])
        rows.append({"statistic": key, "point_estimate": r4(point[key]), "ci95_low": r4(lo), "ci95_high": r4(hi),
                     "bootstrap_mean": r4(arr.mean()), "bootstrap_sd": r4(arr.std(ddof=1))})
        summary[key] = {"point": r4(point[key]), "ci95": [r4(lo), r4(hi)]}
    summary["delta_auroc_ci_excludes_zero"] = bool(summary["delta_auroc_confidence_minus_ml"]["ci95"][0] > 0
                                                   or summary["delta_auroc_confidence_minus_ml"]["ci95"][1] < 0)
    write_csv(pd.DataFrame(rows), out_dir, "a_bootstrap_ci.csv")
    return summary
