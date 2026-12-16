"""(f) Feature correlation matrix and variance inflation factors.

Section f of ``make supplementary``. Reads results/pocket_warning/heldout_risk_scores.csv. Writes f_feature_correlation.csv to results/supplementary/.
Run one section alone: ``PYTHONPATH=. python -m analysis.supplementary.run_all --only f``.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from .common import r4, write_csv


def run(oof: pd.DataFrame, out_dir) -> Dict:
    """Section f. Pearson correlation between the warning-model features, and each feature's variance inflation
    factor (VIF; how well the other features predict it, 1 = not at all, above 10 = strongly redundant).
    ``oof`` is results/pocket_warning/heldout_risk_scores.csv
    (300 bound predictions, each scored by a model that never saw its protein). Writes f_feature_correlation.csv to ``out_dir``; returns the numbers.
    """
    from pocket_warning.features import FEATURE_COLS
    cols = list(FEATURE_COLS)
    X = oof[cols].to_numpy(float)
    corr = pd.DataFrame(np.corrcoef(X, rowvar=False), index=cols, columns=cols)
    vif = {}
    for i, c in enumerate(cols):
        others = np.delete(X, i, axis=1)
        A = np.column_stack([np.ones(len(X)), others])
        beta, *_ = np.linalg.lstsq(A, X[:, i], rcond=None)
        resid = X[:, i] - A @ beta
        r2 = 1 - resid.var() / X[:, i].var()
        vif[c] = r4(1 / (1 - r2))
    point_biserial = {c: r4(np.corrcoef(oof[c], oof["wrong_pocket"])[0, 1]) for c in cols}
    write_csv(corr.round(4).reset_index().rename(columns={"index": "feature"}), out_dir, "f_feature_correlation.csv")
    return {"pearson": {a: {b: r4(corr.loc[a, b]) for b in cols} for a in cols}, "vif": vif,
            "pearson_with_wrong_pocket": point_biserial}
