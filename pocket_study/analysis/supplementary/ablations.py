"""(e) LOPO ablations: univariate confidence, arm-specific models and leave-one-superfamily-out.

Section e of ``make supplementary``. Reads results/pocket_warning/heldout_risk_scores.csv. Writes e_*.csv to results/supplementary/.
Run one section alone: ``PYTHONPATH=. python -m analysis.supplementary.run_all --only e``.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut

from .common import ARMS, SUPERFAMILY, r4, write_csv


def _lopo(df: pd.DataFrame, cols: List[str], groups: np.ndarray) -> np.ndarray:
    """Leave-one-group-out predictions: for each group, fit the warning model on the others and predict that group.
    Returns one risk probability per row of ``df`` using feature columns ``cols``.
    """
    from pocket_warning.train_eval import build_pipeline
    X = df[cols].to_numpy(float)
    y = df["wrong_pocket"].to_numpy(int)
    oof = np.full(len(df), np.nan)
    for tr, te in LeaveOneGroupOut().split(X, y, groups):
        pipe = build_pipeline().fit(X[tr], y[tr])
        oof[te] = pipe.predict_proba(X[te])[:, 1]
    return oof


def run(oof: pd.DataFrame, out_dir) -> Dict:
    """Section e. Re-fit the warning model with fewer inputs (confidence only), per arm, and leaving out a whole
    protein family; check the full model is reproduced exactly. ``oof`` is results/pocket_warning/heldout_risk_scores.csv
    (300 bound predictions, each scored by a model that never saw its protein).
    Writes e_*.csv to ``out_dir``; returns the numbers for the summary JSON.
    """
    from pocket_warning.features import FEATURE_COLS
    from pocket_warning.selection import flag_top_k
    cols = list(FEATURE_COLS)
    y = oof["wrong_pocket"].to_numpy(int)
    prot = oof["protein"].to_numpy()
    out: Dict = {}

    full = _lopo(oof, cols, prot)
    assert np.allclose(full, oof["ml_risk"], atol=1e-9), "LOPO re-run does not reproduce heldout_risk_scores.csv"
    out["full_model_lopo_auroc"] = r4(roc_auc_score(y, full))

    uni = _lopo(oof, ["confidence_score"], prot)
    out["univariate_confidence_lopo"] = {"auroc": r4(roc_auc_score(y, uni)), "raw_confidence_auroc": r4(roc_auc_score(y, -oof["confidence_score"]))}

    arm_specific = {}
    for arm in ARMS:
        sub = oof[oof.arm == arm].reset_index(drop=True)
        risk = _lopo(sub, cols, sub["protein"].to_numpy())
        arm_specific[arm] = {"auroc": r4(roc_auc_score(sub["wrong_pocket"], risk)), "n": int(len(sub)),
                             "pooled_model_auroc_on_this_arm": r4(roc_auc_score(sub["wrong_pocket"], sub["ml_risk"]))}
    out["arm_specific_lopo"] = arm_specific

    fam = oof["protein"].map(SUPERFAMILY).to_numpy()
    loso = _lopo(oof, cols, fam)
    tmp = oof.assign(loso_risk=loso)
    flagged = flag_top_k(tmp, "loso_risk", ascending=False, k=2)
    per_family = {}
    for f in sorted(set(fam)):
        m = fam == f
        per_family[f] = {"n": int(m.sum()), "n_errors": int(y[m].sum()),
                         "auroc": r4(roc_auc_score(y[m], loso[m])) if 0 < y[m].sum() < m.sum() else None,
                         "proteins": sorted(set(prot[m]))}
    out["leave_one_superfamily_out"] = {"n_folds": int(len(set(fam))), "auroc": r4(roc_auc_score(y, loso)),
                                        "brier": r4(brier_score_loss(y, loso)), "climatology_brier": r4(brier_score_loss(y, np.full(len(y), y.mean()))),
                                        "precision_at_2_tp": int(flagged["wrong_pocket"].sum()), "precision_at_2_n": int(len(flagged)),
                                        "per_family": per_family}
    tmp[["arm", "protein", "state", "rank", "wrong_pocket", "ml_risk", "loso_risk"]].to_csv(out_dir / "e_loso_risk_scores.csv", index=False)
    write_csv(pd.DataFrame([{"protein": p, "superfamily": s} for p, s in SUPERFAMILY.items()]), out_dir, "e_superfamily_groups.csv")
    return out
