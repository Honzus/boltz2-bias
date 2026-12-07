"""(d) Calibration of the out-of-fold ML risk probabilities."""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

from .common import r4, write_csv


def ece(p: np.ndarray, y: np.ndarray, n_bins: int, strategy: str) -> Dict:
    if strategy == "uniform":
        edges = np.linspace(0.0, 1.0, n_bins + 1)
    elif strategy == "quantile":
        edges = np.quantile(p, np.linspace(0, 1, n_bins + 1))
        edges[0], edges[-1] = 0.0, 1.0
    else:
        raise ValueError(strategy)
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, n_bins - 1)
    total = 0.0
    bins = []
    for b in range(n_bins):
        m = idx == b
        if m.sum() == 0:
            continue
        conf, acc = p[m].mean(), y[m].mean()
        total += m.sum() / len(p) * abs(acc - conf)
        bins.append({"bin": b, "lower": r4(edges[b]), "upper": r4(edges[b + 1]), "n": int(m.sum()), "mean_pred": r4(conf), "frac_errors": r4(acc)})
    return {"ece": r4(total), "n_bins": n_bins, "strategy": strategy, "bins": bins}


def run(oof: pd.DataFrame, out_dir) -> Dict:
    p = oof["ml_risk"].to_numpy(float)
    y = oof["wrong_pocket"].to_numpy(int)
    base = y.mean()
    brier = brier_score_loss(y, p)
    clim = brier_score_loss(y, np.full_like(p, base))
    logit = np.log(p / (1 - p)).reshape(-1, 1)
    cox = LogisticRegression(penalty=None, solver="lbfgs", max_iter=1000).fit(logit, y)
    variants = [ece(p, y, 5, "uniform"), ece(p, y, 10, "uniform"), ece(p, y, 5, "quantile")]
    rows = [{"n_bins": v["n_bins"], "strategy": v["strategy"], "ece": v["ece"]} for v in variants]
    bins_table = pd.DataFrame([{"n_bins": v["n_bins"], "strategy": v["strategy"], **b} for v in variants for b in v["bins"]])
    write_csv(bins_table, out_dir, "d_calibration_bins.csv")
    write_csv(pd.DataFrame(rows), out_dir, "d_calibration_ece.csv")
    return {"n": int(len(p)), "base_rate": r4(base), "brier_oof": r4(brier), "brier_climatology": r4(clim),
            "brier_skill_score": r4(1 - brier / clim), "calibration_slope": r4(cox.coef_[0][0]),
            "calibration_intercept": r4(cox.intercept_[0]),
            "ece": {f"{v['n_bins']}_bins_{v['strategy']}": v["ece"] for v in variants},
            "ece_reported_definition": "5 equal-width probability bins"}
