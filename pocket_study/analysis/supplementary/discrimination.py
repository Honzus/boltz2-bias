"""(c) Decomposition of discrimination into between-protein, within-protein and within-input parts.

Section c of ``make supplementary``. Reads results/pocket_warning/heldout_risk_scores.csv. Writes c_*.csv to results/supplementary/.
Run one section alone: ``PYTHONPATH=. python -m analysis.supplementary.run_all --only c``.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

from .common import PROTEINS, RISK_SCORES, r4, risk_values, write_csv


def run(oof: pd.DataFrame, out_dir) -> Dict:
    """Section c. Split the ability of each risk score to rank wrong pockets into: which proteins are hard
    (between protein), which inputs of one protein are wrong (within protein), and which of the 5 samples of
    one input is best (within input). ``oof`` is results/pocket_warning/heldout_risk_scores.csv
    (300 bound predictions, each scored by a model that never saw its protein).
    Writes c_*.csv to ``out_dir``; returns the numbers.
    """
    from pocket_warning.selection import pick_best_of_five
    out: Dict = {}
    names = list(RISK_SCORES)

    # Between-protein: protein error rate vs protein mean score (raw score orientation, as in the report)
    prot = oof.groupby("protein").agg(error_rate=("wrong_pocket", "mean"), **{n: (RISK_SCORES[n][0], "mean") for n in names})
    between = {}
    for n in names:
        rho, p = stats.spearmanr(prot["error_rate"], prot[n])
        between[n] = {"spearman_rho_raw_score_vs_error_rate": r4(rho), "p_value": r4(p)}
    out["between_protein"] = between

    # Within-protein macro AUROC over proteins with both classes
    within_rows = []
    for protein in PROTEINS:
        sub = oof[oof.protein == protein]
        y = sub["wrong_pocket"].to_numpy(int)
        row = {"protein": protein, "n": len(sub), "n_errors": int(y.sum()), "mixed": int(0 < y.sum() < len(y))}
        for n in names:
            row[f"auroc_{n}"] = roc_auc_score(y, risk_values(sub, n)) if row["mixed"] else np.nan
        within_rows.append(row)
    within = pd.DataFrame(within_rows)
    out["within_protein_macro_auroc"] = {"n_mixed_proteins": int(within["mixed"].sum()),
                                         "single_class_proteins": within.loc[within.mixed == 0, "protein"].tolist(),
                                         **{n: r4(within[f"auroc_{n}"].mean()) for n in names}}
    write_csv(within, out_dir, "c_within_protein_auroc.csv")

    # Within-input: Spearman between risk and own RMSD among the 5 draws; top-1 regret vs oracle
    input_rows = []
    for (arm, protein, state), grp in oof.groupby(["arm", "protein", "state"], sort=True):
        row = {"arm": arm, "protein": protein, "state": state, "oracle_rmsd": grp["own_pocket_rmsd"].min()}
        for n in names:
            col, sign = RISK_SCORES[n]
            rho = stats.spearmanr(sign * grp[col], grp["own_pocket_rmsd"]).correlation
            row[f"spearman_{n}"] = rho
            # risk-direction sign: +1 means higher = riskier, so the preferred pick is the minimum (ascending)
            pick = pick_best_of_five(grp, col, ascending=(sign > 0)).iloc[0]
            row[f"regret_{n}"] = pick["own_pocket_rmsd"] - row["oracle_rmsd"]
        input_rows.append(row)
    inputs = pd.DataFrame(input_rows)
    out["within_input"] = {n: {"mean_spearman": r4(inputs[f"spearman_{n}"].mean()),
                               "mean_top1_regret_A": r4(inputs[f"regret_{n}"].mean()),
                               "n_inputs": int(len(inputs))} for n in names}
    write_csv(inputs, out_dir, "c_within_input_spearman_regret.csv")
    return out
