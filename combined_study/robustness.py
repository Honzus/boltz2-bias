"""Robustness tables t9 (accuracy threshold sensitivity) and t10 (paired AUROC differences).

Reads   the out-of-fold prediction table built by warning_evaluation.py (300 rows, one per
        ligand-bound Boltz-2 sample, with the label `wrong_pocket` and every risk score).
Writes  results/tables/t9_threshold_sensitivity.csv and results/tables/t10_paired_auroc_deltas.csv.
Run     as part of `python -m combined_study.run_all` (`make all`).
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from combined_study.config import StudyPaths


# ---------------------------------------------------------------------------
# Robustness tables (t9, t10): threshold sensitivity and paired AUROC deltas.
# Added after the 2026-12-07 referee review; they do not alter t1-t8.
# ---------------------------------------------------------------------------

ACCURACY_THRESHOLDS_A: Tuple[float, ...] = (1.5, 1.75, 2.0, 2.25, 2.5, 3.0)
SEVERE_CLASH_SWEEP_A: Tuple[float, ...] = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.50)

PAIRED_AUROC_CONTRASTS: Tuple[Tuple[str, str, str], ...] = (
    ("Severe clash gate + conf  minus  Boltz conf", "risk_severe_clash_plus_conf", "risk_neg_conf"),
    ("ML6 (LOPO)  minus  Boltz conf", "risk_ml6_phys_pose_lopo", "risk_neg_conf"),
    ("ML6 (LOPO)  minus  ML4 (LOPO)", "risk_ml6_phys_pose_lopo", "risk_ml4_lopo"),
    ("ML4 (LOFO)  minus  ML4 (LOPO)", "risk_ml4_lofo", "risk_ml4_lopo"),
    ("Boltz conf  minus  ligand_iptm", "risk_neg_conf", "risk_neg_iptm"),
    ("Boltz conf  minus  ML4 (LOPO)", "risk_neg_conf", "risk_ml4_lopo"),
)


def build_threshold_sensitivity(df: pd.DataFrame) -> pd.DataFrame:
    """t9: how the accuracy / support-failure counts move with the 2.0 A pocket-error cut-off."""
    rows: List[Dict[str, object]] = []
    best = df.groupby(["arm", "protein", "state"])["own_pocket_rmsd"].min()
    r0 = df[df["rank"] == 0]
    for thr in ACCURACY_THRESHOLDS_A:
        for arm in ("scale15", "scale12"):
            b = best.loc[arm]
            r = r0[r0["arm"] == arm]
            sub = df[df["arm"] == arm]
            rows.append({
                "threshold_A": thr,
                "arm": arm,
                "rank0_bound_accurate_of_30": int((r["own_pocket_rmsd"] <= thr).sum()),
                "oracle_bound_accurate_of_30": int((b <= thr).sum()),
                "inputs_0of5_of_30": int((b > thr).sum()),
                "raw_draw_error_rate": round(float((sub["own_pocket_rmsd"] > thr).mean()), 3),
            })
    out = pd.DataFrame(rows)
    # How many of the 2.0 A "0/5" inputs sit within 0.5 A of the cut-off
    zero = best[best > 2.0]
    out["n_0of5_at_2p0_with_best_below_2p5"] = int((zero < 2.5).sum())
    out["n_0of5_at_2p0_total"] = int(len(zero))
    return out


def build_paired_auroc_deltas(df: pd.DataFrame, n_boot: int = 5000, seed: int = 0) -> pd.DataFrame:
    """t10: protein-clustered paired bootstrap of AUROC differences, plus severe-clash sweep."""
    rng = np.random.default_rng(seed)
    y = df["wrong_pocket"].to_numpy(dtype=int)
    proteins = sorted(df["protein"].unique())
    idx = {p: np.where(df["protein"].to_numpy() == p)[0] for p in proteins}
    rows: List[Dict[str, object]] = []

    boot_idx = [np.concatenate([idx[p] for p in rng.choice(proteins, len(proteins))]) for _ in range(n_boot)]
    boot_idx = [ii for ii in boot_idx if y[ii].min() != y[ii].max()]

    for label, col_a, col_b in PAIRED_AUROC_CONTRASTS:
        a = df[col_a].to_numpy(dtype=np.float64)
        b = df[col_b].to_numpy(dtype=np.float64)
        deltas = np.array([roc_auc_score(y[ii], a[ii]) - roc_auc_score(y[ii], b[ii]) for ii in boot_idx])
        rows.append({
            "kind": "paired_auroc_delta",
            "contrast": label,
            "score_a": col_a,
            "score_b": col_b,
            "auroc_a": round(float(roc_auc_score(y, a)), 4),
            "auroc_b": round(float(roc_auc_score(y, b)), 4),
            "delta_point": round(float(roc_auc_score(y, a) - roc_auc_score(y, b)), 4),
            "delta_ci95_lo": round(float(np.percentile(deltas, 2.5)), 4),
            "delta_ci95_hi": round(float(np.percentile(deltas, 97.5)), 4),
            "frac_boot_delta_le_0": round(float(np.mean(deltas <= 0)), 3),
            "n_boot_used": int(len(boot_idx)),
        })

    # Severe-clash gate without GRIN1 (the only input with >=0.25 A overlaps besides one CDK2_A draw)
    m = (df["protein"] != "GRIN1").to_numpy()
    rows.append({
        "kind": "auroc_excluding_GRIN1",
        "contrast": "Severe clash gate + conf vs Boltz conf, GRIN1 removed (280 rows)",
        "score_a": "risk_severe_clash_plus_conf",
        "score_b": "risk_neg_conf",
        "auroc_a": round(float(roc_auc_score(y[m], df["risk_severe_clash_plus_conf"].to_numpy()[m])), 4),
        "auroc_b": round(float(roc_auc_score(y[m], df["risk_neg_conf"].to_numpy()[m])), 4),
        "delta_point": np.nan, "delta_ci95_lo": np.nan, "delta_ci95_hi": np.nan,
        "frac_boot_delta_le_0": np.nan, "n_boot_used": 0,
    })

    # Severe-clash threshold sweep: the 0.25 A cut-off was chosen on these same 300 rows
    for thr in SEVERE_CLASH_SWEEP_A:
        flag = (df["max_vdw_overlap_A"] >= thr)
        sub = df[flag]
        gate = flag.astype(float) * 10.0 - df["confidence_score"]
        rows.append({
            "kind": "severe_clash_threshold_sweep",
            "contrast": f"max_vdw_overlap_A >= {thr:.2f}",
            "score_a": f"n_flagged={int(flag.sum())}",
            "score_b": f"n_distinct_inputs={int(sub.groupby(['protein', 'state']).ngroups)}",
            "auroc_a": round(float(roc_auc_score(y, gate)), 4),
            "auroc_b": round(float(roc_auc_score(y, -df["confidence_score"])), 4),
            "delta_point": round(float(sub["wrong_pocket"].mean()), 3) if len(sub) else np.nan,
            "delta_ci95_lo": np.nan, "delta_ci95_hi": np.nan,
            "frac_boot_delta_le_0": np.nan, "n_boot_used": 0,
        })
    out = pd.DataFrame(rows)
    out = out.rename(columns={"delta_point": "delta_point_or_precision"})
    return out


def build_robustness_tables(oof_df: pd.DataFrame, paths: StudyPaths, n_boot: int = 5000) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Write t9 (threshold sensitivity) and t10 (paired AUROC deltas + clash sweep)."""
    t9 = build_threshold_sensitivity(oof_df)
    t10 = build_paired_auroc_deltas(oof_df, n_boot=n_boot)
    t9.to_csv(paths.tables_dir / "t9_threshold_sensitivity.csv", index=False)
    t10.to_csv(paths.tables_dir / "t10_paired_auroc_deltas.csv", index=False)
    return t9, t10
