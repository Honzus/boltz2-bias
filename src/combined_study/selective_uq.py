"""Unified selective prediction (LOPO & LOFO), hierarchical UQ, and collapse-regime taxonomy.

Evaluates 300 ligand-bound predictions (15 proteins x 2 ligands x 2 step_scales x 5 draws)
under strict protein-level (15-fold LOPO) and superfamily-level (6-fold LOFO) cross-validation,
comparing internal confidence/ensemble features against zero-leakage physical clash observables
and parameter-free baselines.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from combined_study.config import SUPERFAMILY_MAP, StudyPaths
from combined_study.physics_audit import INTERNAL_FEATURE_COLS


def _build_lr_pipeline() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(penalty="l2", C=1.0, solver="lbfgs", max_iter=1000, random_state=0)),
    ])


def load_bound_with_labels(physics_df: pd.DataFrame, paths: StudyPaths) -> pd.DataFrame:
    """Join zero-leakage bound features with crystal evaluation scores strictly for evaluation."""
    s15 = pd.read_csv(paths.require(paths.cohort_a_dir / "scores" / "scores_scale15.csv", "scores_scale15.csv"))
    s12 = pd.read_csv(paths.require(paths.cohort_a_dir / "scores" / "scores_scale12.csv", "scores_scale12.csv"))
    scores = pd.concat([s15, s12], ignore_index=True)
    scores_b = scores[scores["state"].isin(["A", "B"])].copy()

    keys = ["protein", "state", "job", "arm", "rank"]
    merged = physics_df.merge(
        scores_b[
            keys
            + [
                "confidence_score",
                "ligand_iptm",
                "own_pocket_rmsd",
                "wrong_pocket",
                "rmsd_to_apo",
                "rmsd_to_A",
                "rmsd_to_B",
                "nearer_holo",
            ]
        ],
        on=keys,
        how="inner",
        suffixes=("", "_scorer"),
    )
    if len(merged) != 300:
        raise ValueError(f"Expected 300 merged bound rows, got {len(merged)}")
    if not np.allclose(merged["confidence_score"], merged["confidence_score_scorer"], atol=1e-7):
        raise ValueError("confidence_score mismatch between physics_audit and scorer CSV")
    if not np.allclose(merged["ligand_iptm"], merged["ligand_iptm_scorer"], atol=1e-7):
        raise ValueError("ligand_iptm mismatch between physics_audit and scorer CSV")
    merged = merged.drop(columns=["confidence_score_scorer", "ligand_iptm_scorer"])
    if (merged["flag_incomplete_features"] != 0).any():
        raise ValueError("Incomplete features found in bound physics feature table")

    merged["superfamily"] = merged["protein"].map(SUPERFAMILY_MAP)
    if merged["superfamily"].isna().any():
        raise ValueError("Unmapped protein in SUPERFAMILY_MAP")
    return merged.sort_values(["arm", "protein", "state", "rank"]).reset_index(drop=True)


def run_grouped_oof_lr(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    group_col: str,
) -> np.ndarray:
    """Strict LeaveOneGroupOut L2 logistic regression with preprocessing fit inside each fold."""
    X = df[list(feature_cols)].to_numpy(dtype=np.float64)
    y = df["wrong_pocket"].to_numpy(dtype=int)
    groups = df[group_col].to_numpy()

    oof = np.full(len(df), np.nan, dtype=np.float64)
    for tr, te in LeaveOneGroupOut().split(X, y, groups):
        pipe = _build_lr_pipeline()
        pipe.fit(X[tr], y[tr])
        oof[te] = pipe.predict_proba(X[te])[:, 1]
    return oof


def _equal_effort_top2(df: pd.DataFrame, risk_col: str) -> Tuple[int, int, float, Dict[str, int]]:
    """Flag top 2 highest-risk of 10 bound models per (protein, arm), tie-break smaller rank."""
    tp_total = 0
    n_warn = 0
    tp_by_prot: Dict[str, int] = {p: 0 for p in sorted(df["protein"].unique())}
    for (_, prot), grp in df.groupby(["arm", "protein"], sort=True):
        top2 = grp.sort_values([risk_col, "rank"], ascending=[False, True], kind="mergesort").head(2)
        tp = int(top2["wrong_pocket"].sum())
        tp_total += tp
        n_warn += len(top2)
        tp_by_prot[str(prot)] += tp
    fp_total = n_warn - tp_total
    prec = tp_total / n_warn if n_warn > 0 else float("nan")
    return tp_total, fp_total, prec, tp_by_prot


def _protein_clustered_bootstrap(
    df: pd.DataFrame,
    risk_col: str,
    n_boot: int = 5000,
    seed: int = 0,
) -> Dict[str, Tuple[float, float]]:
    """Protein-clustered bootstrap 95% CIs for pooled AUROC and equal-effort Precision@2."""
    rng = np.random.default_rng(seed)
    proteins = sorted(df["protein"].unique())
    n_prot = len(proteins)
    prot_y = [df[df["protein"] == p]["wrong_pocket"].to_numpy(dtype=int) for p in proteins]
    prot_s = [df[df["protein"] == p][risk_col].to_numpy(dtype=np.float64) for p in proteins]

    # Pre-compute per-protein TP counts out of 4 warnings (2 per arm)
    _, _, _, tp_by_prot = _equal_effort_top2(df, risk_col)
    tp_vec = np.array([tp_by_prot[p] for p in proteins], dtype=np.float64)

    aurocs: List[float] = []
    precs: List[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n_prot, size=n_prot)
        precs.append(float(tp_vec[idx].sum() / (4.0 * n_prot)))
        y_b = np.concatenate([prot_y[i] for i in idx])
        if y_b.min() == y_b.max():
            continue
        s_b = np.concatenate([prot_s[i] for i in idx])
        aurocs.append(float(roc_auc_score(y_b, s_b)))

    return {
        "auroc_ci95": (float(np.percentile(aurocs, 2.5)), float(np.percentile(aurocs, 97.5))),
        "prec2_ci95": (float(np.percentile(precs, 2.5)), float(np.percentile(precs, 97.5))),
    }


def _hierarchical_diagnostics(df: pd.DataFrame, risk_col: str) -> Dict[str, float]:
    """Decompose pooled discrimination into between-protein, within-protein, and within-input metrics."""
    # Between-protein Spearman rho (mean risk score vs. protein error rate across 15 proteins)
    prot_agg = df.groupby("protein").agg(mean_risk=(risk_col, "mean"), err_rate=("wrong_pocket", "mean"))
    between_rho = float(spearmanr(prot_agg["mean_risk"], prot_agg["err_rate"]).statistic)

    # Macro within-protein AUROC over mixed-class proteins (13 proteins)
    within_aucs: List[float] = []
    for _, grp in df.groupby("protein"):
        y_p = grp["wrong_pocket"].to_numpy()
        if y_p.min() != y_p.max():
            within_aucs.append(float(roc_auc_score(y_p, grp[risk_col].to_numpy())))
    macro_within_auc = float(np.mean(within_aucs)) if within_aucs else float("nan")

    # Within-input Spearman rho (5 draws vs own_pocket_rmsd) and Top-1 Regret vs Oracle (A)
    within_rhos: List[float] = []
    regrets: List[float] = []
    for _, grp in df.groupby(["arm", "protein", "state"]):
        r_vals = grp[risk_col].to_numpy()
        e_vals = grp["own_pocket_rmsd"].to_numpy()
        if np.std(r_vals) > 0 and np.std(e_vals) > 0:
            val = float(spearmanr(r_vals, e_vals).statistic)
            if np.isfinite(val):
                within_rhos.append(val)
        picked = grp.sort_values([risk_col, "rank"], ascending=[True, True], kind="mergesort").iloc[0]
        regrets.append(float(picked["own_pocket_rmsd"] - e_vals.min()))

    return {
        "between_protein_spearman": between_rho,
        "macro_within_protein_auroc": macro_within_auc,
        "n_mixed_proteins": len(within_aucs),
        "within_input_mean_spearman": float(np.mean(within_rhos)) if within_rhos else float("nan"),
        "within_input_top1_regret_A": float(np.mean(regrets)) if regrets else float("nan"),
    }


def _best_of_five_selection(df: pd.DataFrame, risk_col: str, arm: str) -> Dict[str, object]:
    """Select lowest-risk of 5 draws per (protein, state) for a given arm and score accuracy & A/B preference."""
    sub = df[df["arm"] == arm]
    picks = []
    for _, grp in sub.groupby(["protein", "state"], sort=True):
        picks.append(grp.sort_values([risk_col, "rank"], ascending=[True, True], kind="mergesort").iloc[0])
    pdf = pd.DataFrame(picks)
    acc = int((pdf["wrong_pocket"] == 0).sum())
    both_own = both_same = neither = 0
    for _, pgrp in pdf.groupby("protein"):
        by_s = {r["state"]: r["nearer_holo"] for _, r in pgrp.iterrows()}
        if by_s["A"] == "A" and by_s["B"] == "B":
            both_own += 1
        elif by_s["A"] == by_s["B"] and by_s["A"] in ("A", "B"):
            both_same += 1
        else:
            neither += 1
    return {
        f"{arm}_bound_acc_of_30": acc,
        f"{arm}_both_own_of_15": both_own,
        f"{arm}_both_same_of_15": both_same,
        f"{arm}_swap_or_tie_of_15": neither,
        f"{arm}_med_rmsd_A": round(float(pdf["own_pocket_rmsd"].median()), 3),
    }


def build_collapse_taxonomy(df: pd.DataFrame) -> pd.DataFrame:
    """Classify all 60 bound 5-sample pools into Rank-0 Accurate, Selection Miss, Compressive, or Permissive Collapse."""
    rows: List[Dict[str, object]] = []
    for (arm, protein, state), grp in df.groupby(["arm", "protein", "state"], sort=True):
        g = grp.sort_values("rank").reset_index(drop=True)
        r0 = g.iloc[0]
        n_acc = int((g["wrong_pocket"] == 0).sum())
        n_pb_clash = int(g["posebusters_clash_flag"].sum())
        n_sev_clash = int(g["severe_clash_flag"].sum())
        max_ov = float(g["max_vdw_overlap_A"].max())
        min_d = float(g["min_interatomic_dist_A"].min())

        if int(r0["wrong_pocket"]) == 0:
            regime = "Rank0_Accurate"
            mechanism = "Top-confidence draw within 2.0 A of own crystal"
        elif n_acc >= 1:
            regime = "Selection_Miss"
            mechanism = "Accurate mode sampled in pool (>=1/5) but missed by rank 0"
        elif n_pb_clash >= 1:
            regime = "Compressive_Collapse_0of5"
            mechanism = "0/5 accurate with PoseBusters steric clash (constricted wrong pocket)"
        else:
            regime = "Permissive_Collapse_0of5"
            mechanism = "0/5 accurate and 0/5 steric clashes (spacious/alternate wrong pocket)"

        rows.append({
            "arm": arm,
            "protein": protein,
            "superfamily": str(r0["superfamily"]),
            "state": state,
            "regime": regime,
            "n_accurate_of_5": n_acc,
            "rank0_rmsd_A": round(float(r0["own_pocket_rmsd"]), 3),
            "oracle_best_rmsd_A": round(float(g["own_pocket_rmsd"].min()), 3),
            "rank0_nearer_holo": str(r0["nearer_holo"]),
            "mean_confidence": round(float(g["confidence_score"].mean()), 4),
            "mean_ligand_iptm": round(float(g["ligand_iptm"].mean()), 4),
            "mean_pocket_plddt": round(float(g["local_pocket_plddt"].mean()), 2),
            "median_peer_pocket_rmsd_A": round(float(g["peer_pocket_rmsd_median"].median()), 3),
            "median_peer_ligand_rmsd_A": round(float(g["peer_ligand_rmsd_median_A"].median()), 3),
            "n_posebusters_clashes_of_5": n_pb_clash,
            "n_severe_clashes_of_5": n_sev_clash,
            "min_interatomic_dist_A": round(min_d, 3),
            "max_vdw_overlap_A": round(max_ov, 3),
            "mechanism_note": mechanism,
        })

    return pd.DataFrame(rows).sort_values(["arm", "protein", "state"]).reset_index(drop=True)


def run_selective_uq_evaluation(
    physics_df: pd.DataFrame,
    paths: StudyPaths,
    n_boot: int = 5000,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run full LOPO/LOFO selective-prediction suite, taxonomy classification, and write outputs."""
    df = load_bound_with_labels(physics_df, paths)

    # Fit strict out-of-fold models (LOPO & LOFO)
    cols_4 = list(INTERNAL_FEATURE_COLS)
    cols_5 = cols_4 + ["max_vdw_overlap_A"]
    cols_6 = cols_5 + ["peer_ligand_rmsd_median_A"]

    df["risk_ml4_lopo"] = run_grouped_oof_lr(df, cols_4, "protein")
    df["risk_ml4_lofo"] = run_grouped_oof_lr(df, cols_4, "superfamily")
    df["risk_ml5_phys_lopo"] = run_grouped_oof_lr(df, cols_5, "protein")
    df["risk_ml5_phys_lofo"] = run_grouped_oof_lr(df, cols_5, "superfamily")
    df["risk_ml6_phys_pose_lopo"] = run_grouped_oof_lr(df, cols_6, "protein")
    df["risk_ml6_phys_pose_lofo"] = run_grouped_oof_lr(df, cols_6, "superfamily")

    # Parameter-free risk scores (higher = higher predicted error risk)
    df["risk_neg_conf"] = -df["confidence_score"]
    df["risk_neg_iptm"] = -df["ligand_iptm"]
    df["risk_neg_plddt"] = -df["local_pocket_plddt"]
    df["risk_peer_rmsd"] = df["peer_pocket_rmsd_median"]
    df["risk_vdw_overlap"] = df["max_vdw_overlap_A"]
    df["risk_severe_clash_plus_conf"] = df["severe_clash_flag"].astype(float) * 10.0 - df["confidence_score"]

    # Oracle ceiling for equal-effort Top-2/10 warnings across 30 (protein, arm) blocks
    oracle_catchable = 0
    for _, grp in df.groupby(["arm", "protein"]):
        oracle_catchable += min(2, int(grp["wrong_pocket"].sum()))

    method_specs = [
        ("ML Risk (4 internal features)", "LOPO (15 proteins)", "risk_ml4_lopo", True),
        ("ML Risk (4 internal features)", "LOFO (6 superfamilies)", "risk_ml4_lofo", True),
        ("ML Risk + PoseBusters Clash (5 features)", "LOPO (15 proteins)", "risk_ml5_phys_lopo", True),
        ("ML Risk + PoseBusters Clash (5 features)", "LOFO (6 superfamilies)", "risk_ml5_phys_lofo", True),
        ("ML Risk + Clash + Ligand Disp (6 features)", "LOPO (15 proteins)", "risk_ml6_phys_pose_lopo", True),
        ("ML Risk + Clash + Ligand Disp (6 features)", "LOFO (6 superfamilies)", "risk_ml6_phys_pose_lofo", True),
        ("Boltz confidence_score (parameter-free)", "Zero-training (invariant)", "risk_neg_conf", False),
        ("Severe Clash Gate + Boltz conf (parameter-free)", "Zero-training (invariant)", "risk_severe_clash_plus_conf", False),
        ("Boltz ligand_iptm (parameter-free)", "Zero-training (invariant)", "risk_neg_iptm", False),
        ("Local pocket pLDDT (parameter-free)", "Zero-training (invariant)", "risk_neg_plddt", False),
        ("Peer pocket RMSD median (parameter-free)", "Zero-training (invariant)", "risk_peer_rmsd", False),
        ("PoseBusters max vdW overlap (parameter-free)", "Zero-training (invariant)", "risk_vdw_overlap", False),
    ]

    y = df["wrong_pocket"].to_numpy(dtype=int)
    rows: List[Dict[str, object]] = []
    for method_name, cv_regime, col, is_prob in method_specs:
        scores = df[col].to_numpy(dtype=np.float64)
        auroc = float(roc_auc_score(y, scores))
        auprc = float(average_precision_score(y, scores))
        brier = float(brier_score_loss(y, scores)) if is_prob else float("nan")
        tp, fp, prec2, _ = _equal_effort_top2(df, col)
        cis = _protein_clustered_bootstrap(df, col, n_boot=n_boot, seed=0)
        hier = _hierarchical_diagnostics(df, col)
        sel15 = _best_of_five_selection(df, col, "scale15")
        sel12 = _best_of_five_selection(df, col, "scale12")

        rows.append({
            "method": method_name,
            "cv_regime": cv_regime,
            "score_col": col,
            "pooled_auroc": round(auroc, 4),
            "pooled_auroc_ci95_lo": round(cis["auroc_ci95"][0], 4),
            "pooled_auroc_ci95_hi": round(cis["auroc_ci95"][1], 4),
            "pooled_auprc": round(auprc, 4),
            "brier_score": round(brier, 4) if np.isfinite(brier) else np.nan,
            "top2_warnings": tp + fp,
            "top2_tp": tp,
            "top2_fp": fp,
            "top2_precision": round(prec2, 4),
            "top2_precision_ci95_lo": round(cis["prec2_ci95"][0], 4),
            "top2_precision_ci95_hi": round(cis["prec2_ci95"][1], 4),
            "pct_of_oracle_catchable": round(100.0 * tp / oracle_catchable, 1),
            "between_protein_spearman": round(hier["between_protein_spearman"], 4),
            "macro_within_protein_auroc": round(hier["macro_within_protein_auroc"], 4),
            "within_input_mean_spearman": round(hier["within_input_mean_spearman"], 4),
            "within_input_top1_regret_A": round(hier["within_input_top1_regret_A"], 4),
            **sel15,
            **sel12,
        })

    t7_df = pd.DataFrame(rows)
    t8_df = build_collapse_taxonomy(df)

    paths.tables_dir.mkdir(parents=True, exist_ok=True)
    t7_df.to_csv(paths.tables_dir / "t7_selective_prediction_lopo_lofo.csv", index=False)
    t8_df.to_csv(paths.tables_dir / "t8_collapse_regime_taxonomy.csv", index=False)
    df.to_csv(paths.tables_dir / "bound300_oof_predictions.csv", index=False)
    return t7_df, t8_df, df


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
