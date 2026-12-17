"""Leave-One-Protein-Out (LOPO) training, evaluation, and export for the pocket-error warning model.

Plain-language summary: a small logistic regression predicts "will this predicted
ligand pocket be wrong (> 2 A pocket RMSD)?" from four numbers available without the
crystal structure (see pocket_warning/features.py). "Leave-one-protein-out" (LOPO)
means: for each of the 15 proteins in turn, train on the other 14 and score the
held-out protein. All 5 samples of a protein stay together, so the model is never
tested on a protein it has seen; this mimics meeting a new protein. Outputs go to
--out-dir (held-out risk scores, comparison tables, final model .joblib).

Implements the zero-leakage pocket-warning protocol (see root README.md):
- 300 ligand-bound samples across 15 proteins (2 ligands x 2 arms x 5 samples).
- 4 prediction-time features: confidence_score, ligand_iptm, local_pocket_plddt,
  peer_pocket_rmsd_median.
- Pipeline: StandardScaler + L2 LogisticRegression(C=1.0), fit strictly on the 14
  training proteins inside each LOPO fold.
- Equal-effort warning comparison: flag top 2 of 10 bound models per (protein, arm),
  comparing ML risk vs. confidence_score, ligand_iptm, and local_pocket_plddt alone.
- Best-of-5 structure selection comparison: lowest held-out ML risk vs. highest
  confidence_score and highest ligand_iptm with deterministic tie-breaking (smaller rank).
- Final tool export fit on all 15 proteins ONLY after out-of-fold evaluation completes.

Run::

    make train
    # = PYTHONPATH=. python -m pocket_warning.train_eval --features results/features_bound.csv \
    #     --scores data/scores/scores_scale15.csv data/scores/scores_scale12.csv --out-dir results/pocket_warning

Reads the feature table from ``make features`` and the two score CSVs (only to get the labels:
``wrong_pocket`` is 1 when the pocket RMSD to the experiment exceeds 2.0 A). AUROC (area under
the ROC curve) measures how well a score ranks wrong pockets above correct ones: 1.0 is perfect,
0.5 is chance.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from pocket_warning.features import FEATURE_COLS
from pocket_warning.selection import flag_top_k, pick_best_of_five, two_ligand_counts


def build_pipeline() -> Pipeline:
    """The warning model: standardise the 4 features (zero mean, unit variance), then L2-regularised logistic regression (C=1.0)."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(penalty="l2", C=1.0, solver="lbfgs", max_iter=1000, random_state=0)),
    ])


def load_and_merge(features_csv: Path, score_csvs: Sequence[Path]) -> pd.DataFrame:
    """Read the feature table and the score CSVs, then join them with ``load_and_merge_frames``."""
    feat = pd.read_csv(features_csv)
    score_frames = [pd.read_csv(p) for p in score_csvs]
    return load_and_merge_frames(feat, score_frames)


def load_and_merge_frames(features_df: pd.DataFrame, score_frames: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """Join prediction-time features with crystal-derived labels for training and evaluation.

    Inputs: ``features_df`` is the table of ``make features`` (one row per bound prediction with the
    four features and the flag columns); ``score_frames`` are the data/scores/scores_<arm>.csv tables
    of the same arms, of which only the ligand-bound rows (state A or B) are used.
    Output: one row per bound prediction, sorted by arm, protein, state and rank, with every
    feature column plus the crystal-derived columns own_pocket_rmsd, wrong_pocket (the label),
    rmsd_to_apo, rmsd_to_A, rmsd_to_B and nearer_holo. Raises ValueError if the two sides do not
    match row for row, if the confidence values read by the two programs differ, or if a feature
    row is incomplete.
    """
    feat = features_df
    scores = pd.concat(list(score_frames), ignore_index=True)
    scores_bound = scores[scores["state"].isin(["A", "B"])].copy()

    key_cols = ["protein", "state", "job", "arm", "rank"]
    merged = feat.merge(
        scores_bound[
            key_cols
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
        on=key_cols,
        how="inner",
        suffixes=("", "_scorer"),
    )
    if len(merged) != len(feat) or len(merged) != len(scores_bound):
        raise ValueError(
            f"Merge mismatch: features={len(feat)}, bound_scores={len(scores_bound)}, merged={len(merged)}"
        )

    # Verify exact match on confidence JSON values between feature reader and scorer
    if not np.allclose(merged["confidence_score"], merged["confidence_score_scorer"], atol=1e-7):
        raise ValueError("confidence_score mismatch between feature extractor and score_samples.py")
    if not np.allclose(merged["ligand_iptm"], merged["ligand_iptm_scorer"], atol=1e-7):
        raise ValueError("ligand_iptm mismatch between feature extractor and score_samples.py")
    merged = merged.drop(columns=["confidence_score_scorer", "ligand_iptm_scorer"])

    if (merged["flag_incomplete_features"] != 0).any():
        bad = merged[merged["flag_incomplete_features"] != 0][key_cols + ["flag_empty_pocket", "flag_no_peers"]]
        raise ValueError(f"Incomplete features detected in {len(bad)} rows:\n{bad}")

    return merged.sort_values(["arm", "protein", "state", "rank"]).reset_index(drop=True)


def run_lopo_cv(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run strict Leave-One-Protein-Out cross-validation across all 15 proteins."""
    X = df[list(FEATURE_COLS)].to_numpy(dtype=np.float64)
    y = df["wrong_pocket"].to_numpy(dtype=int)
    groups = df["protein"].to_numpy()  # one group per protein: all its rows are held out together, since rows of one protein are not independent

    logo = LeaveOneGroupOut()
    oof_risk = np.full(len(df), np.nan, dtype=np.float64)
    fold_rows: List[Dict[str, object]] = []

    for train_idx, test_idx in logo.split(X, y, groups):
        held_out_protein = str(groups[test_idx[0]])
        assert len(set(groups[test_idx])) == 1
        assert held_out_protein not in set(groups[train_idx])

        pipe = build_pipeline()
        pipe.fit(X[train_idx], y[train_idx])
        probs = pipe.predict_proba(X[test_idx])[:, 1]
        oof_risk[test_idx] = probs

        coefs = pipe.named_steps["clf"].coef_[0]
        intercept = float(pipe.named_steps["clf"].intercept_[0])
        fold_rows.append({
            "held_out_protein": held_out_protein,
            "n_train": len(train_idx),
            "n_test": len(test_idx),
            "test_errors": int(y[test_idx].sum()),
            "intercept": intercept,
            **{f"coef_{col}": float(c) for col, c in zip(FEATURE_COLS, coefs)},
        })

    out = df.copy()
    out["ml_risk"] = oof_risk
    fold_df = pd.DataFrame(fold_rows).sort_values("held_out_protein").reset_index(drop=True)
    return out, fold_df


def evaluate_equal_effort_warnings(
    df: pd.DataFrame,
    top_k: int = 2,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Flag top_k highest-risk models out of 10 bound models per (protein, arm).

    Deterministic tie-breaking (pocket_warning.selection): exact score ties go to the
    smaller Boltz rank, the same rule used for best-of-five selection. No exact ties occur
    in the benchmark data, so the rule never changes a count here.
    """
    methods = [
        ("ML Risk (4 features, LOPO)", "ml_risk", False),         # higher = more risky
        ("Boltz Confidence (lowest)", "confidence_score", True),  # lower = more risky
        ("Ligand ipTM (lowest)", "ligand_iptm", True),            # lower = more risky
        ("Local Pocket pLDDT (lowest)", "local_pocket_plddt", True),
    ]

    per_protein_rows: List[Dict[str, object]] = []
    for (arm, protein), grp in df.groupby(["arm", "protein"], sort=True):
        n_models = len(grp)
        n_errors = int(grp["wrong_pocket"].sum())
        max_catchable = min(top_k, n_errors)
        row: Dict[str, object] = {
            "arm": arm,
            "protein": protein,
            "n_models": n_models,
            "n_errors": n_errors,
            "max_catchable_at_k": max_catchable,
        }
        for label, col, ascending in methods:
            flagged = flag_top_k(grp, col, ascending, k=top_k, group_cols=("arm", "protein"))
            tp = int(flagged["wrong_pocket"].sum())
            fp = int(len(flagged) - tp)
            short = col
            row[f"tp_{short}"] = tp
            row[f"fp_{short}"] = fp
        per_protein_rows.append(row)

    per_prot_df = pd.DataFrame(per_protein_rows)

    summary_rows: List[Dict[str, object]] = []
    present_arms = list(per_prot_df["arm"].unique())
    ordered_arms = [a for a in ("scale15", "scale12") if a in present_arms] + sorted(
        a for a in present_arms if a not in ("scale15", "scale12")
    )
    scopes = [(arm, per_prot_df[per_prot_df["arm"] == arm]) for arm in ordered_arms]
    scopes.append(("combined", per_prot_df))

    for scope, sub in scopes:
        total_warnings = int(len(sub) * top_k)
        total_errors = int(sub["n_errors"].sum())
        oracle_catchable = int(sub["max_catchable_at_k"].sum())
        raw_sub = df if scope == "combined" else df[df["arm"] == scope]
        y_true = raw_sub["wrong_pocket"].to_numpy(dtype=int)

        for label, col, ascending in methods:
            tp = int(sub[f"tp_{col}"].sum())
            fp = int(sub[f"fp_{col}"].sum())
            # Discrimination metrics across all samples in scope (higher score -> error)
            score_err = -raw_sub[col].to_numpy(dtype=float) if ascending else raw_sub[col].to_numpy(dtype=float)
            auroc = float(roc_auc_score(y_true, score_err)) if len(np.unique(y_true)) == 2 else float("nan")
            auprc = float(average_precision_score(y_true, score_err)) if len(np.unique(y_true)) == 2 else float("nan")
            brier = (
                float(brier_score_loss(y_true, raw_sub[col].to_numpy(dtype=float)))
                if col == "ml_risk" and len(raw_sub) > 0
                else float("nan")
            )
            summary_rows.append({
                "scope": scope,
                "method": label,
                "column": col,
                "warnings_issued": total_warnings,
                "errors_caught_tp": tp,
                "false_alarms_fp": fp,
                "precision_at_k": round(tp / total_warnings, 4) if total_warnings else float("nan"),
                "recall_of_all_errors": round(tp / total_errors, 4) if total_errors else float("nan"),
                "recall_of_catchable": round(tp / oracle_catchable, 4) if oracle_catchable else float("nan"),
                "total_errors": total_errors,
                "oracle_catchable_at_k": oracle_catchable,
                "auroc": round(auroc, 4),
                "auprc": round(auprc, 4),
                "brier": round(brier, 4) if not np.isnan(brier) else "",
            })

    summary_df = pd.DataFrame(summary_rows)
    return summary_df, per_prot_df


def summarize_bound_selection(picks: pd.DataFrame, arm: str, selector_name: str) -> Dict[str, object]:
    """Compute bound accuracy (/30) and two-ligand preference (/15) for one selector & arm."""
    sub = picks[picks["arm"] == arm]
    bound_acc = int((sub["wrong_pocket"] == 0).sum())
    n_bound = int(len(sub))

    counts = two_ligand_counts(sub)

    return {
        "arm": arm,
        "selector": selector_name,
        "bound_accurate": bound_acc,
        "bound_total": n_bound,
        "both_own": counts["both_own"],
        "both_same": counts["both_same"],
        "neither": counts["neither"],
        "mean_pocket_rmsd": round(float(sub["own_pocket_rmsd"].mean()), 4),
        "median_pocket_rmsd": round(float(sub["own_pocket_rmsd"].median()), 4),
    }


def compare_selectors_paired(
    picks_ml: pd.DataFrame,
    picks_ref: pd.DataFrame,
    ref_name: str,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute exact wins, ties, and losses of ML risk selection vs. a reference selector."""
    merged = picks_ml.merge(
        picks_ref,
        on=["arm", "protein", "state"],
        suffixes=("_ml", "_ref"),
    )
    merged["same_sample"] = merged["rank_ml"] == merged["rank_ref"]
    # Accuracy win/tie/loss (binary <= 2 A)
    merged["acc_outcome"] = np.where(
        (merged["wrong_pocket_ml"] == 0) & (merged["wrong_pocket_ref"] == 1),
        "ML_win",
        np.where(
            (merged["wrong_pocket_ml"] == 1) & (merged["wrong_pocket_ref"] == 0),
            f"{ref_name}_win",
            "tie",
        ),
    )
    # Continuous RMSD delta (negative = ML picked closer to crystal)
    merged["rmsd_delta_ml_minus_ref"] = merged["own_pocket_rmsd_ml"] - merged["own_pocket_rmsd_ref"]
    merged["rmsd_outcome"] = np.where(
        merged["same_sample"] | (merged["rmsd_delta_ml_minus_ref"].abs() <= 1e-6),
        "tie",
        np.where(merged["rmsd_delta_ml_minus_ref"] < 0, "ML_win", f"{ref_name}_win"),
    )

    summary_rows = []
    for scope, sub in [("scale15", merged[merged["arm"] == "scale15"]),
                       ("scale12", merged[merged["arm"] == "scale12"]),
                       ("combined", merged)]:
        summary_rows.append({
            "scope": scope,
            "baseline": ref_name,
            "n_inputs": len(sub),
            "same_sample_chosen": int(sub["same_sample"].sum()),
            "different_sample_chosen": int((~sub["same_sample"]).sum()),
            "acc_ml_wins": int((sub["acc_outcome"] == "ML_win").sum()),
            "acc_ties": int((sub["acc_outcome"] == "tie").sum()),
            "acc_baseline_wins": int((sub["acc_outcome"] == f"{ref_name}_win").sum()),
            "rmsd_ml_wins": int((sub["rmsd_outcome"] == "ML_win").sum()),
            "rmsd_ties": int((sub["rmsd_outcome"] == "tie").sum()),
            "rmsd_baseline_wins": int((sub["rmsd_outcome"] == f"{ref_name}_win").sum()),
            "mean_rmsd_delta": round(float(sub["rmsd_delta_ml_minus_ref"].mean()), 4),
        })
    return pd.DataFrame(summary_rows), merged


def export_final_model(df: pd.DataFrame, out_dir: Path) -> Dict[str, object]:
    """Fit final pipeline on all 15 proteins (300 rows) ONLY after out-of-fold evaluation."""
    X = df[list(FEATURE_COLS)].to_numpy(dtype=np.float64)
    y = df["wrong_pocket"].to_numpy(dtype=int)
    pipe = build_pipeline()
    pipe.fit(X, y)

    model_path = out_dir / "pocket_warning_model.joblib"
    joblib.dump(
        {
            "pipeline": pipe,
            "feature_cols": list(FEATURE_COLS),
            "n_samples": len(df),
            "n_proteins": int(df["protein"].nunique()),
            "positive_rate": float(y.mean()),
            # Training-range metadata so predict.py can warn about out-of-distribution inputs
            "feature_ranges": {col: [float(df[col].min()), float(df[col].max())] for col in FEATURE_COLS},
            "n_peers_at_training": int(df["n_peers"].iloc[0]) if "n_peers" in df.columns else None,
        },
        model_path,
    )

    scaler: StandardScaler = pipe.named_steps["scaler"]
    clf: LogisticRegression = pipe.named_steps["clf"]
    meta = {
        "feature_cols": list(FEATURE_COLS),
        "n_samples": len(df),
        "n_proteins": int(df["protein"].nunique()),
        "n_errors": int(y.sum()),
        "positive_rate": round(float(y.mean()), 4),
        "intercept": float(clf.intercept_[0]),
        "standardized_coefficients": {
            col: float(c) for col, c in zip(FEATURE_COLS, clf.coef_[0])
        },
        "scaler_mean": {col: float(m) for col, m in zip(FEATURE_COLS, scaler.mean_)},
        "scaler_scale": {col: float(s) for col, s in zip(FEATURE_COLS, scaler.scale_)},
    }
    (out_dir / "final_model_summary.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Run leave-one-protein-out evaluation and export the final model and tables to ``--out-dir``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True, help="CSV from pocket_warning/features.py")
    parser.add_argument("--scores", type=Path, nargs="+", required=True, help="Scorer CSVs (scale15, scale12)")
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory for LOPO results and exported tool")
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    df = load_and_merge(args.features, args.scores)
    oof_df, fold_df = run_lopo_cv(df)

    # Save 300-row out-of-fold risk scores
    oof_path = args.out_dir / "heldout_risk_scores.csv"
    oof_df.to_csv(oof_path, index=False)
    fold_df.to_csv(args.out_dir / "lopo_fold_coefficients.csv", index=False)

    # 1. Equal-effort warning comparison (top 2 of 10 per protein & arm)
    warn_summary, warn_by_prot = evaluate_equal_effort_warnings(oof_df, top_k=2)
    warn_summary.to_csv(args.out_dir / "warning_comparison_summary.csv", index=False)
    warn_by_prot.to_csv(args.out_dir / "warning_comparison_by_protein.csv", index=False)

    # 2. Best-of-5 structure selection comparison
    picks_conf = pick_best_of_five(oof_df, "confidence_score", ascending=False)
    picks_iptm = pick_best_of_five(oof_df, "ligand_iptm", ascending=False)
    picks_ml = pick_best_of_five(oof_df, "ml_risk", ascending=True)
    picks_plddt = pick_best_of_five(oof_df, "local_pocket_plddt", ascending=False)

    sel_rows = []
    for arm in sorted(oof_df["arm"].unique()):
        sel_rows.append(summarize_bound_selection(picks_conf, arm, "Boltz confidence (rank 0)"))
        sel_rows.append(summarize_bound_selection(picks_iptm, arm, "Ligand ipTM"))
        sel_rows.append(summarize_bound_selection(picks_ml, arm, "Held-out ML risk"))
        sel_rows.append(summarize_bound_selection(picks_plddt, arm, "Local pocket pLDDT"))
    sel_df = pd.DataFrame(sel_rows)
    sel_df.to_csv(args.out_dir / "selection_comparison.csv", index=False)

    wtl_conf, detail_conf = compare_selectors_paired(picks_ml, picks_conf, "Boltz_conf")
    wtl_iptm, detail_iptm = compare_selectors_paired(picks_ml, picks_iptm, "Ligand_ipTM")
    pd.concat([wtl_conf, wtl_iptm], ignore_index=True).to_csv(
        args.out_dir / "selection_wins_ties_losses.csv", index=False
    )
    detail_conf.to_csv(args.out_dir / "selection_detail_vs_conf.csv", index=False)
    detail_iptm.to_csv(args.out_dir / "selection_detail_vs_iptm.csv", index=False)

    # 3. Export final model fit on all 15 proteins ONLY after OOF evaluation
    meta = export_final_model(oof_df, args.out_dir)

    print(f"Completed LOPO evaluation on {len(oof_df)} bound samples across {oof_df['protein'].nunique()} proteins.")
    print("\n=== Equal-Effort Warning Summary (Top 2 / 10 per protein & arm) ===")
    print(warn_summary.to_string(index=False))
    print("\n=== Best-of-5 Selection Summary (Bound Inputs) ===")
    print(sel_df.to_string(index=False))
    print("\n=== Final 15-Protein Model Standardized Coefficients ===")
    for k, v in meta["standardized_coefficients"].items():
        print(f"  {k:26s}: {v:+.4f}")


if __name__ == "__main__":
    main()
