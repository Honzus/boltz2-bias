"""Do two extra features, computed from the predicted ligand, improve the pocket-error warning model?

Plain-language summary
----------------------
The warning model of ``make train`` is a logistic regression on four numbers per prediction
(``FEATURE_COLS`` in pocket_warning/features.py). This step adds two numbers that are also computed
from the prediction alone (pocket_warning/pose_features.py):

* ``max_vdw_overlap_A``: how far predicted ligand atoms and protein atoms run into each other
  (a steric clash measure);
* ``peer_ligand_rmsd_median_A``: how far the ligand of one sample sits from the ligand of the
  other 4 samples of the same input.

It then refits the same logistic regression with 4, 5 and 6 features (called ML4, ML5 and ML6) and
compares them with each other, with Boltz's own ``confidence_score`` and with a training-free
"clash rule": a sample whose ``max_vdw_overlap_A`` is at least 0.25 angstrom (a "severe clash") is
ranked above every other sample, and inside each group the less confident sample ranks higher
(``clash_rule_score``). Every model is evaluated twice: leave-one-protein-out (LOPO, 15 folds) and
leave-one-superfamily-out (LOSO, 6 folds, a harder test because all 9 kinases are held out
together). Confidence intervals come from the same protein-clustered bootstrap as supplementary
section a (same seed, so the same resampled proteins).

The two features, this comparison and the clash rule were first made in the combined study, the
sibling folder ``cross_study/`` of the submission repository
(https://github.com/Honzus/ml-project-combined). Here they are recomputed with this repository's
own functions; tests/test_pose_features.py checks that the numbers agree. The 0.25 angstrom cut-off
of the clash rule was chosen in-sample there, so the rule is a sanity check and not a tuned
method; the checks table below shows what other cut-offs give.

This is a stand-alone step, not a lettered section of run_all.py: it does not change
``FEATURE_COLS``, the trained model, or any file written by another step.

Reads:  runs/scale15 and runs/scale12 (predicted .cif files only) and
        results/pocket_warning/heldout_risk_scores.csv (the four features, the labels and the ML4
        risk; so run ``make train`` first).
Writes, in results/supplementary/ (or --out):
        pose_features_bound.csv             the two features, one row per bound prediction (300 rows)
        pose_features_risk_scores.csv       out-of-fold risk of ML4, ML5 and ML6 under LOPO and LOSO (300 rows)
        pose_features_model_comparison.csv  one row per score (ML4, ML5, ML6 under LOPO and LOSO, confidence,
                                            clash rule): AUROC with 95% interval, AUPRC, Brier score and the
                                            hits among the 60 equal-effort warnings
        pose_features_paired_auroc.csv      AUROC differences between two scores with a paired 95% interval
        pose_features_clash_rule_checks.csv two checks of the clash rule, no bootstrap: its AUROC and that of
                                            confidence without GRIN1 (all but one severe clash are GRIN1
                                            samples), and the rule rebuilt with 7 overlap cut-offs
        pose_features_summary.json          the same numbers as nested keys (read by analysis/claims.yaml)

Run::

    make pose_features
    # = PYTHONPATH=. python -m analysis.supplementary.pose_features [--bootstrap 5000] [--seed N] [--out DIR]

Terms: AUROC measures how well a score ranks wrong pockets above correct ones (0.5 is chance).
AUPRC is the area under the precision-recall curve. The Brier score is the mean squared error of
a predicted probability (lower is better). "Equal-effort warnings": every score flags the 2
riskiest of the 10 bound predictions per protein and arm, 60 warnings in total, and is judged by how
many of them are real errors. A paired interval resamples both scores on the same proteins, so it
describes their difference and not each score alone.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from analysis.arms import ARM_REGISTRY
from pocket_warning.features import FEATURE_COLS
from pocket_warning.pose_features import (
    BONDI_VDW_RADII,
    CLASH_RULE_OFFSET,
    POSE_FEATURE_COLS,
    SEVERE_CLASH_OVERLAP_A,
    VDW_DISTANCE_SCALE,
    extract_pose_features_for_arm,
)
from pocket_warning.selection import flag_top_k

from .ablations import _lopo
from .common import ARMS, PROTEINS, ROOT, SEED, SUPERFAMILY, load_oof, r4, write_csv, write_json

# Feature list of each model. ML4 is the model of ``make train``; ML5 and ML6 add one feature each.
MODEL_FEATURES: Dict[str, List[str]] = {
    "ml4": list(FEATURE_COLS),
    "ml5": [*FEATURE_COLS, POSE_FEATURE_COLS[0]],
    "ml6": [*FEATURE_COLS, *POSE_FEATURE_COLS],
}
# Cross-validation name -> the column whose values define the held-out groups.
CV_GROUP_COLUMN = {"lopo": "protein", "loso": "superfamily"}
# The score every model is compared with: Boltz confidence, turned so that higher means more risk.
CONFIDENCE = "confidence_score"
# The training-free clash rule: (max_vdw_overlap_A >= 0.25) * 10 - confidence_score (see clash_rule_score).
CLASH_RULE = "clash_rule"
# Overlap cut-offs (angstrom) with which the clash rule is rebuilt in the checks table; 0.25 is the rule itself.
CLASH_SWEEP_CUTOFFS_A: Tuple[float, ...] = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.50)
# The protein left out in the first check: all severe clashes but one are samples of this protein.
EXCLUDED_PROTEIN = "GRIN1"
# Pairs (a, b) for which AUROC(a) - AUROC(b) is reported with a paired bootstrap interval.
PAIRED_CONTRASTS: Tuple[Tuple[str, str], ...] = (
    ("risk_ml5_lopo", "risk_ml4_lopo"),
    ("risk_ml6_lopo", "risk_ml4_lopo"),
    ("risk_ml6_lopo", CONFIDENCE),
    (CLASH_RULE, CONFIDENCE),
    (CONFIDENCE, "risk_ml4_lopo"),
)
KEY = ["arm", "protein", "state", "rank"]
TOP_K = 2  # warnings per protein and arm

FEATURES_CSV = "pose_features_bound.csv"
RISK_SCORES_CSV = "pose_features_risk_scores.csv"
COMPARISON_CSV = "pose_features_model_comparison.csv"
PAIRED_CSV = "pose_features_paired_auroc.csv"
CLASH_CHECKS_CSV = "pose_features_clash_rule_checks.csv"
SUMMARY_JSON = "pose_features_summary.json"


def extract_pose_features(root: Path = ROOT) -> pd.DataFrame:
    """The two pose features of the 300 bound predictions of the two main arms (reads predicted .cif files only)."""
    run_dirs = {name: root / run_rel for name, _, _, _, run_rel, _ in ARM_REGISTRY}
    rows: List[Dict[str, object]] = []
    for arm in ARMS:
        rows.extend(extract_pose_features_for_arm(run_dirs[arm], arm=arm, valid_proteins=set(PROTEINS)))
    return pd.DataFrame(rows)


def add_pose_features(oof: pd.DataFrame, pose: pd.DataFrame) -> pd.DataFrame:
    """Join the two pose features onto the held-out table (keeps its row order) and add the superfamily column."""
    if (pose["flag_incomplete_pose_features"] != 0).any():
        raise ValueError("A pose feature could not be computed for some predictions (flag_incomplete_pose_features).")
    df = oof.merge(pose[KEY + list(POSE_FEATURE_COLS)], on=KEY, how="left", validate="one_to_one")
    if len(df) != len(oof) or df[list(POSE_FEATURE_COLS)].isna().any().any():
        raise ValueError("The pose features do not cover every row of heldout_risk_scores.csv.")
    df["superfamily"] = df["protein"].map(SUPERFAMILY)
    return df


def fit_models(df: pd.DataFrame) -> pd.DataFrame:
    """Add the out-of-fold risk of ML4, ML5 and ML6 under LOPO and LOSO as columns ``risk_<model>_<cv>``.

    Each risk is the probability of a wrong pocket from a model that never saw the row's protein
    (LOPO) or superfamily (LOSO). The ML4 LOPO refit must reproduce the stored ``ml_risk``.
    """
    out = df.copy()
    for model, cols in MODEL_FEATURES.items():
        for cv, group_col in CV_GROUP_COLUMN.items():
            out[f"risk_{model}_{cv}"] = _lopo(out, cols, out[group_col].to_numpy())
    assert np.allclose(out["risk_ml4_lopo"], out["ml_risk"], atol=1e-9), "ML4 LOPO re-run does not reproduce heldout_risk_scores.csv"
    return out


def clash_rule_score(overlap: np.ndarray, confidence: np.ndarray, cutoff: float = SEVERE_CLASH_OVERLAP_A) -> np.ndarray:
    """The training-free clash rule, oriented so that a higher value means more risk.

    ``(overlap >= cutoff) * CLASH_RULE_OFFSET - confidence``: a sample without a severe clash gets
    minus its confidence (between -1 and 0); a sample with one gets 10 more. So every clashing
    sample ranks above every non-clashing one, and inside each group the less confident sample
    ranks higher. ``overlap`` is ``max_vdw_overlap_A`` and ``confidence`` is ``confidence_score``.
    """
    return (np.asarray(overlap, float) >= cutoff).astype(float) * CLASH_RULE_OFFSET - np.asarray(confidence, float)


def risk_scores(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    """All compared scores as arrays oriented so that a higher value means a wrong pocket is more likely."""
    scores = {f"risk_{model}_{cv}": df[f"risk_{model}_{cv}"].to_numpy(float) for model in MODEL_FEATURES for cv in CV_GROUP_COLUMN}
    scores[CONFIDENCE] = -df[CONFIDENCE].to_numpy(float)
    scores[CLASH_RULE] = clash_rule_score(df[POSE_FEATURE_COLS[0]].to_numpy(float), df[CONFIDENCE].to_numpy(float))
    return scores


def bootstrap_aurocs(df: pd.DataFrame, scores: Dict[str, np.ndarray], n_boot: int, seed: int) -> Tuple[Dict[str, np.ndarray], int]:
    """Protein-clustered bootstrap of the pooled AUROC of every score, all on the same resampled proteins.

    Each replicate draws 15 proteins with replacement and uses all rows of the drawn proteins; no
    model is refit. The draw is the same call as in supplementary/bootstrap.py, so one seed gives
    the same proteins there and here. Returns ({score: AUROC per replicate}, number of replicates
    skipped because all labels were equal).
    """
    rng = np.random.default_rng(seed)
    y = df["wrong_pocket"].to_numpy(int)
    protein = df["protein"].to_numpy()
    rows_of = {p: np.flatnonzero(protein == p) for p in PROTEINS}
    draws: Dict[str, List[float]] = {name: [] for name in scores}
    n_skipped = 0
    for _ in range(n_boot):
        sample = rng.choice(PROTEINS, size=len(PROTEINS), replace=True)
        rows = np.concatenate([rows_of[p] for p in sample])
        yy = y[rows]
        if yy.min() == yy.max():
            n_skipped += 1
            continue
        for name, values in scores.items():
            draws[name].append(roc_auc_score(yy, values[rows]))
    return {name: np.asarray(values) for name, values in draws.items()}, n_skipped


def comparison_rows(df: pd.DataFrame, scores: Dict[str, np.ndarray], boot: Dict[str, np.ndarray]) -> List[Dict[str, object]]:
    """One row per score with unrounded numbers: pooled AUROC and its 95% interval, AUPRC, Brier score, warning hits."""
    y = df["wrong_pocket"].to_numpy(int)
    rows: List[Dict[str, object]] = []
    for column, values in scores.items():
        is_model = column.startswith("risk_")
        model, cv = column.split("_")[1:] if is_model else (column, "none")
        # A warning flags the riskiest rows: the highest model risk, the lowest confidence, or the
        # highest clash-rule score (that score is not a column of df, so it is added for the ranking).
        frame = df if column in df.columns else df.assign(**{column: values})
        flagged = flag_top_k(frame, column, ascending=column == CONFIDENCE, k=TOP_K)
        lo, hi = np.percentile(boot[column], [2.5, 97.5])
        rows.append({
            "model": model, "cv": cv, "column": column,
            "auroc": float(roc_auc_score(y, values)), "auroc_ci95_low": float(lo), "auroc_ci95_high": float(hi),
            "auprc": float(average_precision_score(y, values)),
            "brier": float(brier_score_loss(y, values)) if is_model else float("nan"),  # only a probability has a Brier score
            "warnings_issued": int(len(flagged)),
            "errors_caught_tp": int(flagged["wrong_pocket"].sum()),
            "false_alarms_fp": int(len(flagged) - flagged["wrong_pocket"].sum()),
        })
    return rows


def paired_rows(df: pd.DataFrame, scores: Dict[str, np.ndarray], boot: Dict[str, np.ndarray],
                contrasts: Sequence[Tuple[str, str]] = PAIRED_CONTRASTS) -> List[Dict[str, object]]:
    """One row per contrast (a, b) with unrounded numbers: AUROC(a) - AUROC(b) and its paired 95% interval."""
    y = df["wrong_pocket"].to_numpy(int)
    rows: List[Dict[str, object]] = []
    for a, b in contrasts:
        auroc_a, auroc_b = float(roc_auc_score(y, scores[a])), float(roc_auc_score(y, scores[b]))
        deltas = boot[a] - boot[b]  # same replicate, same proteins: this is what makes the interval paired
        lo, hi = np.percentile(deltas, [2.5, 97.5])
        rows.append({
            "contrast": f"{a}_minus_{b}", "score_a": a, "score_b": b,
            "auroc_a": auroc_a, "auroc_b": auroc_b, "delta_auroc": auroc_a - auroc_b,
            "ci95_low": float(lo), "ci95_high": float(hi),
            "share_replicates_delta_le_0": float(np.mean(deltas <= 0)),
            "n_replicates": int(len(deltas)),
        })
    return rows


def clash_rule_checks_rows(df: pd.DataFrame) -> List[Dict[str, object]]:
    """Two checks of the clash rule, unrounded and without a bootstrap. One row per check:

    * kind ``auroc_excluding_GRIN1``: the AUROC of the clash rule and of minus confidence on the rows
      whose protein is not GRIN1 (all severe clashes but one are GRIN1 samples, so this asks whether
      the rule helps anywhere else);
    * kind ``threshold_sweep``, one row per cut-off in CLASH_SWEEP_CUTOFFS_A: the rule rebuilt with that
      cut-off on all rows.

    Columns: kind, excluded_protein (GRIN1 or empty), cutoff_A, n_rows (rows used), n_flagged (rows
    with an overlap of at least cutoff_A), n_distinct_inputs (different protein + state pairs among
    them), precision (share of flagged rows with wrong_pocket = 1; NaN if none is flagged),
    auroc_rule, auroc_confidence (minus confidence on the same rows).
    """
    def one(kind: str, rows: pd.DataFrame, cutoff: float, excluded: str) -> Dict[str, object]:
        y = rows["wrong_pocket"].to_numpy(int)
        is_flagged = rows[POSE_FEATURE_COLS[0]].to_numpy(float) >= cutoff
        flagged = rows[is_flagged]
        return {
            "kind": kind, "excluded_protein": excluded, "cutoff_A": float(cutoff), "n_rows": int(len(rows)),
            "n_flagged": int(is_flagged.sum()),
            "n_distinct_inputs": int(flagged.groupby(["protein", "state"]).ngroups) if len(flagged) else 0,
            "precision": float(flagged["wrong_pocket"].mean()) if len(flagged) else float("nan"),
            "auroc_rule": float(roc_auc_score(y, clash_rule_score(rows[POSE_FEATURE_COLS[0]], rows[CONFIDENCE], cutoff))),
            "auroc_confidence": float(roc_auc_score(y, -rows[CONFIDENCE].to_numpy(float))),
        }

    without = df[df["protein"] != EXCLUDED_PROTEIN]
    rows = [one(f"auroc_excluding_{EXCLUDED_PROTEIN}", without, SEVERE_CLASH_OVERLAP_A, EXCLUDED_PROTEIN)]
    rows.extend(one("threshold_sweep", df, cutoff, "") for cutoff in CLASH_SWEEP_CUTOFFS_A)
    return rows


def _rounded(rows: List[Dict[str, object]]) -> pd.DataFrame:
    """Round every float to 4 decimals (the convention of the summary tables); integers and text stay as they are."""
    return pd.DataFrame([{k: (r4(v) if isinstance(v, float) and np.isfinite(v) else v) for k, v in row.items()} for row in rows])


def build_summary(df: pd.DataFrame, pose: pd.DataFrame, comparison: pd.DataFrame, paired: pd.DataFrame,
                  checks: pd.DataFrame, n_boot: int, seed: int, n_skipped: int) -> Dict:
    """The numbers of the three tables plus a short description of the two features, as nested keys for the claim check.

    The sweep rows are keyed by cut-off as ``cutoff_0p25`` (the decimal point becomes ``p``, because
    the claim check reads dotted key paths).
    """
    overlap, lig_rmsd = pose[POSE_FEATURE_COLS[0]], pose[POSE_FEATURE_COLS[1]]
    summary: Dict = {
        "_meta": {"seed": seed, "bootstrap_replicates": n_boot, "n_replicates_skipped_single_class": n_skipped,
                  "unit": "protein", "arms": list(ARMS), "n_samples": int(len(df)), "n_errors": int(df["wrong_pocket"].sum()),
                  "vdw_distance_scale": VDW_DISTANCE_SCALE, "vdw_radii_A": BONDI_VDW_RADII,
                  "severe_clash_overlap_A": SEVERE_CLASH_OVERLAP_A, "clash_rule_offset": CLASH_RULE_OFFSET},
        "features": {
            POSE_FEATURE_COLS[0]: {"n_zero": int((overlap == 0).sum()), "n_above_zero": int((overlap > 0).sum()), "max": r4(overlap.max())},
            POSE_FEATURE_COLS[1]: {"min": r4(lig_rmsd.min()), "median": r4(lig_rmsd.median()), "max": r4(lig_rmsd.max())},
            "n_atoms_default_vdw_radius": int(pose["n_atoms_default_vdw_radius"].sum()),
        },
        "model_features": MODEL_FEATURES,
        "scores": {},
        "paired_auroc_differences": {},
        "clash_rule_checks": {"threshold_sweep": {}},
    }
    for _, row in comparison.iterrows():
        summary["scores"][row["column"]] = {
            "auroc": row["auroc"], "auroc_ci95": [row["auroc_ci95_low"], row["auroc_ci95_high"]], "auprc": row["auprc"],
            "brier": None if pd.isna(row["brier"]) else row["brier"],
            "warnings_issued": int(row["warnings_issued"]), "errors_caught_tp": int(row["errors_caught_tp"]),
        }
    for _, row in paired.iterrows():
        summary["paired_auroc_differences"][row["contrast"]] = {
            "delta_auroc": row["delta_auroc"], "ci95": [row["ci95_low"], row["ci95_high"]],
            "ci_excludes_zero": bool(row["ci95_low"] > 0 or row["ci95_high"] < 0),
            "share_replicates_delta_le_0": row["share_replicates_delta_le_0"], "n_replicates": int(row["n_replicates"]),
        }
    for _, row in checks.iterrows():
        entry = {
            "cutoff_A": row["cutoff_A"], "n_rows": int(row["n_rows"]), "n_flagged": int(row["n_flagged"]),
            "n_distinct_inputs": int(row["n_distinct_inputs"]), "precision": None if pd.isna(row["precision"]) else row["precision"],
            "auroc_rule": row["auroc_rule"], "auroc_confidence": row["auroc_confidence"],
        }
        if row["kind"] == "threshold_sweep":
            summary["clash_rule_checks"]["threshold_sweep"][f"cutoff_{row['cutoff_A']:.2f}".replace(".", "p")] = entry
        else:
            summary["clash_rule_checks"][row["kind"]] = {"excluded_protein": row["excluded_protein"], **entry}
    return summary


def main() -> None:
    """Compute the two features, fit ML4, ML5 and ML6 under both cross-validations, and write the six output files."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "supplementary")
    parser.add_argument("--bootstrap", type=int, default=5000, help="number of protein-clustered bootstrap replicates")
    parser.add_argument("--seed", type=int, default=SEED, help="seed of the bootstrap random number generator")
    args = parser.parse_args()

    pose = extract_pose_features()
    write_csv(pose, args.out, FEATURES_CSV)
    df = fit_models(add_pose_features(load_oof(), pose))
    risk_cols = [f"risk_{model}_{cv}" for model in MODEL_FEATURES for cv in CV_GROUP_COLUMN]
    write_csv(df[KEY + ["wrong_pocket", *risk_cols]], args.out, RISK_SCORES_CSV)

    scores = risk_scores(df)
    boot, n_skipped = bootstrap_aurocs(df, scores, n_boot=args.bootstrap, seed=args.seed)
    comparison = _rounded(comparison_rows(df, scores, boot))
    paired = _rounded(paired_rows(df, scores, boot))
    checks = _rounded(clash_rule_checks_rows(df))
    write_csv(comparison, args.out, COMPARISON_CSV)
    write_csv(paired, args.out, PAIRED_CSV)
    write_csv(checks, args.out, CLASH_CHECKS_CSV)
    write_json(build_summary(df, pose, comparison, paired, checks, args.bootstrap, args.seed, n_skipped), args.out / SUMMARY_JSON)

    print(comparison[["column", "auroc", "auroc_ci95_low", "auroc_ci95_high", "errors_caught_tp"]].to_string(index=False))
    print(paired[["contrast", "delta_auroc", "ci95_low", "ci95_high"]].to_string(index=False))
    print(checks[["kind", "cutoff_A", "n_flagged", "n_distinct_inputs", "precision", "auroc_rule", "auroc_confidence"]].to_string(index=False))
    print(f"Wrote 6 files with prefix pose_features_ to {args.out}")


if __name__ == "__main__":
    main()
