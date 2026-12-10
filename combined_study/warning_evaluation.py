"""Compare warning scores that should flag a wrongly predicted pocket, and sort the failures into types.

What it does
    Each of the 300 ligand-bound Boltz-2 samples (15 proteins x 2 ligands x 2 arms x 5 samples)
    has a label `wrong_pocket`: 1 if the predicted pocket is more than 2.0 Angstrom away from
    the experimentally measured one. A "warning score" (also "risk score") is one number per
    sample that should be high when the label is 1. This module compares 12 such scores:
      - 6 trained scores: a logistic regression on 4, 5 or 6 of the features computed by
        clash_features.py, each tested with two kinds of cross-validation (LOPO and LOFO, below);
      - 6 scores that need no training, for example "minus the confidence Boltz-2 reports".
    Table t7 has one row per score with several measures of how well it finds the wrong pockets.
    Table t8 sorts every pool of 5 samples into one of four outcome types (the "collapse taxonomy").

Words used below
    crystal structure   the experimentally measured 3D structure; the "right answer".
    own_pocket_rmsd     distance (RMSD, in Angstrom) between the predicted pocket and the pocket of
                        the crystal structure that has the same ligand. Above 2.0 A = wrong pocket.
    input               one protein with one of its two ligands (ligand A or ligand B; column `state`).
    pool                the 5 samples of one input in one arm. 30 inputs x 2 arms = 60 pools.
    out-of-fold         the score of a sample comes from a model that was not trained on that sample.
    LOPO                leave-one-protein-out: train on 14 proteins, score the 15th; 15 folds.
    LOFO                leave-one-superfamily-out: the same with whole superfamilies (groups of
                        related proteins with the same overall shape); 6 folds. A harder test,
                        because 9 of the 15 proteins belong to one superfamily (protein kinases).
    top-2 warnings      for every protein in every arm, the 2 of its 10 samples with the highest
                        score are flagged. Every score issues the same 60 warnings, so the scores
                        can be compared by how many of their warnings hit a wrong pocket.
    oracle              a choice made with knowledge of the right answer. It cannot be used in
                        practice; it shows the best result any score could reach.
    protein-clustered   to get a confidence interval, whole proteins are drawn with replacement
    bootstrap           (not single samples), because samples of one protein are not independent.
    nearer_holo         which of the two ligand-bound ("holo") crystal structures of the protein a
                        sample is closer to: "A" or "B" (or "tie").

Reads   the feature table made by clash_features.py (t6; run_all passes it in)
        data/cohort_a/scores/scores_scale15.csv and scores_scale12.csv (the labels)
Writes  results/tables/t7_selective_prediction_lopo_lofo.csv   one row per warning score
        results/tables/t8_collapse_regime_taxonomy.csv         one row per pool
        results/tables/bound300_oof_predictions.csv            one row per sample: features, labels
                                                               and all 12 scores

Run     make evaluate
        = python -m combined_study.run_all --only evaluate
        (needs the step `features` first; this module has no command line of its own,
        run_all calls evaluate_warning_methods)
"""

from __future__ import annotations

from typing import Dict, List, NamedTuple, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from combined_study.clash_features import BOUND_STATES, INTERNAL_FEATURE_COLS
from combined_study.config import SUPERFAMILY_MAP, StudyPaths
from combined_study.loading import ARMS, load_scores, lowest_risk_sample


# --- Input checks -------------------------------------------------------------------------------

# 15 proteins x 2 ligands x 2 arms x 5 samples.
N_BOUND_SAMPLES = 300
# These columns together identify one sample in both the feature table and the score tables.
SAMPLE_KEY_COLS = ["protein", "state", "job", "arm", "rank"]
# Columns taken from the score tables. The last six are computed from the crystal structures.
SCORE_TABLE_COLS = [
    "confidence_score",
    "ligand_iptm",
    "own_pocket_rmsd",
    "wrong_pocket",
    "rmsd_to_apo",
    "rmsd_to_A",
    "rmsd_to_B",
    "nearer_holo",
]
# confidence_score and ligand_iptm are in both tables; they must agree to within this tolerance.
SAME_VALUE_TOLERANCE = 1e-7

# --- Trained warning scores ---------------------------------------------------------------------

# The label every warning score tries to predict: 1 = wrong pocket, 0 = accurate pocket.
LABEL_COL = "wrong_pocket"

# Feature sets of the three logistic regressions (column names of the feature table t6).
ML4_FEATURES = list(INTERNAL_FEATURE_COLS)                    # Boltz-2 confidences + sample agreement
ML5_FEATURES = ML4_FEATURES + ["max_vdw_overlap_A"]           # + largest protein-ligand overlap (clash)
ML6_FEATURES = ML5_FEATURES + ["peer_ligand_rmsd_median_A"]   # + spread of the ligand position over the 5 samples

# (score column, features, column whose values define the cross-validation folds).
# Folds by "protein" = LOPO, folds by "superfamily" = LOFO.
TRAINED_SCORES: Tuple[Tuple[str, List[str], str], ...] = (
    ("risk_ml4_lopo", ML4_FEATURES, "protein"),
    ("risk_ml4_lofo", ML4_FEATURES, "superfamily"),
    ("risk_ml5_phys_lopo", ML5_FEATURES, "protein"),
    ("risk_ml5_phys_lofo", ML5_FEATURES, "superfamily"),
    ("risk_ml6_phys_pose_lopo", ML6_FEATURES, "protein"),
    ("risk_ml6_phys_pose_lofo", ML6_FEATURES, "superfamily"),
)

# Settings of the logistic regression.
LOGREG_C = 1.0           # inverse strength of the L2 penalty (the scikit-learn default)
LOGREG_MAX_ITER = 1000   # upper limit on optimiser steps
LOGREG_RANDOM_STATE = 0  # the lbfgs solver uses no random numbers; set so that the model is fully specified

# --- Scores that need no training ---------------------------------------------------------------

# Added to the score of a sample with a severe clash, see severe_clash_gate_score. Any number
# above 1 gives the same ranking, because confidence_score lies between 0 and 1.
SEVERE_CLASH_GATE_OFFSET = 10.0

# --- Evaluation ---------------------------------------------------------------------------------

# "Top-2 warnings": this many of the 10 samples of a protein in one arm are flagged.
TOP_K_WARNINGS = 2
# Warnings per protein over both arms (2 per arm x 2 arms = 4).
WARNINGS_PER_PROTEIN = TOP_K_WARNINGS * len(ARMS)

# Default number of bootstrap resamples, and the seed of their random number generator.
DEFAULT_N_BOOTSTRAP = 5000
BOOTSTRAP_SEED = 0
# A 95% confidence interval runs from the 2.5th to the 97.5th percentile of the resampled values.
CI95_PERCENTILES = (2.5, 97.5)

# Texts of the `cv_regime` column of t7. The two counts are the numbers of cross-validation
# folds: 15 proteins and 6 superfamilies (config.SUPERFAMILY_MAP).
LOPO_LABEL = f"LOPO ({len(SUPERFAMILY_MAP)} proteins)"
LOFO_LABEL = f"LOFO ({len(set(SUPERFAMILY_MAP.values()))} superfamilies)"
NO_TRAINING_LABEL = "Zero-training (invariant)"


class WarningMethod(NamedTuple):
    """One row of t7: a warning score and how it is described in the table."""

    name: str             # text of the `method` column
    cv_regime: str        # text of the `cv_regime` column: how the score was cross-validated
    score_col: str        # column of the sample table that holds the score (higher = more risk)
    is_probability: bool  # True for the trained scores; only a probability has a Brier score


WARNING_METHODS: Tuple[WarningMethod, ...] = (
    WarningMethod("ML Risk (4 internal features)", LOPO_LABEL, "risk_ml4_lopo", True),
    WarningMethod("ML Risk (4 internal features)", LOFO_LABEL, "risk_ml4_lofo", True),
    WarningMethod("ML Risk + PoseBusters Clash (5 features)", LOPO_LABEL, "risk_ml5_phys_lopo", True),
    WarningMethod("ML Risk + PoseBusters Clash (5 features)", LOFO_LABEL, "risk_ml5_phys_lofo", True),
    WarningMethod("ML Risk + Clash + Ligand Disp (6 features)", LOPO_LABEL, "risk_ml6_phys_pose_lopo", True),
    WarningMethod("ML Risk + Clash + Ligand Disp (6 features)", LOFO_LABEL, "risk_ml6_phys_pose_lofo", True),
    WarningMethod("Boltz confidence_score (parameter-free)", NO_TRAINING_LABEL, "risk_neg_conf", False),
    WarningMethod("Severe Clash Gate + Boltz conf (parameter-free)", NO_TRAINING_LABEL, "risk_severe_clash_plus_conf", False),
    WarningMethod("Boltz ligand_iptm (parameter-free)", NO_TRAINING_LABEL, "risk_neg_iptm", False),
    WarningMethod("Local pocket pLDDT (parameter-free)", NO_TRAINING_LABEL, "risk_neg_plddt", False),
    WarningMethod("Peer pocket RMSD median (parameter-free)", NO_TRAINING_LABEL, "risk_peer_rmsd", False),
    WarningMethod("PoseBusters max vdW overlap (parameter-free)", NO_TRAINING_LABEL, "risk_vdw_overlap", False),
)

# --- Collapse taxonomy (t8): regime name -> the text of the `mechanism_note` column ---------------

REGIME_RANK0_ACCURATE = "Rank0_Accurate"
REGIME_SELECTION_MISS = "Selection_Miss"
REGIME_COMPRESSIVE = "Compressive_Collapse_0of5"
REGIME_PERMISSIVE = "Permissive_Collapse_0of5"
# The part before the brackets is the rule that assigns the regime (see classify_pool). The
# part in brackets of the last two notes is an interpretation: no pocket size is computed.
REGIME_NOTES: Dict[str, str] = {
    REGIME_RANK0_ACCURATE: "Top-confidence draw within 2.0 A of own crystal",
    REGIME_SELECTION_MISS: "Accurate mode sampled in pool (>=1/5) but missed by rank 0",
    REGIME_COMPRESSIVE: "0/5 accurate with PoseBusters steric clash (interpretation, not measured: constricted wrong pocket)",
    REGIME_PERMISSIVE: "0/5 accurate and 0/5 steric clashes (interpretation, not measured: spacious/alternate wrong pocket)",
}

# --- Output files ---------------------------------------------------------------------------------

T7_CSV = "t7_selective_prediction_lopo_lofo.csv"
T8_CSV = "t8_collapse_regime_taxonomy.csv"
OOF_PREDICTIONS_CSV = "bound300_oof_predictions.csv"


# ==================================================================================================
# Step 1: one table with features and labels
# ==================================================================================================

def join_features_with_labels(features_df: pd.DataFrame, paths: StudyPaths) -> pd.DataFrame:
    """Add the crystal-based labels and the superfamily to the 300 feature rows, and check the result.

    The labels are used only to evaluate and to train inside cross-validation; the features
    themselves never see them. Rows come back sorted by arm, protein, state, rank.
    """
    scores = load_scores(paths)
    # Keep the rows of the two ligand-bound inputs, state "A" and "B". The score tables also hold
    # rows for the protein without a ligand (state "apo"), which this study does not use.
    bound_scores = scores[scores["state"].isin(BOUND_STATES)].copy()

    merged = features_df.merge(
        bound_scores[SAMPLE_KEY_COLS + SCORE_TABLE_COLS],
        on=SAMPLE_KEY_COLS,
        how="inner",
        suffixes=("", "_scorer"),
    )
    if len(merged) != N_BOUND_SAMPLES:
        raise ValueError(f"Expected {N_BOUND_SAMPLES} merged bound rows, got {len(merged)}")
    # Both tables carry the two Boltz-2 confidences. If they disagree, the rows are mismatched.
    for col in ("confidence_score", "ligand_iptm"):
        if not np.allclose(merged[col], merged[f"{col}_scorer"], atol=SAME_VALUE_TOLERANCE):
            raise ValueError(f"{col} mismatch between clash_features and scorer CSV")
    merged = merged.drop(columns=["confidence_score_scorer", "ligand_iptm_scorer"])
    if (merged["flag_incomplete_features"] != 0).any():
        raise ValueError("Incomplete features found in bound physics feature table")

    merged["superfamily"] = merged["protein"].map(SUPERFAMILY_MAP)
    if merged["superfamily"].isna().any():
        raise ValueError("Unmapped protein in SUPERFAMILY_MAP")
    return merged.sort_values(["arm", "protein", "state", "rank"]).reset_index(drop=True)


# ==================================================================================================
# Step 2: the 12 warning scores
# ==================================================================================================

def build_logistic_regression() -> Pipeline:
    """A fresh, unfitted model: scale every feature to mean 0 and variance 1, then L2 logistic regression."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            penalty="l2", C=LOGREG_C, solver="lbfgs", max_iter=LOGREG_MAX_ITER, random_state=LOGREG_RANDOM_STATE,
        )),
    ])


def out_of_fold_risk(df: pd.DataFrame, feature_cols: Sequence[str], group_col: str) -> np.ndarray:
    """Predicted probability of a wrong pocket for every row, from a model that never saw the row's group.

    One fold per value of `group_col`: the model (scaler included) is fit on all other groups
    and then scores the rows of the group that was left out.
    """
    X = df[list(feature_cols)].to_numpy(dtype=np.float64)
    y = df[LABEL_COL].to_numpy(dtype=int)
    groups = df[group_col].to_numpy()

    risk = np.full(len(df), np.nan, dtype=np.float64)
    for train_rows, test_rows in LeaveOneGroupOut().split(X, y, groups):
        model = build_logistic_regression()
        model.fit(X[train_rows], y[train_rows])
        risk[test_rows] = model.predict_proba(X[test_rows])[:, 1]
    return risk


def severe_clash_gate_score(has_clash: pd.Series, confidence_score: pd.Series) -> pd.Series:
    """Warning score "severe clash first, then low confidence" (higher = more risk).

    A sample without a clash gets minus its confidence (between -1 and 0). A sample with a clash
    gets 10 more, so every sample with a clash ranks above every sample without one, and inside
    each of the two groups the less confident sample ranks higher. `has_clash` is a column of
    0/1 or False/True.
    """
    return has_clash.astype(float) * SEVERE_CLASH_GATE_OFFSET - confidence_score


def add_trained_scores(df: pd.DataFrame) -> None:
    """Add the six out-of-fold logistic-regression scores to `df` as new columns (changes `df`)."""
    for score_col, feature_cols, group_col in TRAINED_SCORES:
        df[score_col] = out_of_fold_risk(df, feature_cols, group_col)


def add_training_free_scores(df: pd.DataFrame) -> None:
    """Add the six scores that need no training to `df` as new columns (changes `df`).

    Every score is turned so that higher means more risk: a confidence gets a minus sign.
    """
    df["risk_neg_conf"] = -df["confidence_score"]
    df["risk_neg_iptm"] = -df["ligand_iptm"]
    df["risk_neg_plddt"] = -df["local_pocket_plddt"]
    df["risk_peer_rmsd"] = df["peer_pocket_rmsd_median"]
    df["risk_vdw_overlap"] = df["max_vdw_overlap_A"]
    df["risk_severe_clash_plus_conf"] = severe_clash_gate_score(df["severe_clash_flag"], df["confidence_score"])


# ==================================================================================================
# Step 3: measures of how good one warning score is (the columns of t7)
# ==================================================================================================

def top2_warnings(df: pd.DataFrame, risk_col: str) -> Tuple[int, int, float, Dict[str, int]]:
    """Flag the 2 highest-risk of the 10 samples of every protein in every arm and count the hits.

    Returns (true positives, false positives, precision, true positives per protein). A true
    positive is a flagged sample whose pocket is wrong. Equal risks: the smaller `rank` is flagged.
    """
    n_hits = 0
    n_warnings = 0
    hits_by_protein: Dict[str, int] = {protein: 0 for protein in sorted(df["protein"].unique())}
    for (_, protein), group in df.groupby(["arm", "protein"], sort=True):
        flagged = group.sort_values([risk_col, "rank"], ascending=[False, True], kind="mergesort").head(TOP_K_WARNINGS)
        hits = int(flagged[LABEL_COL].sum())
        n_hits += hits
        n_warnings += len(flagged)
        hits_by_protein[str(protein)] += hits
    n_false_alarms = n_warnings - n_hits
    precision = n_hits / n_warnings if n_warnings > 0 else float("nan")
    return n_hits, n_false_alarms, precision, hits_by_protein


def count_oracle_catchable(df: pd.DataFrame) -> int:
    """The most wrong pockets that any 2 warnings per protein and arm could hit (at most 2 per block)."""
    catchable = 0
    for _, group in df.groupby(["arm", "protein"]):
        catchable += min(TOP_K_WARNINGS, int(group[LABEL_COL].sum()))
    return catchable


def bootstrap_confidence_intervals(
    df: pd.DataFrame,
    risk_col: str,
    n_boot: int = DEFAULT_N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
) -> Dict[str, Tuple[float, float]]:
    """95% confidence intervals of the pooled AUROC and the top-2 precision of one score.

    Protein-clustered bootstrap: each of the `n_boot` rounds draws 15 proteins with replacement
    and recomputes both numbers on all samples of the drawn proteins. A round in which every
    label is the same has no AUROC and is skipped for the AUROC interval.
    """
    # Do not merge with the bootstrap in robustness.py: this one draws positions with
    # rng.integers, that one draws names with rng.choice. Each table needs its own random stream.
    rng = np.random.default_rng(seed)
    proteins = sorted(df["protein"].unique())
    n_proteins = len(proteins)
    labels_by_protein = [df[df["protein"] == p][LABEL_COL].to_numpy(dtype=int) for p in proteins]
    risks_by_protein = [df[df["protein"] == p][risk_col].to_numpy(dtype=np.float64) for p in proteins]

    # The warnings are issued once, on the real data. A round only re-counts the hits of the drawn proteins.
    _, _, _, hits_by_protein = top2_warnings(df, risk_col)
    hits = np.array([hits_by_protein[p] for p in proteins], dtype=np.float64)

    aurocs: List[float] = []
    precisions: List[float] = []
    for _ in range(n_boot):
        drawn = rng.integers(0, n_proteins, size=n_proteins)
        precisions.append(float(hits[drawn].sum() / (WARNINGS_PER_PROTEIN * n_proteins)))
        labels = np.concatenate([labels_by_protein[i] for i in drawn])
        if labels.min() == labels.max():
            continue
        risks = np.concatenate([risks_by_protein[i] for i in drawn])
        aurocs.append(float(roc_auc_score(labels, risks)))

    low, high = CI95_PERCENTILES
    return {
        "auroc_ci95": (float(np.percentile(aurocs, low)), float(np.percentile(aurocs, high))),
        "prec2_ci95": (float(np.percentile(precisions, low)), float(np.percentile(precisions, high))),
    }


def between_protein_spearman(df: pd.DataFrame, risk_col: str) -> float:
    """Does the score tell hard proteins from easy ones?

    Rank correlation, over the 15 proteins, between a protein's mean risk and its share of wrong pockets.
    """
    per_protein = df.groupby("protein").agg(mean_risk=(risk_col, "mean"), err_rate=(LABEL_COL, "mean"))
    return float(spearmanr(per_protein["mean_risk"], per_protein["err_rate"]).statistic)


def mean_within_protein_auroc(df: pd.DataFrame, risk_col: str) -> float:
    """Does the score tell wrong from right samples of the same protein?

    AUROC inside each protein, averaged over the proteins that have both wrong and accurate samples.
    """
    aurocs: List[float] = []
    for _, group in df.groupby("protein"):
        labels = group[LABEL_COL].to_numpy()
        if labels.min() != labels.max():
            aurocs.append(float(roc_auc_score(labels, group[risk_col].to_numpy())))
    return float(np.mean(aurocs)) if aurocs else float("nan")


def within_pool_ranking(df: pd.DataFrame, risk_col: str) -> Tuple[float, float]:
    """Does the score order the 5 samples of one pool correctly? Returns two averages over the 60 pools.

    1. Rank correlation between risk and own_pocket_rmsd (pools where either is constant are left out).
    2. Regret in Angstrom: own_pocket_rmsd of the lowest-risk sample minus that of the best sample.
    """
    correlations: List[float] = []
    regrets: List[float] = []
    for _, pool in df.groupby(["arm", "protein", "state"]):
        risks = pool[risk_col].to_numpy()
        errors = pool["own_pocket_rmsd"].to_numpy()
        if np.std(risks) > 0 and np.std(errors) > 0:
            correlation = float(spearmanr(risks, errors).statistic)
            if np.isfinite(correlation):
                correlations.append(correlation)
        picked = lowest_risk_sample(pool, risk_col)
        regrets.append(float(picked["own_pocket_rmsd"] - errors.min()))
    mean_correlation = float(np.mean(correlations)) if correlations else float("nan")
    mean_regret = float(np.mean(regrets)) if regrets else float("nan")
    return mean_correlation, mean_regret


def best_of_five_selection(df: pd.DataFrame, risk_col: str, arm: str) -> Dict[str, object]:
    """Use the score to pick one sample per pool (the lowest-risk one) in one arm, and grade the 30 picks.

    Counts the picks with an accurate pocket, and per protein whether the two picks (ligand A,
    ligand B) are each nearer their own crystal structure ("both_own"), both nearer the same one
    ("both_same": the model gave one pocket shape for both ligands), or anything else
    ("swap_or_tie"). Also the median own_pocket_rmsd of the picks.
    """
    in_arm = df[df["arm"] == arm]
    picks = pd.DataFrame([lowest_risk_sample(pool, risk_col) for _, pool in in_arm.groupby(["protein", "state"], sort=True)])
    n_accurate = int((picks[LABEL_COL] == 0).sum())
    both_own = both_same = neither = 0
    for _, protein_picks in picks.groupby("protein"):
        nearer = dict(zip(protein_picks["state"], protein_picks["nearer_holo"]))
        if nearer["A"] == "A" and nearer["B"] == "B":
            both_own += 1
        elif nearer["A"] == nearer["B"] and nearer["A"] in ("A", "B"):
            both_same += 1
        else:
            neither += 1
    return {
        f"{arm}_bound_acc_of_30": n_accurate,
        f"{arm}_both_own_of_15": both_own,
        f"{arm}_both_same_of_15": both_same,
        f"{arm}_swap_or_tie_of_15": neither,
        f"{arm}_med_rmsd_A": round(float(picks["own_pocket_rmsd"].median()), 3),
    }


def score_warning_method(df: pd.DataFrame, method: WarningMethod, oracle_catchable: int, n_boot: int) -> Dict[str, object]:
    """One row of t7: every measure above for one warning score.

    "pooled" means computed over all 300 samples at once. AUPRC is the area under the
    precision-recall curve. The Brier score (mean squared error of a probability) is left empty
    for scores that are not probabilities.
    """
    labels = df[LABEL_COL].to_numpy(dtype=int)
    scores = df[method.score_col].to_numpy(dtype=np.float64)
    auroc = float(roc_auc_score(labels, scores))
    auprc = float(average_precision_score(labels, scores))
    brier = float(brier_score_loss(labels, scores)) if method.is_probability else float("nan")
    n_hits, n_false_alarms, precision, _ = top2_warnings(df, method.score_col)
    # The same seed for every method: all methods are resampled on the same draws of proteins.
    intervals = bootstrap_confidence_intervals(df, method.score_col, n_boot=n_boot, seed=BOOTSTRAP_SEED)
    within_pool_spearman, within_pool_regret = within_pool_ranking(df, method.score_col)

    row: Dict[str, object] = {
        "method": method.name,
        "cv_regime": method.cv_regime,
        "score_col": method.score_col,
        "pooled_auroc": round(auroc, 4),
        "pooled_auroc_ci95_lo": round(intervals["auroc_ci95"][0], 4),
        "pooled_auroc_ci95_hi": round(intervals["auroc_ci95"][1], 4),
        "pooled_auprc": round(auprc, 4),
        "brier_score": round(brier, 4) if np.isfinite(brier) else np.nan,
        "top2_warnings": n_hits + n_false_alarms,
        "top2_tp": n_hits,
        "top2_fp": n_false_alarms,
        "top2_precision": round(precision, 4),
        "top2_precision_ci95_lo": round(intervals["prec2_ci95"][0], 4),
        "top2_precision_ci95_hi": round(intervals["prec2_ci95"][1], 4),
        "pct_of_oracle_catchable": round(100.0 * n_hits / oracle_catchable, 1),
        "between_protein_spearman": round(between_protein_spearman(df, method.score_col), 4),
        "macro_within_protein_auroc": round(mean_within_protein_auroc(df, method.score_col), 4),
        "within_input_mean_spearman": round(within_pool_spearman, 4),
        "within_input_top1_regret_A": round(within_pool_regret, 4),
    }
    for arm in ARMS:
        row.update(best_of_five_selection(df, method.score_col, arm))
    return row


def build_method_comparison(df: pd.DataFrame, n_boot: int = DEFAULT_N_BOOTSTRAP) -> pd.DataFrame:
    """t7: one row per warning score, in the order of WARNING_METHODS."""
    oracle_catchable = count_oracle_catchable(df)
    return pd.DataFrame([score_warning_method(df, method, oracle_catchable, n_boot) for method in WARNING_METHODS])


# ==================================================================================================
# Step 4: collapse taxonomy (t8)
# ==================================================================================================

def classify_pool(rank0_is_wrong: bool, n_accurate: int, n_posebusters_clashes: int) -> str:
    """Sort one pool of 5 samples into one of four regimes.

    Rank0_Accurate            the sample Boltz-2 is most confident about (rank 0) has the right pocket
    Selection_Miss            rank 0 is wrong, but at least one of the other samples is right
    Compressive_Collapse_0of5 all 5 are wrong, and in at least one the ligand overlaps protein atoms
                              (a clash by the PoseBusters rule, see clash_features.py)
    Permissive_Collapse_0of5  all 5 are wrong, and none has such an overlap
    """
    if not rank0_is_wrong:
        return REGIME_RANK0_ACCURATE
    if n_accurate >= 1:
        return REGIME_SELECTION_MISS
    if n_posebusters_clashes >= 1:
        return REGIME_COMPRESSIVE
    return REGIME_PERMISSIVE


def summarise_pool(arm: str, protein: str, state: str, pool: pd.DataFrame) -> Dict[str, object]:
    """One row of t8: the regime of a pool plus summary numbers of its 5 samples."""
    pool = pool.sort_values("rank").reset_index(drop=True)
    rank0 = pool.iloc[0]
    n_accurate = int((pool[LABEL_COL] == 0).sum())
    n_posebusters_clashes = int(pool["posebusters_clash_flag"].sum())
    regime = classify_pool(int(rank0[LABEL_COL]) != 0, n_accurate, n_posebusters_clashes)
    return {
        "arm": arm,
        "protein": protein,
        "superfamily": str(rank0["superfamily"]),
        "state": state,
        "regime": regime,
        "n_accurate_of_5": n_accurate,
        "rank0_rmsd_A": round(float(rank0["own_pocket_rmsd"]), 3),
        "oracle_best_rmsd_A": round(float(pool["own_pocket_rmsd"].min()), 3),
        "rank0_nearer_holo": str(rank0["nearer_holo"]),
        "mean_confidence": round(float(pool["confidence_score"].mean()), 4),
        "mean_ligand_iptm": round(float(pool["ligand_iptm"].mean()), 4),
        "mean_pocket_plddt": round(float(pool["local_pocket_plddt"].mean()), 2),
        "median_peer_pocket_rmsd_A": round(float(pool["peer_pocket_rmsd_median"].median()), 3),
        "median_peer_ligand_rmsd_A": round(float(pool["peer_ligand_rmsd_median_A"].median()), 3),
        "n_posebusters_clashes_of_5": n_posebusters_clashes,
        "n_severe_clashes_of_5": int(pool["severe_clash_flag"].sum()),
        "min_interatomic_dist_A": round(float(pool["min_interatomic_dist_A"].min()), 3),
        "max_vdw_overlap_A": round(float(pool["max_vdw_overlap_A"].max()), 3),
        "mechanism_note": REGIME_NOTES[regime],
    }


def build_collapse_taxonomy(df: pd.DataFrame) -> pd.DataFrame:
    """t8: one row per pool (60 rows) with its regime, see classify_pool."""
    rows = [
        summarise_pool(arm, protein, state, pool)
        for (arm, protein, state), pool in df.groupby(["arm", "protein", "state"], sort=True)
    ]
    return pd.DataFrame(rows).sort_values(["arm", "protein", "state"]).reset_index(drop=True)


# ==================================================================================================
# Everything together
# ==================================================================================================

def evaluate_warning_methods(
    features_df: pd.DataFrame,
    paths: StudyPaths,
    n_boot: int = DEFAULT_N_BOOTSTRAP,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute the 12 warning scores, evaluate them, and write t7, t8 and the per-sample table.

    Returns (t7, t8, per-sample table with features, labels and scores).
    """
    df = join_features_with_labels(features_df, paths)
    add_trained_scores(df)
    add_training_free_scores(df)

    t7_df = build_method_comparison(df, n_boot=n_boot)
    t8_df = build_collapse_taxonomy(df)

    paths.tables_dir.mkdir(parents=True, exist_ok=True)
    t7_df.to_csv(paths.tables_dir / T7_CSV, index=False)
    t8_df.to_csv(paths.tables_dir / T8_CSV, index=False)
    df.to_csv(paths.tables_dir / OOF_PREDICTIONS_CSV, index=False)
    return t7_df, t8_df, df
