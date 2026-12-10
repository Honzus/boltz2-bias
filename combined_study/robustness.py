"""Two robustness tables: do the headline numbers depend on a cut-off or on a few proteins?

What it does
    The evaluation in warning_evaluation.py rests on choices: a pocket counts as wrong above
    2.0 Angstrom, a clash counts as severe from 0.25 Angstrom of overlap, and the warning scores
    are compared by AUROC values that come from only 15 proteins. This module checks how much
    the results move when those choices move:
      t9   repeats the accuracy counts with other cut-offs than 2.0 Angstrom;
      t10  puts a confidence interval on the AUROC difference between two warning scores, repeats
           one comparison without the protein GRIN1, and repeats the severe-clash score with
           other overlap cut-offs than 0.25 Angstrom.
    Neither table changes t1..t8.

Words used below (see warning_evaluation.py for sample, pool, input, warning score, oracle)
    own_pocket_rmsd    distance in Angstrom between the predicted pocket and the experimentally
                       measured one. The label `wrong_pocket` is 1 if it is above 2.0.
    rank 0             of the 5 samples of a pool, the one Boltz-2 itself is most confident about.
    paired bootstrap   both scores are evaluated on the same resampled data, so the interval is
                       for their difference and not for each score alone.
    severe clash gate  the warning score "severe clash first, then low confidence"
                       (severe_clash_gate_score in warning_evaluation.py).

Reads   the per-sample table made by warning_evaluation.py (bound300_oof_predictions.csv: 300
        rows with the label `wrong_pocket` and every warning score; run_all passes it in)
Writes  results/tables/t9_threshold_sensitivity.csv
        results/tables/t10_paired_auroc_deltas.csv

Run     make robustness
        = python -m combined_study.run_all --only robustness
        (needs the step `evaluate` first; this module has no command line of its own,
        run_all calls build_robustness_tables)
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from combined_study.config import StudyPaths
from combined_study.loading import ARMS
from combined_study.warning_evaluation import (
    BOOTSTRAP_SEED,
    CI95_PERCENTILES,
    DEFAULT_N_BOOTSTRAP,
    LABEL_COL,
    severe_clash_gate_score,
)


# --- t9 -------------------------------------------------------------------------------------------

# The cut-off of the study: a pocket further than this from the crystal structure is "wrong".
POCKET_CUTOFF_A = 2.0
# Cut-offs tried in t9 (Angstrom), around the 2.0 of the study.
ACCURACY_THRESHOLDS_A: Tuple[float, ...] = (1.5, 1.75, 2.0, 2.25, 2.5, 3.0)
# A pool whose best sample is wrong but below this value (0.5 Angstrom above the cut-off) is a near miss.
NEAR_MISS_CUTOFF_A = 2.5

# --- t10 ------------------------------------------------------------------------------------------

# Pairs of warning scores to compare: (text of the `contrast` column, score a, score b).
# The table reports AUROC(a) - AUROC(b). The names are columns of the per-sample table.
PAIRED_AUROC_CONTRASTS: Tuple[Tuple[str, str, str], ...] = (
    ("Severe clash gate + conf  minus  Boltz conf", "risk_severe_clash_plus_conf", "risk_neg_conf"),
    ("ML6 (LOPO)  minus  Boltz conf", "risk_ml6_phys_pose_lopo", "risk_neg_conf"),
    ("ML6 (LOPO)  minus  ML4 (LOPO)", "risk_ml6_phys_pose_lopo", "risk_ml4_lopo"),
    ("ML4 (LOFO)  minus  ML4 (LOPO)", "risk_ml4_lofo", "risk_ml4_lopo"),
    ("Boltz conf  minus  ligand_iptm", "risk_neg_conf", "risk_neg_iptm"),
    ("Boltz conf  minus  ML4 (LOPO)", "risk_neg_conf", "risk_ml4_lopo"),
)

# All samples with a severe clash come from GRIN1, except one sample of CDK2 with ligand A.
# t10 therefore repeats the severe-clash comparison without GRIN1 (280 of the 300 rows remain).
EXCLUDED_PROTEIN = "GRIN1"

# Overlap cut-offs tried for the severe-clash flag (Angstrom). The study uses 0.25, which was
# chosen on these same 300 samples; the sweep shows what other choices would have given.
SEVERE_CLASH_SWEEP_A: Tuple[float, ...] = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.50)

# Values of the bootstrap columns of t10 in rows that are not bootstrapped.
NOT_BOOTSTRAPPED: Dict[str, object] = {
    "delta_ci95_lo": np.nan,
    "delta_ci95_hi": np.nan,
    "frac_boot_delta_le_0": np.nan,
    "n_boot_used": 0,
}

# --- Output files ---------------------------------------------------------------------------------

T9_CSV = "t9_threshold_sensitivity.csv"
T10_CSV = "t10_paired_auroc_deltas.csv"


def build_threshold_sensitivity(df: pd.DataFrame) -> pd.DataFrame:
    """t9: the accuracy counts of each arm, repeated for six cut-offs on own_pocket_rmsd.

    One row per (cut-off, arm). Columns, each counted over the 30 inputs of the arm:
      rank0_bound_accurate_of_30    inputs whose rank-0 sample is within the cut-off
      oracle_bound_accurate_of_30   inputs where at least one of the 5 samples is within the cut-off
      inputs_0of5_of_30             inputs where none of the 5 samples is within the cut-off
      raw_draw_error_rate           share of all 150 samples of the arm outside the cut-off
    The last two columns are the same in every row. They count pools over BOTH arms (60 pools)
    at the 2.0 Angstrom cut-off of the study:
      n_0of5_at_2p0_total                pools with no accurate sample
      n_0of5_at_2p0_with_best_below_2p5  of those, pools whose best sample is below 2.5 Angstrom
    """
    rows: List[Dict[str, object]] = []
    best_rmsd_per_pool = df.groupby(["arm", "protein", "state"])["own_pocket_rmsd"].min()
    rank0_samples = df[df["rank"] == 0]
    for cutoff in ACCURACY_THRESHOLDS_A:
        for arm in ARMS:
            best_rmsd = best_rmsd_per_pool.loc[arm]
            rank0 = rank0_samples[rank0_samples["arm"] == arm]
            all_samples = df[df["arm"] == arm]
            rows.append({
                "threshold_A": cutoff,
                "arm": arm,
                "rank0_bound_accurate_of_30": int((rank0["own_pocket_rmsd"] <= cutoff).sum()),
                "oracle_bound_accurate_of_30": int((best_rmsd <= cutoff).sum()),
                "inputs_0of5_of_30": int((best_rmsd > cutoff).sum()),
                "raw_draw_error_rate": round(float((all_samples["own_pocket_rmsd"] > cutoff).mean()), 3),
            })
    table = pd.DataFrame(rows)
    best_rmsd_of_failed_pools = best_rmsd_per_pool[best_rmsd_per_pool > POCKET_CUTOFF_A]
    table["n_0of5_at_2p0_with_best_below_2p5"] = int((best_rmsd_of_failed_pools < NEAR_MISS_CUTOFF_A).sum())
    table["n_0of5_at_2p0_total"] = int(len(best_rmsd_of_failed_pools))
    return table


def resample_proteins(df: pd.DataFrame, labels: np.ndarray, n_boot: int, seed: int) -> List[np.ndarray]:
    """Protein-clustered bootstrap: `n_boot` times, draw 15 proteins with replacement.

    Returns, for each round, the row positions of all samples of the drawn proteins (a protein
    drawn twice contributes its rows twice). Rounds in which every label is the same are dropped,
    because AUROC is not defined for them.
    """
    # Do not merge with the bootstrap in warning_evaluation.py: this one draws names with
    # rng.choice, that one draws positions with rng.integers. Each table needs its own random stream.
    rng = np.random.default_rng(seed)
    proteins = sorted(df["protein"].unique())
    rows_of_protein = {p: np.where(df["protein"].to_numpy() == p)[0] for p in proteins}
    rounds = [
        np.concatenate([rows_of_protein[p] for p in rng.choice(proteins, len(proteins))])
        for _ in range(n_boot)
    ]
    return [rows for rows in rounds if labels[rows].min() != labels[rows].max()]


def paired_auroc_delta_rows(df: pd.DataFrame, labels: np.ndarray, rounds: List[np.ndarray]) -> List[Dict[str, object]]:
    """t10 rows of kind `paired_auroc_delta`: AUROC(a) - AUROC(b) with a bootstrap 95% interval.

    Both scores are evaluated on the same resampled rows in every round, which is what makes the
    bootstrap "paired".
    """
    low, high = CI95_PERCENTILES
    rows: List[Dict[str, object]] = []
    for label, col_a, col_b in PAIRED_AUROC_CONTRASTS:
        score_a = df[col_a].to_numpy(dtype=np.float64)
        score_b = df[col_b].to_numpy(dtype=np.float64)
        deltas = np.array([
            roc_auc_score(labels[r], score_a[r]) - roc_auc_score(labels[r], score_b[r]) for r in rounds
        ])
        rows.append({
            "kind": "paired_auroc_delta",
            "contrast": label,
            "score_a": col_a,
            "score_b": col_b,
            "auroc_a": round(float(roc_auc_score(labels, score_a)), 4),
            "auroc_b": round(float(roc_auc_score(labels, score_b)), 4),
            "delta_point_or_precision": round(float(roc_auc_score(labels, score_a) - roc_auc_score(labels, score_b)), 4),
            "delta_ci95_lo": round(float(np.percentile(deltas, low)), 4),
            "delta_ci95_hi": round(float(np.percentile(deltas, high)), 4),
            "frac_boot_delta_le_0": round(float(np.mean(deltas <= 0)), 3),
            "n_boot_used": int(len(rounds)),
        })
    return rows


def auroc_without_grin1_row(df: pd.DataFrame, labels: np.ndarray) -> Dict[str, object]:
    """t10 row of kind `auroc_excluding_GRIN1`: severe clash gate and Boltz confidence on the other 14 proteins."""
    keep = (df["protein"] != EXCLUDED_PROTEIN).to_numpy()
    return {
        "kind": "auroc_excluding_GRIN1",
        "contrast": f"Severe clash gate + conf vs Boltz conf, {EXCLUDED_PROTEIN} removed ({int(keep.sum())} rows)",
        "score_a": "risk_severe_clash_plus_conf",
        "score_b": "risk_neg_conf",
        "auroc_a": round(float(roc_auc_score(labels[keep], df["risk_severe_clash_plus_conf"].to_numpy()[keep])), 4),
        "auroc_b": round(float(roc_auc_score(labels[keep], df["risk_neg_conf"].to_numpy()[keep])), 4),
        "delta_point_or_precision": np.nan,
        **NOT_BOOTSTRAPPED,
    }


def severe_clash_sweep_rows(df: pd.DataFrame, labels: np.ndarray) -> List[Dict[str, object]]:
    """t10 rows of kind `severe_clash_threshold_sweep`: the severe clash gate rebuilt with other overlap cut-offs."""
    rows: List[Dict[str, object]] = []
    for cutoff in SEVERE_CLASH_SWEEP_A:
        is_flagged = (df["max_vdw_overlap_A"] >= cutoff)
        flagged = df[is_flagged]
        gate_score = severe_clash_gate_score(is_flagged, df["confidence_score"])
        rows.append({
            "kind": "severe_clash_threshold_sweep",
            "contrast": f"max_vdw_overlap_A >= {cutoff:.2f}",
            "score_a": f"n_flagged={int(is_flagged.sum())}",
            "score_b": f"n_distinct_inputs={int(flagged.groupby(['protein', 'state']).ngroups)}",
            "auroc_a": round(float(roc_auc_score(labels, gate_score)), 4),
            "auroc_b": round(float(roc_auc_score(labels, -df["confidence_score"])), 4),
            "delta_point_or_precision": round(float(flagged[LABEL_COL].mean()), 3) if len(flagged) else np.nan,
            **NOT_BOOTSTRAPPED,
        })
    return rows


def build_paired_auroc_deltas(df: pd.DataFrame, n_boot: int = DEFAULT_N_BOOTSTRAP, seed: int = BOOTSTRAP_SEED) -> pd.DataFrame:
    """t10: three kinds of rows in one table. The column `kind` says how to read the other columns.

    kind = paired_auroc_delta (one row per pair in PAIRED_AUROC_CONTRASTS)
      score_a, score_b          names of the two warning scores
      auroc_a, auroc_b          their AUROC over all 300 samples
      delta_point_or_precision  auroc_a - auroc_b
      delta_ci95_lo / _hi       95% interval of that difference (protein-clustered paired bootstrap)
      frac_boot_delta_le_0      share of bootstrap rounds in which a was not better than b
      n_boot_used               number of bootstrap rounds used

    kind = auroc_excluding_GRIN1 (one row)
      score_a, score_b          names of the two warning scores
      auroc_a, auroc_b          their AUROC over the 280 samples that are not GRIN1
      other columns             empty (n_boot_used = 0)

    kind = severe_clash_threshold_sweep (one row per cut-off in SEVERE_CLASH_SWEEP_A)
      contrast                  the rule that flags a sample, e.g. "max_vdw_overlap_A >= 0.25"
      score_a                   NOT a score name: the text "n_flagged=<number of flagged samples>"
      score_b                   NOT a score name: the text "n_distinct_inputs=<number of different
                                (protein, ligand) inputs the flagged samples come from>"; the two
                                arms are not counted separately
      auroc_a                   AUROC of the severe clash gate built with this cut-off
      auroc_b                   AUROC of Boltz confidence alone (the same in every row)
      delta_point_or_precision  NOT a difference: the share of flagged samples with a wrong pocket
      other columns             empty (n_boot_used = 0)
    """
    labels = df[LABEL_COL].to_numpy(dtype=int)
    rounds = resample_proteins(df, labels, n_boot, seed)
    rows = paired_auroc_delta_rows(df, labels, rounds)
    rows.append(auroc_without_grin1_row(df, labels))
    rows.extend(severe_clash_sweep_rows(df, labels))
    return pd.DataFrame(rows)


def build_robustness_tables(
    oof_df: pd.DataFrame,
    paths: StudyPaths,
    n_boot: int = DEFAULT_N_BOOTSTRAP,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Build t9 and t10 from the per-sample table `oof_df`, write both CSV files, and return them."""
    t9 = build_threshold_sensitivity(oof_df)
    t10 = build_paired_auroc_deltas(oof_df, n_boot=n_boot)
    t9.to_csv(paths.tables_dir / T9_CSV, index=False)
    t10.to_csv(paths.tables_dir / T10_CSV, index=False)
    return t9, t10
