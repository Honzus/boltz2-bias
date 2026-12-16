"""Analyze the 2x2 MSA depth (256 vs 32) x step_scale (1.5 vs 1.2) grid and Seed-1 replication.

Compares across all four grid settings (for Seed 0, Seed 1 when present, and Seed 0+1 mean):
  1. Pocket diversity:
       - Rigid-core-aligned crystal-pocket pairwise C-alpha RMSD across all 45 inputs
         (both mean of all C(5,2)=10 sample pairs and per-sample median-to-peers matching REPORT.md)
       - Prediction-only non-pocket-aligned ``peer_pocket_rmsd_median`` on the 30 bound inputs
  2. Highest-confidence (rank 0) success rate (<= 2.0 A) on apo (/15), bound (/30), all (/45),
     plus Top-1 ``ligand_iptm`` and out-of-sample ``pocket_warning`` ML risk on bound (/30).
  3. Best-of-5 Crystal Oracle success rate (<= 2.0 A) and Sampling-vs-Selection miss breakdown.
  4. Single-structure bias frequency (``both_same`` vs ``both_own`` vs ``swap_or_tie`` of 15 proteins,
     tie-band sensitivity at 0.05 A, and direct predicted A-vs-B pocket C-alpha shift).
  5. Paired protein-level Wilcoxon & exact McNemar tests (with Holm adjustment), protein-clustered
     bootstrap 95% CIs (B=5000, seed=0), Seed-0 vs Seed-1 reproducibility concordance,
     and diagnostic evaluation of the existing pocket_warning ML model on Reduced MSA (32).

Reads: every arm in analysis/arms.py whose runs/<arm>/ and data/scores/scores_<arm>.csv exist
(8 arms), the Boltz predictions themselves, data/cases/, and the frozen warning model
results/pocket_warning/pocket_warning_model.joblib.
Writes to --out-dir (default results/msa_grid/): grid_master_table.csv,
grid_diversity_by_input.csv, grid_sampling_diagnostics.csv, grid_protein_by_protein.csv,
grid_statistical_tests.csv, grid_persistent_misses_audit.csv, grid_summary.json,
features_bound_seed<N>_grid.csv and pocket_warning_on_msa32.json.

Run (needs the ``make score`` and ``make train`` outputs)::

    make grid_analyze        # = PYTHONPATH=. python -m analysis.analyze_msa_grid
    # options: --arms NAME [NAME ...] (subset), --out-dir DIR, --bootstrap N (default 5000)

Terms. MSA = multiple sequence alignment, the set of evolutionarily related sequences given
to Boltz (256 or 32 sequences). ``step_scale`` is Boltz's diffusion temperature; lower values
give more varied samples. "Diversity" is how far apart the 5 samples of one input are, measured
as pocket RMSD (angstrom) after superposing on the core residues. "Oracle" = the best of the
5 samples judged against the experiment (an upper bound). Wilcoxon and McNemar are paired
tests; the unit of analysis is the protein (n = 15), because the 3 inputs of one protein are
not independent. Holm adjusts p-values for testing several contrasts of one metric.
"""
from __future__ import annotations

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]

from pocket_warning.features import FEATURE_COLS, extract_features_for_arm, kabsch_aligned_rmsd  # noqa: E402
from pocket_warning.selection import (  # noqa: E402
    flag_top_k,
    nearer_holo_with_band,
    pick_best_of_five,
    two_ligand_counts,
)
from pocket_warning.train_eval import run_lopo_cv  # noqa: E402
from analysis.arms import available_arms  # noqa: E402
from analysis.stats import bootstrap_percentile_ci, holm, mcnemar_exact, wilcoxon_paired_tol  # noqa: E402
from analysis.crystal_geometry import BOUND, STATES, aligned_pocket, evaluate, load_case, read_ca, rms  # noqa: E402



def bootstrap_ci_mean(values: Sequence[float], n_boot: int = 5000) -> Tuple[float, float]:
    """Percentile bootstrap CI of the mean, rounded to 4 decimals for the result tables."""
    lo, hi = bootstrap_percentile_ci(values, n_boot=n_boot)
    return round(lo, 4), round(hi, 4)


def load_case_geometries() -> Dict[str, Dict[str, object]]:
    """Preload sequence, rigid core, crystal pocket mask, and crystal A coords for all 15 proteins."""
    with (ROOT / "data" / "cases.csv").open() as fh:
        cases = list(csv.DictReader(fh))
    geoms: Dict[str, Dict[str, object]] = {}
    for case in cases:
        gene = case["gene"]
        base = ROOT / "data" / "cases" / case["group"]
        definition = load_case(base / f"{case['case']}.json")
        seq = definition["sequence"]
        mask = evaluate(definition, base)
        crystals = {s: read_ca(definition["states"][s]["crystal"], base, seq)[0] for s in STATES}
        geoms[gene] = {
            "case_row": case,
            "base": base,
            "sequence": seq,
            "core": mask["core_positions"],
            "pocket": mask["pocket_positions"],
            "crystals": crystals,
        }
    return geoms


def compute_arm_geometry_diversity(
    arm: str,
    seed: int,
    msa_depth: int,
    step_scale: float,
    run_dir: Path,
    geoms: Dict[str, Dict[str, object]],
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    """Compute rigid-core pairwise pocket diversity (all 45 inputs) and rank-0 A-vs-B predicted shift.

    For each input, every pair of its 5 samples is superposed on the rigid core and the pocket RMSD
    is measured. ``core_pair_mean_A`` is the mean over the 10 pairs; ``core_peer_median_mean_A``
    takes each sample's median RMSD to its 4 peers and averages those. The grid table averages
    them over inputs as ``core_pair_mean_all45_A`` and ``core_peer_median_all45_A`` (columns are
    explained in docs/PIPELINE.md, section 8).
    """
    div_rows: List[Dict[str, object]] = []
    ab_shift_rows: List[Dict[str, object]] = []

    for gene in sorted(geoms.keys()):
        g = geoms[gene]
        base: Path = g["base"]  # type: ignore[assignment]
        seq: str = g["sequence"]  # type: ignore[assignment]
        core: List[int] = g["core"]  # type: ignore[assignment]
        pocket: List[int] = g["pocket"]  # type: ignore[assignment]
        crystal_a = g["crystals"]["A"]  # type: ignore[index]

        r0_pockets: Dict[str, np.ndarray] = {}

        for state in STATES:
            job = g["case_row"][f"{state}_job"]  # type: ignore[index]
            models: List[Dict[int, np.ndarray]] = []
            for rank in range(5):
                path = run_dir / "boltz_results_inputs" / "predictions" / job / f"{job}_model_{rank}.cif"
                coords = read_ca({"path": str(path), "chain": "A", "chain_id_type": "label"}, base, seq)[0]
                models.append(coords)
                if rank == 0:
                    r0_pockets[state] = aligned_pocket(coords, crystal_a, core, pocket)

            # Superpose each pair of samples on the core residues, then take the pocket RMSD:
            # large values mean the pocket moved between samples, not the whole protein.
            pair_matrix = np.zeros((5, 5), dtype=float)
            pair_vals: List[float] = []
            for i, j in combinations(range(5), 2):
                d = kabsch_aligned_rmsd(
                    np.array([models[i][p] for p in core]),
                    np.array([models[j][p] for p in core]),
                    np.array([models[i][p] for p in pocket]),
                    np.array([models[j][p] for p in pocket]),
                )
                pair_matrix[i, j] = pair_matrix[j, i] = d
                pair_vals.append(d)

            peer_medians = [float(np.median([pair_matrix[i, j] for j in range(5) if j != i])) for i in range(5)]
            div_rows.append({
                "seed": seed,
                "msa_depth": msa_depth,
                "step_scale": step_scale,
                "arm": arm,
                "protein": gene,
                "state": state,
                "job": job,
                "core_pair_mean_A": round(float(np.mean(pair_vals)), 5),
                "core_pair_median_A": round(float(np.median(pair_vals)), 5),
                "core_pair_max_A": round(float(np.max(pair_vals)), 5),
                "core_peer_median_mean_A": round(float(np.mean(peer_medians)), 5),
            })

        ab_shift_rows.append({
            "seed": seed,
            "msa_depth": msa_depth,
            "step_scale": step_scale,
            "arm": arm,
            "protein": gene,
            "pred_r0_AB_pocket_rmsd_A": round(rms(r0_pockets["A"], r0_pockets["B"]), 5),
            "pred_r0_apo_A_pocket_rmsd_A": round(rms(r0_pockets["apo"], r0_pockets["A"]), 5),
            "pred_r0_apo_B_pocket_rmsd_A": round(rms(r0_pockets["apo"], r0_pockets["B"]), 5),
        })

    return div_rows, ab_shift_rows


def evaluate_warning_model_diagnostic(
    feat_df: pd.DataFrame,
    scores_df: pd.DataFrame,
    out_path: Path,
) -> Dict[str, object]:
    """Evaluate both the frozen MSA-256 warning model and fresh LOPO on Reduced-MSA bound rows."""
    model_bundle_path = ROOT / "results" / "pocket_warning" / "pocket_warning_model.joblib"
    bundle = joblib.load(model_bundle_path)
    frozen_pipe = bundle["pipeline"]

    key_cols = ["protein", "state", "job", "arm", "rank"]
    bnd_scores = scores_df[scores_df["state"].isin(BOUND)]
    merged = feat_df.merge(
        bnd_scores[key_cols + ["own_pocket_rmsd", "wrong_pocket", "rmsd_to_A", "rmsd_to_B", "nearer_holo"]],
        on=key_cols,
        how="inner",
    )

    diag: Dict[str, object] = {}
    for label, arms_sub in [
        ("seed0_msa32", ["msa32_scale15", "msa32_scale12"]),
        ("seed1_msa256", ["seed1_msa256_scale15", "seed1_msa256_scale12"]),
        ("seed1_msa32", ["seed1_msa32_scale15", "seed1_msa32_scale12"]),
    ]:
        sub = merged[merged["arm"].isin(arms_sub)].copy()
        if sub.empty:
            continue
        n_incomplete = int((sub["flag_incomplete_features"] != 0).sum())
        n_empty = int((sub["flag_empty_pocket"] != 0).sum())
        valid = sub[sub["flag_incomplete_features"] == 0].copy()
        entry: Dict[str, object] = {
            "n_rows": int(len(sub)),
            "n_valid_rows": int(len(valid)),
            "n_empty_pockets": n_empty,
            "n_incomplete_features": n_incomplete,
            "error_rate": round(float(sub["wrong_pocket"].mean()), 4),
        }
        if len(valid) == len(sub) and len(valid) > 0:
            X = valid[list(FEATURE_COLS)].to_numpy(dtype=float)
            y = valid["wrong_pocket"].to_numpy(dtype=int)
            valid["frozen_ml_risk"] = frozen_pipe.predict_proba(X)[:, 1]
            # Re-train leave-one-protein-out on this subset (no protein is scored by a model that saw it)
            lopo_oof, _ = run_lopo_cv(valid)
            valid["lopo_ml_risk"] = lopo_oof["ml_risk"].to_numpy()
            for name, col, asc in [
                ("frozen_msa256_ml_risk", "frozen_ml_risk", False),
                ("fresh_lopo_ml_risk", "lopo_ml_risk", False),
                ("confidence_score", "confidence_score", True),
                ("ligand_iptm", "ligand_iptm", True),
                ("local_pocket_plddt", "local_pocket_plddt", True),
            ]:
                score_risk = valid[col].to_numpy(dtype=float) * (-1.0 if asc else 1.0)
                flagged = flag_top_k(valid, col, ascending=asc, k=2, group_cols=("arm", "protein"))
                tp = int(flagged["wrong_pocket"].sum())
                entry[name] = {
                    "auroc": round(float(roc_auc_score(y, score_risk)), 4),
                    "auprc": round(float(average_precision_score(y, score_risk)), 4),
                    "precision_at_2_tp": tp,
                    "precision_at_2_warnings": int(len(flagged)),
                    "precision_at_2": round(tp / len(flagged), 4),
                }
        diag[label] = entry

    out_path.write_text(json.dumps(diag, indent=2) + "\n")
    return diag


def grid_master_rows(
    scores_all: pd.DataFrame,
    div_df: pd.DataFrame,
    ab_df: pd.DataFrame,
    feat_all: pd.DataFrame,
    diag_df: pd.DataFrame,
    arms: Sequence[Tuple],
) -> List[Dict[str, object]]:
    """One summary row per arm: the "master" 2x2 grid table (results/msa_grid/grid_master_table.csv).

    Inputs: ``scores_all`` = the score CSVs of all arms joined, with the columns seed, msa_depth,
    step_scale and accurate added; ``div_df`` = one row per arm and input with the core-frame
    diversity numbers (``compute_arm_geometry_diversity``); ``ab_df`` = one row per arm and protein
    with the rank-0 A-vs-B pocket shift; ``feat_all`` = the warning features of every bound
    prediction of every arm; ``diag_df`` = one row per arm and input with the sampling diagnosis
    (rank0_accurate, any_accurate, status); ``arms`` = the tuples of ``available_arms``
    (arm, seed, msa_depth, step_scale, run_path, score_path), of which the first four are used.

    Output columns (one dict per arm, in the order of ``arms``): seed, msa_depth, step_scale, arm;
    diversity means (core_pair_mean_all45_A, core_pair_mean_apo15_A, core_pair_mean_bound30_A,
    core_peer_median_all45_A, pred_nonpocket_peer_median_bound30_A, n_empty_pockets_bound150);
    accurate counts and median pocket RMSD of the rank-0, ligand_iptm and oracle selections
    (rank0_*, iptm_*, oracle_*); selection and sampling misses; raw error rates; the two-ligand
    preference counts of 15 proteins (both_own, both_same, swap_or_tie, and the 0.05 A tie band);
    the predicted rank-0 A-vs-B shift; mean rank-0 confidence and ligand_iptm of the bound inputs.
    docs/PIPELINE.md, section 8, explains each column.
    """
    master_rows: List[Dict[str, object]] = []
    for arm, seed, msa_depth, step_scale, _, _ in arms:
        sc = scores_all[scores_all["arm"] == arm].copy()
        sc["nearer_band005"] = nearer_holo_with_band(sc, 0.05)
        dv = div_df[div_df["arm"] == arm]
        ab = ab_df[ab_df["arm"] == arm]
        ft = feat_all[feat_all["arm"] == arm]
        dg = diag_df[diag_df["arm"] == arm]

        r0_apo = pick_best_of_five(sc[sc["state"] == "apo"], "confidence_score", ascending=False)
        r0_bnd = pick_best_of_five(sc[sc["state"].isin(BOUND)], "confidence_score", ascending=False)
        r0_all = pick_best_of_five(sc, "confidence_score", ascending=False)
        ip_bnd = pick_best_of_five(sc[sc["state"].isin(BOUND)], "ligand_iptm", ascending=False)
        or_apo = pick_best_of_five(sc[sc["state"] == "apo"], "own_pocket_rmsd", ascending=True)
        or_bnd = pick_best_of_five(sc[sc["state"].isin(BOUND)], "own_pocket_rmsd", ascending=True)
        or_all = pick_best_of_five(sc, "own_pocket_rmsd", ascending=True)

        tl_r0 = two_ligand_counts(r0_bnd)
        tl_r0_b05 = two_ligand_counts(r0_bnd, pref_col="nearer_band005")
        tl_ip = two_ligand_counts(ip_bnd)
        tl_or = two_ligand_counts(or_bnd)

        bnd_dg = dg[dg["state"].isin(BOUND)]
        all_dg = dg

        master_rows.append({
            "seed": seed,
            "msa_depth": msa_depth,
            "step_scale": step_scale,
            "arm": arm,
            "core_pair_mean_all45_A": round(float(dv["core_pair_mean_A"].mean()), 4),
            "core_pair_mean_apo15_A": round(float(dv[dv["state"] == "apo"]["core_pair_mean_A"].mean()), 4),
            "core_pair_mean_bound30_A": round(float(dv[dv["state"].isin(BOUND)]["core_pair_mean_A"].mean()), 4),
            "core_peer_median_all45_A": round(float(dv["core_peer_median_mean_A"].mean()), 4),
            "pred_nonpocket_peer_median_bound30_A": round(float(ft["peer_pocket_rmsd_median"].mean()), 4),
            "n_empty_pockets_bound150": int((ft["flag_empty_pocket"] != 0).sum()),
            "rank0_apo_acc_of_15": int(r0_apo["accurate"].sum()),
            "rank0_bound_acc_of_30": int(r0_bnd["accurate"].sum()),
            "rank0_all_acc_of_45": int(r0_all["accurate"].sum()),
            "rank0_bound_median_rmsd_A": round(float(r0_bnd["own_pocket_rmsd"].median()), 4),
            "rank0_all_median_rmsd_A": round(float(r0_all["own_pocket_rmsd"].median()), 4),
            "iptm_bound_acc_of_30": int(ip_bnd["accurate"].sum()),
            "iptm_bound_median_rmsd_A": round(float(ip_bnd["own_pocket_rmsd"].median()), 4),
            "oracle_apo_acc_of_15": int(or_apo["accurate"].sum()),
            "oracle_bound_acc_of_30": int(or_bnd["accurate"].sum()),
            "oracle_all_acc_of_45": int(or_all["accurate"].sum()),
            "oracle_bound_median_rmsd_A": round(float(or_bnd["own_pocket_rmsd"].median()), 4),
            "oracle_all_median_rmsd_A": round(float(or_all["own_pocket_rmsd"].median()), 4),
            "bound_selection_misses_of_30": int((bnd_dg["status"] == "selection_miss").sum()),
            "bound_sampling_misses_of_30": int((bnd_dg["status"] == "sampling_miss").sum()),
            "all_selection_misses_of_45": int((all_dg["status"] == "selection_miss").sum()),
            "all_sampling_misses_of_45": int((all_dg["status"] == "sampling_miss").sum()),
            "raw_bound_error_rate_150": round(float(sc[sc["state"].isin(BOUND)]["wrong_pocket"].mean()), 4),
            "raw_all_error_rate_225": round(float(sc["wrong_pocket"].mean()), 4),
            "rank0_both_own_of_15": tl_r0["both_own"],
            "rank0_both_same_of_15": tl_r0["both_same"],
            "rank0_swap_or_tie_of_15": tl_r0["neither"],
            "rank0_both_own_band005_of_15": tl_r0_b05["both_own"],
            "rank0_both_same_band005_of_15": tl_r0_b05["both_same"],
            "iptm_both_own_of_15": tl_ip["both_own"],
            "iptm_both_same_of_15": tl_ip["both_same"],
            "oracle_both_own_of_15": tl_or["both_own"],
            "oracle_both_same_of_15": tl_or["both_same"],
            "pred_r0_AB_shift_mean_A": round(float(ab["pred_r0_AB_pocket_rmsd_A"].mean()), 4),
            "pred_r0_AB_shift_median_A": round(float(ab["pred_r0_AB_pocket_rmsd_A"].median()), 4),
            "mean_rank0_confidence_bound": round(float(r0_bnd["confidence_score"].mean()), 4),
            "mean_rank0_iptm_bound": round(float(r0_bnd["ligand_iptm"].mean()), 4),
        })

    return master_rows


# The paired contrasts of the 2x2 grid, per seed: (seed label, arm that changes one factor, reference arm,
# contrast name). The fifth contrast of each seed changes both factors at once.
GRID_CONTRASTS: Tuple[Tuple[str, str, str, str], ...] = (
    ("seed0", "msa32_scale15", "scale15", "msa32_vs_msa256_at_scale15"),
    ("seed0", "msa32_scale12", "scale12", "msa32_vs_msa256_at_scale12"),
    ("seed0", "scale12", "scale15", "scale12_vs_scale15_at_msa256"),
    ("seed0", "msa32_scale12", "msa32_scale15", "scale12_vs_scale15_at_msa32"),
    ("seed0", "msa32_scale12", "scale15", "msa32_scale12_vs_msa256_scale15"),
    ("seed1", "seed1_msa32_scale15", "seed1_msa256_scale15", "msa32_vs_msa256_at_scale15"),
    ("seed1", "seed1_msa32_scale12", "seed1_msa256_scale12", "msa32_vs_msa256_at_scale12"),
    ("seed1", "seed1_msa256_scale12", "seed1_msa256_scale15", "scale12_vs_scale15_at_msa256"),
    ("seed1", "seed1_msa32_scale12", "seed1_msa32_scale15", "scale12_vs_scale15_at_msa32"),
    ("seed1", "seed1_msa32_scale12", "seed1_msa256_scale15", "msa32_scale12_vs_msa256_scale15"),
)
# The 4 one-factor contrasts (edges of the 2x2 square) over which the Holm correction is applied.
PRIMARY_EDGES = frozenset({
    "msa32_vs_msa256_at_scale15",
    "msa32_vs_msa256_at_scale12",
    "scale12_vs_scale15_at_msa256",
    "scale12_vs_scale15_at_msa32",
})


def paired_contrasts(
    div_df: pd.DataFrame,
    feat_all: pd.DataFrame,
    diag_df: pd.DataFrame,
    scores_all: pd.DataFrame,
    proteins: Sequence[str],
    present_arms: set,
    contrasts: Sequence[Tuple[str, str, str, str]] = GRID_CONTRASTS,
) -> pd.DataFrame:
    """Paired tests of one arm against another for every metric, with Holm-adjusted p-values
    (results/msa_grid/grid_statistical_tests.csv).

    For each contrast (seed label, arm_new, arm_ref, name) whose two arms are in ``present_arms``,
    seven metrics are compared: core-frame diversity of all 45 inputs and prediction-only diversity
    of the 30 bound inputs (per-protein means, paired Wilcoxon over the 15 proteins); rank-0 and
    oracle accuracy on the 30 bound and all 45 inputs (exact McNemar over inputs); the rank-0 bound
    pocket RMSD (Wilcoxon over per-protein means); and the single-structure bias of rank 0, both_same
    per protein (McNemar over proteins).

    Inputs: ``div_df``, ``feat_all``, ``diag_df`` and ``scores_all`` as in ``grid_master_rows``;
    ``proteins`` = the sorted protein names (rows of the per-protein tables); ``present_arms`` =
    names of the arms that were analysed.
    Output columns: seed, contrast, metric, new_val, ref_val, rel_change_pct (None for counts),
    proteins_higher, proteins_lower (for McNemar: the two discordant counts), test, p_value and
    p_holm_4edges (Holm over the 4 one-factor contrasts of one seed and metric; NaN for the others).
    An empty table is returned when no contrast has both arms.
    """
    stat_rows: List[Dict[str, object]] = []

    def add_pair_contrast(seed_label: str, arm_new: str, arm_ref: str, contrast_name: str) -> None:
        """Append paired tests of ``arm_new`` vs ``arm_ref`` (one arm differs from the other in one factor) for every metric."""
        if arm_new not in present_arms or arm_ref not in present_arms:
            return
        # 1. Core-frame pocket diversity (all 45 inputs -> per-protein mean over 3 states)
        p_div = div_df[div_df["arm"].isin([arm_new, arm_ref])].groupby(["protein", "arm"])["core_pair_mean_A"].mean().unstack("arm").loc[proteins]
        w_div = wilcoxon_paired_tol(p_div[arm_new], p_div[arm_ref])
        rel_pct = round(100.0 * (p_div[arm_new].mean() / p_div[arm_ref].mean() - 1.0), 2)
        stat_rows.append({
            "seed": seed_label, "contrast": contrast_name, "metric": "core_pair_diversity_all45",
            "new_val": round(float(p_div[arm_new].mean()), 4), "ref_val": round(float(p_div[arm_ref].mean()), 4),
            "rel_change_pct": rel_pct, "proteins_higher": w_div["n_positive"], "proteins_lower": w_div["n_negative"],
            "test": "wilcoxon_protein_n15", "p_value": w_div["p_value"],
        })

        # 2. Prediction-only bound diversity (peer_pocket_rmsd_median)
        p_ndiv = feat_all[feat_all["arm"].isin([arm_new, arm_ref])].groupby(["protein", "arm"])["peer_pocket_rmsd_median"].mean().unstack("arm").loc[proteins]
        w_ndiv = wilcoxon_paired_tol(p_ndiv[arm_new], p_ndiv[arm_ref])
        rel_npct = round(100.0 * (p_ndiv[arm_new].mean() / p_ndiv[arm_ref].mean() - 1.0), 2)
        stat_rows.append({
            "seed": seed_label, "contrast": contrast_name, "metric": "pred_nonpocket_diversity_bound30",
            "new_val": round(float(p_ndiv[arm_new].mean()), 4), "ref_val": round(float(p_ndiv[arm_ref].mean()), 4),
            "rel_change_pct": rel_npct, "proteins_higher": w_ndiv["n_positive"], "proteins_lower": w_ndiv["n_negative"],
            "test": "wilcoxon_protein_n15", "p_value": w_ndiv["p_value"],
        })

        # 3. Rank-0 accuracy (all 45 & bound 30) - per-protein mean + exact McNemar across inputs
        for scope_lbl, st_tup in [("rank0_acc_bound30", BOUND), ("rank0_acc_all45", STATES)]:
            sub_d = diag_df[(diag_df["arm"].isin([arm_new, arm_ref])) & (diag_df["state"].isin(st_tup))]
            piv = sub_d.pivot(index=["protein", "state"], columns="arm", values="rank0_accurate")
            b_cnt = int(((piv[arm_new] == 1) & (piv[arm_ref] == 0)).sum())
            c_cnt = int(((piv[arm_new] == 0) & (piv[arm_ref] == 1)).sum())
            stat_rows.append({
                "seed": seed_label, "contrast": contrast_name, "metric": scope_lbl,
                "new_val": int(piv[arm_new].sum()), "ref_val": int(piv[arm_ref].sum()),
                "rel_change_pct": None, "proteins_higher": b_cnt, "proteins_lower": c_cnt,
                "test": "mcnemar_exact_inputs", "p_value": mcnemar_exact(b_cnt, c_cnt),
            })

        # 4. Oracle best-of-5 accuracy (bound 30 & all 45)
        for scope_lbl, st_tup in [("oracle_acc_bound30", BOUND), ("oracle_acc_all45", STATES)]:
            sub_d = diag_df[(diag_df["arm"].isin([arm_new, arm_ref])) & (diag_df["state"].isin(st_tup))]
            piv = sub_d.pivot(index=["protein", "state"], columns="arm", values="any_accurate")
            b_cnt = int(((piv[arm_new] == 1) & (piv[arm_ref] == 0)).sum())
            c_cnt = int(((piv[arm_new] == 0) & (piv[arm_ref] == 1)).sum())
            stat_rows.append({
                "seed": seed_label, "contrast": contrast_name, "metric": scope_lbl,
                "new_val": int(piv[arm_new].sum()), "ref_val": int(piv[arm_ref].sum()),
                "rel_change_pct": None, "proteins_higher": b_cnt, "proteins_lower": c_cnt,
                "test": "mcnemar_exact_inputs", "p_value": mcnemar_exact(b_cnt, c_cnt),
            })

        # 5. Rank-0 continuous RMSD (bound 30 per-protein mean)
        sub_r0 = diag_df[(diag_df["arm"].isin([arm_new, arm_ref])) & (diag_df["state"].isin(BOUND))]
        p_rmsd = sub_r0.groupby(["protein", "arm"])["rank0_rmsd"].mean().unstack("arm").loc[proteins]
        w_rmsd = wilcoxon_paired_tol(p_rmsd[arm_new], p_rmsd[arm_ref])
        stat_rows.append({
            "seed": seed_label, "contrast": contrast_name, "metric": "rank0_bound_mean_rmsd_A",
            "new_val": round(float(p_rmsd[arm_new].mean()), 4), "ref_val": round(float(p_rmsd[arm_ref].mean()), 4),
            "rel_change_pct": None, "proteins_higher": w_rmsd["n_positive"], "proteins_lower": w_rmsd["n_negative"],
            "test": "wilcoxon_protein_n15", "p_value": w_rmsd["p_value"],
        })

        # 6. Single-structure bias (rank-0 both_same per protein)
        def _prot_bias(arm_name: str) -> pd.Series:
            sub_b = scores_all[(scores_all["arm"] == arm_name) & (scores_all["state"].isin(BOUND)) & (scores_all["rank"] == 0)]
            vals = {}
            for p in proteins:
                pa = sub_b[(sub_b["protein"] == p) & (sub_b["state"] == "A")].iloc[0]["nearer_holo"]
                pb = sub_b[(sub_b["protein"] == p) & (sub_b["state"] == "B")].iloc[0]["nearer_holo"]
                vals[p] = 1 if (pa == pb and pa in ("A", "B")) else 0
            return pd.Series(vals)

        b_new, b_ref = _prot_bias(arm_new), _prot_bias(arm_ref)
        b_cnt = int(((b_new == 1) & (b_ref == 0)).sum())
        c_cnt = int(((b_new == 0) & (b_ref == 1)).sum())
        stat_rows.append({
            "seed": seed_label, "contrast": contrast_name, "metric": "rank0_both_same_bias_of_15",
            "new_val": int(b_new.sum()), "ref_val": int(b_ref.sum()),
            "rel_change_pct": None, "proteins_higher": b_cnt, "proteins_lower": c_cnt,
            "test": "mcnemar_exact_proteins", "p_value": mcnemar_exact(b_cnt, c_cnt),
        })

    for seed_label, arm_new, arm_ref, contrast_name in contrasts:
        add_pair_contrast(seed_label, arm_new, arm_ref, contrast_name)

    stat_df = pd.DataFrame(stat_rows)
    if not stat_df.empty:
        # Holm correction is applied within one metric (and seed) across the 4 one-factor contrasts
        # of the 2x2 grid; different metrics answer different questions and are not pooled.
        stat_df["p_holm_4edges"] = np.nan
        for _, grp in stat_df[stat_df["contrast"].isin(PRIMARY_EDGES)].groupby(["seed", "metric"]):
            adj = holm(grp["p_value"].tolist())
            stat_df.loc[grp.index, "p_holm_4edges"] = [round(v, 4) for v in adj]
    return stat_df


def run_analysis(arms_filter: Optional[Sequence[str]], out_dir: Path, n_boot: int = 5000) -> Dict[str, object]:
    """Score, measure diversity, tabulate and test every available arm; write all grid files to ``out_dir``.

    ``arms_filter`` limits the arms (None = all that exist). Returns the dict saved as grid_summary.json.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    geoms = load_case_geometries()
    proteins = sorted(geoms.keys())

    available = available_arms(arms_filter, ROOT)

    if not available:
        raise RuntimeError("No scored arms found.")

    score_frames = []
    feat_rows_by_seed: Dict[int, List[Dict[str, object]]] = {}
    div_rows: List[Dict[str, object]] = []
    ab_shift_rows: List[Dict[str, object]] = []

    for arm, seed, msa_depth, step_scale, run_path, score_path in available:
        sc = pd.read_csv(score_path)
        sc["seed"] = seed
        sc["msa_depth"] = msa_depth
        sc["step_scale"] = step_scale
        sc["accurate"] = (sc["wrong_pocket"] == 0).astype(int)
        score_frames.append(sc)

        arm_div, arm_ab = compute_arm_geometry_diversity(arm, seed, msa_depth, step_scale, run_path, geoms)
        div_rows.extend(arm_div)
        ab_shift_rows.extend(arm_ab)

        arm_feats = extract_features_for_arm(run_path, arm=arm, valid_proteins=set(proteins))
        for r in arm_feats:
            r["seed"] = seed
            r["msa_depth"] = msa_depth
            r["step_scale"] = step_scale
        feat_rows_by_seed.setdefault(seed, []).extend(arm_feats)

    scores_all = pd.concat(score_frames, ignore_index=True)
    div_df = pd.DataFrame(div_rows)
    ab_df = pd.DataFrame(ab_shift_rows)

    all_feat_rows = [r for rows in feat_rows_by_seed.values() for r in rows]
    feat_all = pd.DataFrame(all_feat_rows)

    for seed, rows in sorted(feat_rows_by_seed.items()):
        pd.DataFrame(rows).to_csv(out_dir / f"features_bound_seed{seed}_grid.csv", index=False)

    # Merge predicted non-pocket peer_pocket_rmsd_median into div_df (bound inputs)
    feat_peer_by_in = (
        feat_all.groupby(["arm", "protein", "state"])["peer_pocket_rmsd_median"]
        .mean()
        .reset_index()
        .rename(columns={"peer_pocket_rmsd_median": "pred_nonpocket_peer_median_A"})
    )
    div_df = div_df.merge(feat_peer_by_in, on=["arm", "protein", "state"], how="left")
    div_df.to_csv(out_dir / "grid_diversity_by_input.csv", index=False)
    ab_df.to_csv(out_dir / "grid_predicted_AB_shifts.csv", index=False)

    # Sampling diagnostics per (arm, protein, state)
    diag_rows: List[Dict[str, object]] = []
    for (arm, prot, state), grp in scores_all.groupby(["arm", "protein", "state"], sort=True):
        grp = grp.sort_values("rank")
        r0 = grp.iloc[0]
        n_acc = int(grp["accurate"].sum())
        r0_acc = int(r0["accurate"])
        any_acc = int(n_acc > 0)
        status = "rank0_accurate" if r0_acc else ("selection_miss" if any_acc else "sampling_miss")
        best_row = grp.sort_values(["own_pocket_rmsd", "rank"]).iloc[0]
        diag_rows.append({
            "seed": int(r0["seed"]),
            "msa_depth": int(r0["msa_depth"]),
            "step_scale": float(r0["step_scale"]),
            "arm": arm,
            "protein": prot,
            "state": state,
            "n_accurate_of_5": n_acc,
            "any_accurate": any_acc,
            "rank0_accurate": r0_acc,
            "rank0_rmsd": round(float(r0["own_pocket_rmsd"]), 4),
            "best_rmsd": round(float(best_row["own_pocket_rmsd"]), 4),
            "best_rank": int(best_row["rank"]),
            "worst_rmsd": round(float(grp["own_pocket_rmsd"].max()), 4),
            "status": status,
        })
    diag_df = pd.DataFrame(diag_rows)
    diag_df.to_csv(out_dir / "grid_sampling_diagnostics.csv", index=False)

    master_rows = grid_master_rows(scores_all, div_df, ab_df, feat_all, diag_df, available)
    master_df = pd.DataFrame(master_rows)
    master_df.to_csv(out_dir / "grid_master_table.csv", index=False)

    # Per-protein comparison across the 4 Seed-0 arms (and Seed-1 arms if present)
    prot_rows: List[Dict[str, object]] = []
    for prot in proteins:
        row: Dict[str, object] = {"protein": prot}
        for arm, _, _, _, _, _ in available:
            adf = scores_all[(scores_all["arm"] == arm) & (scores_all["protein"] == prot)]
            dvp = div_df[(div_df["arm"] == arm) & (div_df["protein"] == prot)]
            row[f"{arm}_div_all3"] = round(float(dvp["core_pair_mean_A"].mean()), 3)
            for s in STATES:
                sdf = adf[adf["state"] == s].sort_values("rank")
                row[f"{arm}_{s}_r0"] = round(float(sdf.iloc[0]["own_pocket_rmsd"]), 2)
                row[f"{arm}_{s}_best"] = round(float(sdf["own_pocket_rmsd"].min()), 2)
                row[f"{arm}_{s}_nacc"] = int(sdf["accurate"].sum())
            r0a = adf[(adf["state"] == "A") & (adf["rank"] == 0)].iloc[0]["nearer_holo"]
            r0b = adf[(adf["state"] == "B") & (adf["rank"] == 0)].iloc[0]["nearer_holo"]
            row[f"{arm}_r0_pref"] = f"{r0a}/{r0b}"
        prot_rows.append(row)
    pd.DataFrame(prot_rows).to_csv(out_dir / "grid_protein_by_protein.csv", index=False)

    # Paired statistical tests for 2x2 factorial contrasts (per seed)
    present_arms = set(master_df["arm"].tolist())
    stat_df = paired_contrasts(div_df, feat_all, diag_df, scores_all, proteins, present_arms)
    if not stat_df.empty:
        stat_df.to_csv(out_dir / "grid_statistical_tests.csv", index=False)

    # Marginal 2x2 main effects (averaging across the other factor per protein) for Seed 0 & Seed 1
    marginal_effects: Dict[str, object] = {}
    for sd, m256_15, m256_12, m32_15, m32_12 in [
        ("seed0", "scale15", "scale12", "msa32_scale15", "msa32_scale12"),
        ("seed1", "seed1_msa256_scale15", "seed1_msa256_scale12", "seed1_msa32_scale15", "seed1_msa32_scale12"),
    ]:
        if not {m256_15, m256_12, m32_15, m32_12} <= present_arms:
            continue
        p_div = div_df[div_df["arm"].isin([m256_15, m256_12, m32_15, m32_12])].groupby(["protein", "arm"])["core_pair_mean_A"].mean().unstack("arm").loc[proteins]
        msa32_mean = 0.5 * (p_div[m32_15] + p_div[m32_12])
        msa256_mean = 0.5 * (p_div[m256_15] + p_div[m256_12])
        sc12_mean = 0.5 * (p_div[m256_12] + p_div[m32_12])
        sc15_mean = 0.5 * (p_div[m256_15] + p_div[m32_15])
        marginal_effects[sd] = {
            "core_diversity_msa32_vs_msa256": {
                "mean_msa32": round(float(msa32_mean.mean()), 4),
                "mean_msa256": round(float(msa256_mean.mean()), 4),
                "rel_change_pct": round(100.0 * (msa32_mean.mean() / msa256_mean.mean() - 1.0), 2),
                "diff_ci95": list(bootstrap_ci_mean((msa32_mean - msa256_mean).tolist(), n_boot=n_boot)),
                **wilcoxon_paired_tol(msa32_mean, msa256_mean),
            },
            "core_diversity_scale12_vs_scale15": {
                "mean_scale12": round(float(sc12_mean.mean()), 4),
                "mean_scale15": round(float(sc15_mean.mean()), 4),
                "rel_change_pct": round(100.0 * (sc12_mean.mean() / sc15_mean.mean() - 1.0), 2),
                "diff_ci95": list(bootstrap_ci_mean((sc12_mean - sc15_mean).tolist(), n_boot=n_boot)),
                **wilcoxon_paired_tol(sc12_mean, sc15_mean),
            },
        }

    # Seed-0 vs Seed-1 reproducibility concordance
    repro: Dict[str, object] = {}
    seed_pairs = [
        ("msa256_scale15", "scale15", "seed1_msa256_scale15"),
        ("msa256_scale12", "scale12", "seed1_msa256_scale12"),
        ("msa32_scale15", "msa32_scale15", "seed1_msa32_scale15"),
        ("msa32_scale12", "msa32_scale12", "seed1_msa32_scale12"),
    ]
    for cell_name, a0, a1 in seed_pairs:
        if a0 not in present_arms or a1 not in present_arms:
            continue
        d0 = diag_df[diag_df["arm"] == a0].set_index(["protein", "state"])
        d1 = diag_df[diag_df["arm"] == a1].set_index(["protein", "state"]).loc[d0.index]
        bound0 = d0.index.get_level_values("state").isin(BOUND)
        v0 = div_df[div_df["arm"] == a0].groupby("protein")["core_pair_mean_A"].mean().loc[proteins]
        v1 = div_df[div_df["arm"] == a1].groupby("protein")["core_pair_mean_A"].mean().loc[proteins]
        repro[cell_name] = {
            "rank0_rmsd_pearson_r_all45": round(float(np.corrcoef(d0["rank0_rmsd"], d1["rank0_rmsd"])[0, 1]), 4),
            "rank0_rmsd_spearman_rho_all45": round(float(stats.spearmanr(d0["rank0_rmsd"], d1["rank0_rmsd"]).correlation), 4),
            "oracle_rmsd_spearman_rho_all45": round(float(stats.spearmanr(d0["best_rmsd"], d1["best_rmsd"]).correlation), 4),
            "rank0_acc_agreement_of_45": int((d0["rank0_accurate"] == d1["rank0_accurate"]).sum()),
            "oracle_acc_agreement_of_45": int((d0["any_accurate"] == d1["any_accurate"]).sum()),
            # The same agreement counted over the 30 bound inputs only (states A and B).
            "rank0_acc_agreement_of_30_bound": int((d0.loc[bound0, "rank0_accurate"] == d1.loc[bound0, "rank0_accurate"]).sum()),
            "oracle_acc_agreement_of_30_bound": int((d0.loc[bound0, "any_accurate"] == d1.loc[bound0, "any_accurate"]).sum()),
            "protein_diversity_spearman_rho_n15": round(float(stats.spearmanr(v0, v1).correlation), 4),
            "seed0_rank0_bound_acc": int(d0.loc[d0.index.get_level_values("state").isin(BOUND), "rank0_accurate"].sum()),
            "seed1_rank0_bound_acc": int(d1.loc[d1.index.get_level_values("state").isin(BOUND), "rank0_accurate"].sum()),
            "seed0_oracle_bound_acc": int(d0.loc[d0.index.get_level_values("state").isin(BOUND), "any_accurate"].sum()),
            "seed1_oracle_bound_acc": int(d1.loc[d1.index.get_level_values("state").isin(BOUND), "any_accurate"].sum()),
        }

    # These 9 bound inputs had 0 of 5 accurate samples with MSA 256 at both step scales (seed 0);
    # list their results under every arm to see whether any becomes accurate.
    persistent_9 = ["AURKA_B", "CDK2_A", "CSNK2A1_A", "EGFR_A", "FGFR1_B", "GRIN1_B", "HSP90AA1_B", "MET_A", "PYL2_B"]
    unlock_rows = []
    for job in persistent_9:
        prot, _, st = job.rpartition("_")
        u_entry: Dict[str, object] = {"job": job}
        for arm, _, _, _, _, _ in available:
            sub = diag_df[(diag_df["arm"] == arm) & (diag_df["protein"] == prot) & (diag_df["state"] == st)]
            if not sub.empty:
                r = sub.iloc[0]
                u_entry[f"{arm}_best_rmsd"] = float(r["best_rmsd"])
                u_entry[f"{arm}_n_acc"] = int(r["n_accurate_of_5"])
        unlock_rows.append(u_entry)
    pd.DataFrame(unlock_rows).to_csv(out_dir / "grid_persistent_misses_audit.csv", index=False)

    # Diagnostic check of existing pocket_warning ML model on new arms
    ml_diag = evaluate_warning_model_diagnostic(feat_all, scores_all, out_dir / "pocket_warning_on_msa32.json")

    summary_json = {
        "arms_evaluated": [a[0] for a in available],
        "master_by_arm": {r["arm"]: r for r in master_rows},
        "marginal_2x2_effects": marginal_effects,
        "paired_tests": {
            f"{r['seed']}__{r['contrast']}__{r['metric']}": r
            for r in stat_df.to_dict(orient="records")
        } if not stat_df.empty else {},
        "seed0_vs_seed1_reproducibility": repro,
        "persistent_9_bound_misses": unlock_rows,
        "pocket_warning_ml_diagnostic": ml_diag,
    }
    (out_dir / "grid_summary.json").write_text(json.dumps(summary_json, indent=2) + "\n")

    print("=== 2x2 MSA x STEP_SCALE GRID MASTER TABLE ===")
    show_cols = [
        "arm", "msa_depth", "step_scale", "core_pair_mean_all45_A", "pred_nonpocket_peer_median_bound30_A",
        "rank0_apo_acc_of_15", "rank0_bound_acc_of_30", "oracle_apo_acc_of_15", "oracle_bound_acc_of_30",
        "rank0_both_own_of_15", "rank0_both_same_of_15", "oracle_both_own_of_15", "pred_r0_AB_shift_median_A",
    ]
    print(master_df[show_cols].to_string(index=False))
    return summary_json


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Command-line entry point; see the module docstring for options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", nargs="*", default=None)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "msa_grid")
    parser.add_argument("--bootstrap", type=int, default=5000)
    args = parser.parse_args(argv)
    run_analysis(args.arms, args.out_dir, n_boot=args.bootstrap)


if __name__ == "__main__":
    main()
