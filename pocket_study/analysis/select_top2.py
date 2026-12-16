"""Evaluate Top-2 structure selection strategies across all available 2x2 MSA x step_scale arms.

Question: if we may keep 2 of the 5 samples of an input instead of 1, which pair should we keep?
A pair "hits" when at least one of its two samples is accurate (pocket RMSD to the experiment
<= 2.0 angstrom). "Zero-leakage" means the choice is made without any experimental structure,
so it could be made on a new protein. "Oracle" is the best of 5 by experimental error; it is
the ceiling, not a usable method.

Zero-leakage design:
- All Top-2 candidate choices are computed first by ``pocket_warning.top2_selector`` using
  only predicted mmCIFs and Boltz confidence JSON files.
- This script then evaluates the chosen pairs against crystal-scored CSVs (``data/scores/scores_*.csv``)
  and computes exact analytical expectations for ``random_pair_exact`` over all C(5,2)=10 pairs.

Outputs under ``results/selection_top2/``:
  - ``top2_selection_by_input.csv``   : Per (arm, protein, state, method) outcomes
  - ``top2_selection_summary.csv``    : Per (seed, arm, scope, method) hit rates, best-of-2 RMSD,
                                        selection-gap closure, and two-ligand coverage
  - ``top2_statistical_tests.csv``    : Paired tests + protein-clustered bootstrap 95% CIs
  - ``top2_summary.json``             : Structured JSON summary for figures & report claim verification
  - ``top2_pooled_tests.csv``         : Pooled paired tests of the diversity method vs baselines

Reads: runs/<arm>/ (predictions), data/scores/scores_<arm>.csv, data/cases.csv, for every arm
in analysis/arms.py that has both.

Run::

    make select_top2        # = PYTHONPATH=. python -m analysis.select_top2
    # options: --arms NAME [NAME ...], --out-dir DIR, --bootstrap N (default 5000)
"""
from __future__ import annotations

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

from analysis.arms import available_arms  # noqa: E402
from analysis.crystal_geometry import BOUND, STATES  # noqa: E402
from analysis.stats import BOOT_SEED, binom_two_sided_p, bootstrap_percentile_ci, wilcoxon_paired_tol  # noqa: E402
from pocket_warning.top2_selector import run_zero_leakage_top2_selection_for_arm  # noqa: E402

def exact_random_pair_stats(acc: Sequence[int], rmsds: Sequence[float]) -> Tuple[float, float]:
    """Exact average over all C(n, 2) unordered pairs of (any_accurate, min_rmsd)."""
    n = len(acc)
    pairs = list(combinations(range(n), 2))
    hit_prob = float(np.mean([1.0 if (acc[i] or acc[j]) else 0.0 for i, j in pairs]))
    exp_best_rmsd = float(np.mean([min(rmsds[i], rmsds[j]) for i, j in pairs]))
    return hit_prob, exp_best_rmsd


def protein_clustered_bootstrap_ci(
    df_arm_method: pd.DataFrame,
    value_col: str,
    n_boot: int = 5000,
    seed: int = BOOT_SEED,
) -> Tuple[float, float]:
    """Protein-clustered percentile 95% bootstrap CI for the mean of ``value_col``."""
    proteins = sorted(df_arm_method["protein"].unique())
    per_prot = [df_arm_method[df_arm_method["protein"] == p][value_col].mean() for p in proteins]
    return bootstrap_percentile_ci(per_prot, n_boot=n_boot, seed=seed)


def two_ligand_top2_coverage(arm_scores: pd.DataFrame, arm_picks: pd.DataFrame, method: str) -> Tuple[float, float]:
    """For one arm and method, count proteins (out of 15) whose kept samples cover both ligands.

    Returns (both_states_accurate, both_own): both ligand-A and ligand-B inputs have an accurate
    kept sample, and the kept samples include one nearer crystal A (for A) and one nearer crystal B
    (for B). ``random_pair_exact`` returns expected counts, so they can be fractional.
    """
    proteins = sorted(arm_scores["protein"].unique())
    both_acc = 0.0
    both_own = 0.0
    for prot in proteins:
        sa = arm_scores[(arm_scores["protein"] == prot) & (arm_scores["state"] == "A")].sort_values("rank").reset_index(drop=True)
        sb = arm_scores[(arm_scores["protein"] == prot) & (arm_scores["state"] == "B")].sort_values("rank").reset_index(drop=True)
        if method == "random_pair_exact":
            acc_a = (sa["wrong_pocket"] == 0).astype(int).tolist()
            acc_b = (sb["wrong_pocket"] == 0).astype(int).tolist()
            pa, _ = exact_random_pair_stats(acc_a, sa["own_pocket_rmsd"].tolist())
            pb, _ = exact_random_pair_stats(acc_b, sb["own_pocket_rmsd"].tolist())
            both_acc += pa * pb
            own_a = (sa["nearer_holo"] == "A").astype(int).tolist()
            own_b = (sb["nearer_holo"] == "B").astype(int).tolist()
            poa, _ = exact_random_pair_stats(own_a, sa["own_pocket_rmsd"].tolist())
            pob, _ = exact_random_pair_stats(own_b, sb["own_pocket_rmsd"].tolist())
            both_own += poa * pob
        elif method == "top1_confidence":
            r0a = sa.iloc[0]
            r0b = sb.iloc[0]
            both_acc += float((r0a["wrong_pocket"] == 0) and (r0b["wrong_pocket"] == 0))
            both_own += float((r0a["nearer_holo"] == "A") and (r0b["nearer_holo"] == "B"))
        elif method == "oracle_best_of_5":
            both_acc += float(((sa["wrong_pocket"] == 0).any()) and ((sb["wrong_pocket"] == 0).any()))
            both_own += float(((sa["nearer_holo"] == "A").any()) and ((sb["nearer_holo"] == "B").any()))
        else:
            pa_row = arm_picks[(arm_picks["protein"] == prot) & (arm_picks["state"] == "A") & (arm_picks["method"] == method)].iloc[0]
            pb_row = arm_picks[(arm_picks["protein"] == prot) & (arm_picks["state"] == "B") & (arm_picks["method"] == method)].iloc[0]
            ranks_a = [int(pa_row["first_rank"]), int(pa_row["second_rank"])]
            ranks_b = [int(pb_row["first_rank"]), int(pb_row["second_rank"])]
            sub_a = sa[sa["rank"].isin(ranks_a)]
            sub_b = sb[sb["rank"].isin(ranks_b)]
            both_acc += float(((sub_a["wrong_pocket"] == 0).any()) and ((sub_b["wrong_pocket"] == 0).any()))
            both_own += float(((sub_a["nearer_holo"] == "A").any()) and ((sub_b["nearer_holo"] == "B").any()))
    return both_acc, both_own


def evaluate_available_arms(
    arms_filter: Optional[Sequence[str]],
    out_dir: Path,
    n_boot: int = 5000,
) -> Dict[str, object]:
    """For every available arm: choose the pairs (label-free), then score them against the crystals.

    Writes the result files to ``out_dir`` and returns the dict saved as top2_summary.json.
    """
    with (ROOT / "data" / "cases.csv").open() as fh:
        valid_proteins = [row["gene"] for row in csv.DictReader(fh)]

    available = available_arms(arms_filter, ROOT)

    if not available:
        raise RuntimeError("No matching run/score arms found.")

    by_input_rows: List[Dict[str, object]] = []
    summary_rows: List[Dict[str, object]] = []
    stat_rows: List[Dict[str, object]] = []
    arm_meta_map: Dict[str, Dict[str, object]] = {}

    for arm, seed, msa_depth, step_scale, run_path, score_path in available:
        arm_meta_map[arm] = {"seed": seed, "msa_depth": msa_depth, "step_scale": step_scale}
        scores = pd.read_csv(score_path)
        scores["accurate"] = (scores["wrong_pocket"] == 0).astype(int)

        # 1. Zero-leakage Top-2 selection strictly from predicted CIFs + confidence JSONs
        zero_leak_rows = run_zero_leakage_top2_selection_for_arm(run_path, arm=arm, valid_proteins=valid_proteins)
        zl_df = pd.DataFrame(zero_leak_rows)

        # 2. Only now use the experimental scores, to grade choices that are already fixed.
        score_lookup = scores.set_index(["protein", "state", "rank"])
        arm_eval_rows: List[Dict[str, object]] = []

        for (prot, state), grp in scores.groupby(["protein", "state"], sort=True):
            grp = grp.sort_values("rank").reset_index(drop=True)
            acc_vec = grp["accurate"].tolist()
            rmsd_vec = grp["own_pocket_rmsd"].tolist()
            r0_acc = int(acc_vec[0])
            r0_rmsd = float(rmsd_vec[0])
            ora_acc = int(any(acc_vec))
            ora_rmsd = float(min(rmsd_vec))
            n_acc_5 = int(sum(acc_vec))

            # Reference 1-of-5 baseline (Top-1 confidence)
            arm_eval_rows.append({
                "seed": seed, "msa_depth": msa_depth, "step_scale": step_scale, "arm": arm,
                "protein": prot, "state": state, "method": "top1_confidence",
                "first_rank": 0, "second_rank": -1, "max_pocket_diff_A": float("nan"),
                "n_pocket_mask_residues": 0, "used_fallback": 0,
                "any_accurate": float(r0_acc), "best_of_2_rmsd": round(r0_rmsd, 5),
                "first_rmsd": round(r0_rmsd, 5), "second_rmsd": float("nan"),
                "rank0_accurate": r0_acc, "rank0_rmsd": round(r0_rmsd, 5),
                "oracle5_accurate": ora_acc, "oracle5_rmsd": round(ora_rmsd, 5),
                "n_accurate_of_5": n_acc_5, "rescued_selection_miss": 0.0,
            })

            # Exact random pair baseline over all C(5,2)=10 pairs
            rand_hit, rand_rmsd = exact_random_pair_stats(acc_vec, rmsd_vec)
            arm_eval_rows.append({
                "seed": seed, "msa_depth": msa_depth, "step_scale": step_scale, "arm": arm,
                "protein": prot, "state": state, "method": "random_pair_exact",
                "first_rank": -1, "second_rank": -1, "max_pocket_diff_A": float("nan"),
                "n_pocket_mask_residues": 0, "used_fallback": 0,
                "any_accurate": round(rand_hit, 6), "best_of_2_rmsd": round(rand_rmsd, 5),
                "first_rmsd": float("nan"), "second_rmsd": float("nan"),
                "rank0_accurate": r0_acc, "rank0_rmsd": round(r0_rmsd, 5),
                "oracle5_accurate": ora_acc, "oracle5_rmsd": round(ora_rmsd, 5),
                "n_accurate_of_5": n_acc_5,
                "rescued_selection_miss": round(rand_hit, 6) if (r0_acc == 0 and ora_acc == 1) else 0.0,
            })

            # Crystal oracle ceiling (best of 5)
            best_rank = int(grp.sort_values(["own_pocket_rmsd", "rank"]).iloc[0]["rank"])
            arm_eval_rows.append({
                "seed": seed, "msa_depth": msa_depth, "step_scale": step_scale, "arm": arm,
                "protein": prot, "state": state, "method": "oracle_best_of_5",
                "first_rank": best_rank, "second_rank": -1, "max_pocket_diff_A": float("nan"),
                "n_pocket_mask_residues": 0, "used_fallback": 0,
                "any_accurate": float(ora_acc), "best_of_2_rmsd": round(ora_rmsd, 5),
                "first_rmsd": round(ora_rmsd, 5), "second_rmsd": float("nan"),
                "rank0_accurate": r0_acc, "rank0_rmsd": round(r0_rmsd, 5),
                "oracle5_accurate": ora_acc, "oracle5_rmsd": round(ora_rmsd, 5),
                "n_accurate_of_5": n_acc_5,
                "rescued_selection_miss": 1.0 if (r0_acc == 0 and ora_acc == 1) else 0.0,
            })

            # Deterministic zero-leakage Top-2 methods
            sub_zl = zl_df[(zl_df["protein"] == prot) & (zl_df["state"] == state)]
            for _, zrow in sub_zl.iterrows():
                r1, r2 = int(zrow["first_rank"]), int(zrow["second_rank"])
                s1 = score_lookup.loc[(prot, state, r1)]
                s2 = score_lookup.loc[(prot, state, r2)]
                hit = 1.0 if (int(s1["accurate"]) == 1 or int(s2["accurate"]) == 1) else 0.0
                b2_rmsd = min(float(s1["own_pocket_rmsd"]), float(s2["own_pocket_rmsd"]))
                arm_eval_rows.append({
                    "seed": seed, "msa_depth": msa_depth, "step_scale": step_scale, "arm": arm,
                    "protein": prot, "state": state, "method": str(zrow["method"]),
                    "first_rank": r1, "second_rank": r2,
                    "max_pocket_diff_A": zrow["max_pocket_diff_A"],
                    "n_pocket_mask_residues": int(zrow["n_pocket_mask_residues"]),
                    "used_fallback": int(zrow["used_fallback"]),
                    "any_accurate": hit, "best_of_2_rmsd": round(b2_rmsd, 5),
                    "first_rmsd": round(float(s1["own_pocket_rmsd"]), 5),
                    "second_rmsd": round(float(s2["own_pocket_rmsd"]), 5),
                    "rank0_accurate": r0_acc, "rank0_rmsd": round(r0_rmsd, 5),
                    "oracle5_accurate": ora_acc, "oracle5_rmsd": round(ora_rmsd, 5),
                    "n_accurate_of_5": n_acc_5,
                    "rescued_selection_miss": 1.0 if (r0_acc == 0 and ora_acc == 1 and hit == 1.0) else 0.0,
                })

        arm_eval_df = pd.DataFrame(arm_eval_rows)
        by_input_rows.extend(arm_eval_rows)

        # Summarize per scope (bound_30, apo_15, all_45)
        scopes = [
            ("bound_30", BOUND, [
                "top1_confidence",
                "random_pair_exact",
                "top2_confidence",
                "top2_ligand_iptm",
                "conf1_plus_max_pocket_diff",
                "conf1_plus_max_pocket_diff_r0mask",
                "oracle_best_of_5",
            ]),
            ("apo_15", ("apo",), [
                "top1_confidence",
                "random_pair_exact",
                "top2_confidence",
                "conf1_plus_max_pocket_diff",
                "oracle_best_of_5",
            ]),
            ("all_45", STATES, [
                "top1_confidence",
                "random_pair_exact",
                "top2_confidence",
                "conf1_plus_max_pocket_diff",
                "oracle_best_of_5",
            ]),
        ]

        for scope_name, st_tuple, method_list in scopes:
            sub_scope = arm_eval_df[arm_eval_df["state"].isin(st_tuple)]
            n_inputs = len(st_tuple) * len(valid_proteins)
            r0_ref = sub_scope[sub_scope["method"] == "top1_confidence"]
            ora_ref = sub_scope[sub_scope["method"] == "oracle_best_of_5"]
            n_sel_misses = int(((r0_ref["rank0_accurate"] == 0) & (r0_ref["oracle5_accurate"] == 1)).sum())
            r0_sum = float(r0_ref["any_accurate"].sum())
            ora_sum = float(ora_ref["any_accurate"].sum())

            for method in method_list:
                mdf = sub_scope[sub_scope["method"] == method]
                if mdf.empty:
                    continue
                acc_sum = float(mdf["any_accurate"].sum())
                acc_rate = acc_sum / n_inputs
                ci_lo, ci_hi = protein_clustered_bootstrap_ci(mdf, "any_accurate", n_boot=n_boot, seed=BOOT_SEED)
                rescued = float(mdf["rescued_selection_miss"].sum())
                gap_closed = (acc_sum - r0_sum) / (ora_sum - r0_sum) if ora_sum > r0_sum else float("nan")
                both_acc, both_own = (float("nan"), float("nan"))
                if scope_name == "bound_30":
                    both_acc, both_own = two_ligand_top2_coverage(scores, zl_df, method)
                summary_rows.append({
                    "seed": seed,
                    "msa_depth": msa_depth,
                    "step_scale": step_scale,
                    "arm": arm,
                    "scope": scope_name,
                    "n_inputs": n_inputs,
                    "method": method,
                    "accurate_count": round(acc_sum, 4),
                    "accurate_rate": round(acc_rate, 4),
                    "ci95_lo": round(ci_lo, 4),
                    "ci95_hi": round(ci_hi, 4),
                    "median_best_of_2_rmsd_A": round(float(mdf["best_of_2_rmsd"].median()), 4),
                    "mean_best_of_2_rmsd_A": round(float(mdf["best_of_2_rmsd"].mean()), 4),
                    "n_selection_misses_in_arm": n_sel_misses,
                    "selection_misses_rescued": round(rescued, 4),
                    "oracle_gap_closed_frac": round(gap_closed, 4) if np.isfinite(gap_closed) else None,
                    "n_fallback_inputs": int(mdf["used_fallback"].sum()),
                    "two_ligand_both_acc_of_15": round(both_acc, 4) if np.isfinite(both_acc) else None,
                    "two_ligand_both_own_of_15": round(both_own, 4) if np.isfinite(both_own) else None,
                })

        # Paired statistical tests on bound_30: conf1_plus_max_pocket_diff vs baselines
        bnd = arm_eval_df[arm_eval_df["state"].isin(["A", "B"])]
        div_df = bnd[bnd["method"] == "conf1_plus_max_pocket_diff"].set_index(["protein", "state"])
        for baseline in ("top2_confidence", "top2_ligand_iptm", "random_pair_exact", "top1_confidence"):
            base_df = bnd[bnd["method"] == baseline].set_index(["protein", "state"]).loc[div_df.index]
            diff_acc = div_df["any_accurate"] - base_df["any_accurate"]
            diff_rmsd = div_df["best_of_2_rmsd"] - base_df["best_of_2_rmsd"]
            wins = int((diff_acc > 1e-9).sum())
            losses = int((diff_acc < -1e-9).sum())
            ties = int(len(diff_acc) - wins - losses)
            p_sign = binom_two_sided_p(min(wins, losses), wins + losses)

            prot_div_acc = div_df.groupby(level="protein")["any_accurate"].mean()
            prot_base_acc = base_df.groupby(level="protein")["any_accurate"].mean()
            p_wilc_acc = wilcoxon_paired_tol(prot_div_acc, prot_base_acc)["p_value"]

            prot_div_rmsd = div_df.groupby(level="protein")["best_of_2_rmsd"].mean()
            prot_base_rmsd = base_df.groupby(level="protein")["best_of_2_rmsd"].mean()
            p_wilc_rmsd = wilcoxon_paired_tol(prot_div_rmsd, prot_base_rmsd)["p_value"]

            stat_rows.append({
                "seed": seed,
                "msa_depth": msa_depth,
                "step_scale": step_scale,
                "arm": arm,
                "comparison": f"conf1_plus_max_pocket_diff_vs_{baseline}",
                "delta_accurate_inputs": round(float(diff_acc.sum()), 4),
                "delta_accurate_rate": round(float(diff_acc.mean()), 4),
                "input_wins": wins,
                "input_losses": losses,
                "input_ties": ties,
                "sign_test_input_p": round(p_sign, 4),
                "wilcoxon_protein_acc_p": round(p_wilc_acc, 4),
                "delta_mean_best2_rmsd_A": round(float(diff_rmsd.mean()), 4),
                "wilcoxon_protein_rmsd_p": round(p_wilc_rmsd, 4),
            })

    by_input_df = pd.DataFrame(by_input_rows)
    summary_df = pd.DataFrame(summary_rows)
    stat_df = pd.DataFrame(stat_rows)

    # Pooled across arms within each seed (e.g., all 4 Seed-0 arms = 120 bound inputs) and across both seeds
    pooled_tests = []
    for label, subset_arms in [
        ("seed0_all_4_arms", [a for a, m in arm_meta_map.items() if m["seed"] == 0]),
        ("seed1_all_4_arms", [a for a, m in arm_meta_map.items() if m["seed"] == 1]),
        ("all_available_arms", list(arm_meta_map.keys())),
    ]:
        if len(subset_arms) < 2:
            continue
        bnd = by_input_df[(by_input_df["arm"].isin(subset_arms)) & (by_input_df["state"].isin(["A", "B"]))]
        div_df = bnd[bnd["method"] == "conf1_plus_max_pocket_diff"].set_index(["arm", "protein", "state"])
        for baseline in ("top2_confidence", "top2_ligand_iptm", "random_pair_exact", "top1_confidence"):
            base_df = bnd[bnd["method"] == baseline].set_index(["arm", "protein", "state"]).loc[div_df.index]
            diff_acc = div_df["any_accurate"] - base_df["any_accurate"]
            diff_rmsd = div_df["best_of_2_rmsd"] - base_df["best_of_2_rmsd"]
            prot_div_acc = div_df.groupby(level="protein")["any_accurate"].mean()
            prot_base_acc = base_df.groupby(level="protein")["any_accurate"].mean()
            p_wilc = wilcoxon_paired_tol(prot_div_acc, prot_base_acc)["p_value"]
            prot_div_rmsd = div_df.groupby(level="protein")["best_of_2_rmsd"].mean()
            prot_base_rmsd = base_df.groupby(level="protein")["best_of_2_rmsd"].mean()
            p_wilc_r = wilcoxon_paired_tol(prot_div_rmsd, prot_base_rmsd)["p_value"]

            # Protein-clustered bootstrap CI on pooled delta_accurate_rate
            lo, hi = bootstrap_percentile_ci((prot_div_acc - prot_base_acc).to_numpy(), n_boot=n_boot)
            pooled_tests.append({
                "pool": label,
                "n_arms": len(subset_arms),
                "n_bound_inputs": len(div_df),
                "comparison": f"conf1_plus_max_pocket_diff_vs_{baseline}",
                "div_accurate_total": round(float(div_df["any_accurate"].sum()), 4),
                "base_accurate_total": round(float(base_df["any_accurate"].sum()), 4),
                "delta_accurate_inputs": round(float(diff_acc.sum()), 4),
                "delta_accurate_rate": round(float(diff_acc.mean()), 4),
                "delta_rate_ci95_lo": round(float(lo), 4),
                "delta_rate_ci95_hi": round(float(hi), 4),
                "proteins_div_better": int((prot_div_acc > prot_base_acc + 1e-12).sum()),
                "proteins_base_better": int((prot_div_acc < prot_base_acc - 1e-12).sum()),
                "wilcoxon_protein_acc_p": round(p_wilc, 4),
                "delta_mean_best2_rmsd_A": round(float(diff_rmsd.mean()), 4),
                "wilcoxon_protein_rmsd_p": round(p_wilc_r, 4),
            })

    out_dir.mkdir(parents=True, exist_ok=True)
    by_input_df.to_csv(out_dir / "top2_selection_by_input.csv", index=False)
    summary_df.to_csv(out_dir / "top2_selection_summary.csv", index=False)
    stat_df.to_csv(out_dir / "top2_statistical_tests.csv", index=False)
    pooled_df = pd.DataFrame(pooled_tests)
    if not pooled_df.empty:
        pooled_df.to_csv(out_dir / "top2_pooled_tests.csv", index=False)

    # Structured JSON summary for claims verification & plotting
    summary_json: Dict[str, object] = {
        "arms_evaluated": [a[0] for a in available],
        "bound_summary": {},
        "all45_summary": {},
        "apo15_summary": {},
        "pooled_tests": {f"{r['pool']}__{r['comparison']}": r for r in pooled_tests},
    }
    for scope_key, scope_name in [("bound_summary", "bound_30"), ("apo15_summary", "apo_15"), ("all45_summary", "all_45")]:
        sub = summary_df[summary_df["scope"] == scope_name]
        bucket: Dict[str, Dict[str, object]] = {}
        for _, r in sub.iterrows():
            bucket.setdefault(str(r["arm"]), {})[str(r["method"])] = {
                "accurate_count": float(r["accurate_count"]),
                "accurate_rate": float(r["accurate_rate"]),
                "ci95": [float(r["ci95_lo"]), float(r["ci95_hi"])],
                "median_best_of_2_rmsd_A": float(r["median_best_of_2_rmsd_A"]),
                "mean_best_of_2_rmsd_A": float(r["mean_best_of_2_rmsd_A"]),
                "n_selection_misses_in_arm": int(r["n_selection_misses_in_arm"]),
                "selection_misses_rescued": float(r["selection_misses_rescued"]),
                "oracle_gap_closed_frac": None if pd.isna(r["oracle_gap_closed_frac"]) else float(r["oracle_gap_closed_frac"]),
                "n_fallback_inputs": int(r["n_fallback_inputs"]),
                "two_ligand_both_acc_of_15": None if pd.isna(r["two_ligand_both_acc_of_15"]) else float(r["two_ligand_both_acc_of_15"]),
                "two_ligand_both_own_of_15": None if pd.isna(r["two_ligand_both_own_of_15"]) else float(r["two_ligand_both_own_of_15"]),
            }
        summary_json[scope_key] = bucket

    (out_dir / "top2_summary.json").write_text(json.dumps(summary_json, indent=2) + "\n")

    print("=== TOP-2 SELECTION SUMMARY (BOUND / 30) ===")
    cols = ["arm", "method", "accurate_count", "accurate_rate", "median_best_of_2_rmsd_A", "selection_misses_rescued", "n_selection_misses_in_arm", "two_ligand_both_own_of_15"]
    print(summary_df[summary_df["scope"] == "bound_30"][cols].to_string(index=False))
    if not pooled_df.empty:
        print("\n=== POOLED PAIRED TESTS (Conf#1+MaxPocketDiff vs Baselines) ===")
        print(pooled_df[["pool", "comparison", "div_accurate_total", "base_accurate_total", "delta_accurate_inputs", "wilcoxon_protein_acc_p", "delta_mean_best2_rmsd_A"]].to_string(index=False))
    return summary_json


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Command-line entry point; see the module docstring."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", nargs="*", default=None, help="Optional subset of arm names to evaluate")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "selection_top2")
    parser.add_argument("--bootstrap", type=int, default=5000)
    args = parser.parse_args(argv)
    evaluate_available_arms(args.arms, args.out_dir, n_boot=args.bootstrap)


if __name__ == "__main__":
    main()
