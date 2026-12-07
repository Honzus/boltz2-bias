"""Compile the Master Comparison Table, Oracle sampling diagnostics, and protein-by-protein tables.

Reads scores_scale15.csv, scores_scale12.csv, and Student 3's heldout_risk_scores.csv.
Produces:
- master_comparison_table.csv (one row per setting & selector + separate oracle upper-bound block)
- sampling_diagnostics_by_input.csv (accurate count / 5, any-of-5 recovery, failure taxonomy)
- protein_by_protein_comparison.csv (paired outcomes across all 15 proteins)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pocket_warning.selection import pick_best_of_five, two_ligand_counts  # noqa: E402


def select_samples(
    df: pd.DataFrame,
    score_col: str,
    ascending: bool,
    states: Sequence[str],
) -> pd.DataFrame:
    """Pick 1 of 5 samples per (arm, protein, state); exact ties go to the smaller Boltz rank."""
    return pick_best_of_five(df[df["state"].isin(states)], score_col, ascending)


def build_master_table(scores: pd.DataFrame, heldout_ml: pd.DataFrame) -> pd.DataFrame:
    """Build the unified comparison table across both arms, usable selectors, and oracle upper bound."""
    rows: List[Dict[str, object]] = []
    arms = ["scale15", "scale12"]

    for arm in arms:
        arm_df = scores[scores["arm"] == arm]
        ml_arm = heldout_ml[heldout_ml["arm"] == arm]

        # 1. Highest Boltz confidence (rank 0) — apo + bound
        conf_apo = select_samples(arm_df, "confidence_score", ascending=False, states=("apo",))
        conf_bnd = select_samples(arm_df, "confidence_score", ascending=False, states=("A", "B"))
        tl = two_ligand_counts(conf_bnd)
        rows.append({
            "category": "Usable selector",
            "setting": arm,
            "selector": "Highest Boltz confidence (rank 0)",
            "apo_accurate_of_15": int((conf_apo["wrong_pocket"] == 0).sum()),
            "bound_accurate_of_30": int((conf_bnd["wrong_pocket"] == 0).sum()),
            "both_own_of_15": tl["both_own"],
            "both_same_of_15": tl["both_same"],
            "swap_or_tie_of_15": tl["neither"],
            "bound_median_rmsd_A": round(float(conf_bnd["own_pocket_rmsd"].median()), 3),
        })

        # 2. Highest ligand ipTM — bound only
        iptm_bnd = select_samples(arm_df, "ligand_iptm", ascending=False, states=("A", "B"))
        tl = two_ligand_counts(iptm_bnd)
        rows.append({
            "category": "Usable selector",
            "setting": arm,
            "selector": "Highest ligand ipTM (bound only)",
            "apo_accurate_of_15": None,
            "bound_accurate_of_30": int((iptm_bnd["wrong_pocket"] == 0).sum()),
            "both_own_of_15": tl["both_own"],
            "both_same_of_15": tl["both_same"],
            "swap_or_tie_of_15": tl["neither"],
            "bound_median_rmsd_A": round(float(iptm_bnd["own_pocket_rmsd"].median()), 3),
        })

        # 3. Lowest held-out ML risk — bound only
        ml_bnd = select_samples(ml_arm, "ml_risk", ascending=True, states=("A", "B"))
        tl = two_ligand_counts(ml_bnd)
        rows.append({
            "category": "Usable selector",
            "setting": arm,
            "selector": "Lowest held-out ML risk (bound only)",
            "apo_accurate_of_15": None,
            "bound_accurate_of_30": int((ml_bnd["wrong_pocket"] == 0).sum()),
            "both_own_of_15": tl["both_own"],
            "both_same_of_15": tl["both_same"],
            "swap_or_tie_of_15": tl["neither"],
            "bound_median_rmsd_A": round(float(ml_bnd["own_pocket_rmsd"].median()), 3),
        })

    # Retrospective crystal-reference upper bound (kept separate from usable selectors!)
    for arm in arms:
        arm_df = scores[scores["arm"] == arm]
        ora_apo = select_samples(arm_df, "own_pocket_rmsd", ascending=True, states=("apo",))
        ora_bnd = select_samples(arm_df, "own_pocket_rmsd", ascending=True, states=("A", "B"))
        tl = two_ligand_counts(ora_bnd)
        rows.append({
            "category": "Retrospective upper bound (crystal oracle)",
            "setting": arm,
            "selector": "Best of 5 by crystal error (oracle)",
            "apo_accurate_of_15": int((ora_apo["wrong_pocket"] == 0).sum()),
            "bound_accurate_of_30": int((ora_bnd["wrong_pocket"] == 0).sum()),
            "both_own_of_15": tl["both_own"],
            "both_same_of_15": tl["both_same"],
            "swap_or_tie_of_15": tl["neither"],
            "bound_median_rmsd_A": round(float(ora_bnd["own_pocket_rmsd"].median()), 3),
        })

    return pd.DataFrame(rows)


def build_sampling_diagnostics(scores: pd.DataFrame) -> pd.DataFrame:
    """Classify each (arm, protein, state) input by sampling recovery vs. rank-0 selection."""
    rows = []
    for (arm, protein, state), grp in scores.groupby(["arm", "protein", "state"], sort=True):
        grp = grp.sort_values("rank")
        n_samples = len(grp)
        n_acc = int((grp["wrong_pocket"] == 0).sum())
        any_acc = int(n_acc > 0)
        r0 = grp.iloc[0]
        r0_acc = int(r0["wrong_pocket"] == 0)
        best_row = grp.sort_values(["own_pocket_rmsd", "rank"]).iloc[0]
        if r0_acc:
            status = "rank0_accurate"
        elif any_acc:
            status = "selection_miss"
        else:
            status = "sampling_miss"
        rows.append({
            "arm": arm,
            "protein": protein,
            "state": state,
            "n_samples": n_samples,
            "n_accurate_of_5": n_acc,
            "any_accurate": any_acc,
            "rank0_accurate": r0_acc,
            "rank0_rmsd": round(float(r0["own_pocket_rmsd"]), 4),
            "best_rmsd": round(float(best_row["own_pocket_rmsd"]), 4),
            "best_rank": int(best_row["rank"]),
            "worst_rmsd": round(float(grp["own_pocket_rmsd"].max()), 4),
            "rmsd_spread": round(float(grp["own_pocket_rmsd"].max() - grp["own_pocket_rmsd"].min()), 4),
            "status": status,
        })
    return pd.DataFrame(rows)


def build_protein_table(scores: pd.DataFrame, heldout_ml: pd.DataFrame) -> pd.DataFrame:
    """Create a paired protein-by-protein summary across scale15 and scale12."""
    rows = []
    proteins = sorted(scores["protein"].unique())
    for prot in proteins:
        entry: Dict[str, object] = {"protein": prot}
        for arm in ("scale15", "scale12"):
            adf = scores[(scores["arm"] == arm) & (scores["protein"] == prot)]
            mdf = heldout_ml[(heldout_ml["arm"] == arm) & (heldout_ml["protein"] == prot)]
            for s in ("apo", "A", "B"):
                sdf = adf[adf["state"] == s].sort_values("rank")
                entry[f"{arm}_{s}_r0_rmsd"] = round(float(sdf.iloc[0]["own_pocket_rmsd"]), 2)
                entry[f"{arm}_{s}_best_rmsd"] = round(float(sdf["own_pocket_rmsd"].min()), 2)
                entry[f"{arm}_{s}_n_acc"] = int((sdf["wrong_pocket"] == 0).sum())
            # Rank-0 two-ligand preference
            r0_a = adf[(adf["state"] == "A") & (adf["rank"] == 0)].iloc[0]["nearer_holo"]
            r0_b = adf[(adf["state"] == "B") & (adf["rank"] == 0)].iloc[0]["nearer_holo"]
            entry[f"{arm}_r0_AB_pref"] = f"{r0_a}/{r0_b}"
            # ML-selected two-ligand preference
            ml_a = mdf[mdf["state"] == "A"].sort_values(["ml_risk", "rank"]).iloc[0]
            ml_b = mdf[mdf["state"] == "B"].sort_values(["ml_risk", "rank"]).iloc[0]
            entry[f"{arm}_ml_A_rmsd"] = round(float(ml_a["own_pocket_rmsd"]), 2)
            entry[f"{arm}_ml_B_rmsd"] = round(float(ml_b["own_pocket_rmsd"]), 2)
            entry[f"{arm}_ml_AB_pref"] = f"{ml_a['nearer_holo']}/{ml_b['nearer_holo']}"
        rows.append(entry)
    return pd.DataFrame(rows)


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale15", type=Path, required=True)
    parser.add_argument("--scale12", type=Path, required=True)
    parser.add_argument("--heldout-ml", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    scores = pd.concat([pd.read_csv(args.scale15), pd.read_csv(args.scale12)], ignore_index=True)
    heldout = pd.read_csv(args.heldout_ml)

    master = build_master_table(scores, heldout)
    diag = build_sampling_diagnostics(scores)
    by_prot = build_protein_table(scores, heldout)

    master.to_csv(args.out_dir / "master_comparison_table.csv", index=False)
    diag.to_csv(args.out_dir / "sampling_diagnostics_by_input.csv", index=False)
    by_prot.to_csv(args.out_dir / "protein_by_protein_comparison.csv", index=False)

    print("=== MASTER COMPARISON TABLE ===")
    print(master.to_string(index=False))
    print("\n=== SAMPLING vs SELECTION FAILURE TAXONOMY ===")
    print(diag.groupby(["arm", "state", "status"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
