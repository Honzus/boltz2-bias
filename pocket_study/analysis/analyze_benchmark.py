"""Main comparison of the two seed-0 settings: step_scale 1.5 vs 1.2 (MSA depth 256).

Vocabulary. An input is one protein in one state (apo, ligand A or ligand B). Boltz makes 5
samples per input, ranked 0..4 by its own confidence score. A sample is "accurate" when its
pocket RMSD to the experimental structure of the input's own state is at most 2.0 angstrom
(``wrong_pocket == 0`` in the score files). A "selector" is a rule that picks one of the 5
samples without seeing the experiment. The "oracle" picks the sample closest to the experiment;
it is an upper bound, not a usable method.

Reads: data/scores/scores_scale15.csv, data/scores/scores_scale12.csv, and the out-of-fold
risk scores results/pocket_warning/heldout_risk_scores.csv (from ``make train``; "out-of-fold"
means each protein was scored by a model trained on the other 14).
Writes, to --out-dir (results/benchmark/):
- master_comparison_table.csv (one row per setting and selector, plus the oracle upper-bound rows)
- sampling_diagnostics_by_input.csv (per input: accurate samples out of 5, whether any sample
  is accurate, and a status: rank0_accurate, selection_miss or sampling_miss)
- protein_by_protein_comparison.csv (the same quantities for each of the 15 proteins)

Run (needs ``make score`` outputs in data/scores/ and ``make train``)::

    make analyze
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Sequence


import pandas as pd

from analysis.arms import MAIN_ARMS
from analysis.crystal_geometry import BOUND, STATES
from pocket_warning.selection import pick_best_of_five, two_ligand_counts


def select_samples(
    df: pd.DataFrame,
    score_col: str,
    ascending: bool,
    states: Sequence[str],
) -> pd.DataFrame:
    """Pick 1 of 5 samples per (arm, protein, state); exact ties go to the smaller Boltz rank."""
    return pick_best_of_five(df[df["state"].isin(states)], score_col, ascending)


def build_master_table(scores: pd.DataFrame, heldout_ml: pd.DataFrame) -> pd.DataFrame:
    """Build the unified comparison table across the two main arms (450 predictions), usable selectors, and oracle upper bound."""
    rows: List[Dict[str, object]] = []
    for arm in MAIN_ARMS:
        arm_df = scores[scores["arm"] == arm]
        ml_arm = heldout_ml[heldout_ml["arm"] == arm]

        # Selector 1: highest Boltz confidence (rank 0), for apo and bound inputs
        conf_apo = select_samples(arm_df, "confidence_score", ascending=False, states=("apo",))
        conf_bnd = select_samples(arm_df, "confidence_score", ascending=False, states=BOUND)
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

        # Selector 2: highest ligand ipTM (Boltz's confidence in the ligand placement); needs a ligand, so bound only
        iptm_bnd = select_samples(arm_df, "ligand_iptm", ascending=False, states=BOUND)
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

        # Selector 3: lowest out-of-fold pocket-warning risk; bound only
        ml_bnd = select_samples(ml_arm, "ml_risk", ascending=True, states=BOUND)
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

    # Oracle: picks by the experimental error, so it is reported separately from the usable selectors.
    for arm in MAIN_ARMS:
        arm_df = scores[scores["arm"] == arm]
        ora_apo = select_samples(arm_df, "own_pocket_rmsd", ascending=True, states=("apo",))
        ora_bnd = select_samples(arm_df, "own_pocket_rmsd", ascending=True, states=BOUND)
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
    """Classify each (arm, protein, state) input. ``rank0_accurate``: the top-ranked sample is accurate.
    ``selection_miss``: rank 0 is wrong but another sample is accurate (a better pick existed).
    ``sampling_miss``: none of the 5 samples is accurate (no pick could succeed)."""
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
    """One row per protein with, for each arm, the rank-0 and best-of-5 pocket RMSD (angstrom) per state,
    the number of accurate samples, and which ligand's crystal the A and B predictions resemble."""
    rows = []
    proteins = sorted(scores["protein"].unique())
    for prot in proteins:
        entry: Dict[str, object] = {"protein": prot}
        for arm in MAIN_ARMS:
            adf = scores[(scores["arm"] == arm) & (scores["protein"] == prot)]
            mdf = heldout_ml[(heldout_ml["arm"] == arm) & (heldout_ml["protein"] == prot)]
            for s in STATES:
                sdf = adf[adf["state"] == s].sort_values("rank")
                entry[f"{arm}_{s}_r0_rmsd"] = round(float(sdf.iloc[0]["own_pocket_rmsd"]), 2)
                entry[f"{arm}_{s}_best_rmsd"] = round(float(sdf["own_pocket_rmsd"].min()), 2)
                entry[f"{arm}_{s}_n_acc"] = int((sdf["wrong_pocket"] == 0).sum())
            # Does the rank-0 prediction for ligand A (and B) look like crystal A or crystal B?
            r0_a = adf[(adf["state"] == "A") & (adf["rank"] == 0)].iloc[0]["nearer_holo"]
            r0_b = adf[(adf["state"] == "B") & (adf["rank"] == 0)].iloc[0]["nearer_holo"]
            entry[f"{arm}_r0_AB_pref"] = f"{r0_a}/{r0_b}"
            # Same question for the sample the warning model prefers.
            ml_a = mdf[mdf["state"] == "A"].sort_values(["ml_risk", "rank"]).iloc[0]
            ml_b = mdf[mdf["state"] == "B"].sort_values(["ml_risk", "rank"]).iloc[0]
            entry[f"{arm}_ml_A_rmsd"] = round(float(ml_a["own_pocket_rmsd"]), 2)
            entry[f"{arm}_ml_B_rmsd"] = round(float(ml_b["own_pocket_rmsd"]), 2)
            entry[f"{arm}_ml_AB_pref"] = f"{ml_a['nearer_holo']}/{ml_b['nearer_holo']}"
        rows.append(entry)
    return pd.DataFrame(rows)


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Read the score and risk files, build the three tables, write them and print a summary."""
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
