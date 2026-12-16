"""(g) Geometric robustness checks.

1. Reference frame: score_samples.py superposes every model on crystal A's core and compares
   it with each crystal placed in the same frame. Here every model is also fitted directly
   onto its own crystal's core; the difference bounds the effect of the shared frame.
2. Accuracy-cutoff sweep (1.5 / 2.0 / 2.5 Å) for rank 0 and the crystal oracle.
3. Tie-band sensitivity of the two-ligand preference (``nearer_holo``) for every selector.
4. Core-frame ensemble diversity: pairwise peer RMSD after superposing on the rigid crystal
   core (from data/cases/moving/*.json) rather than on all non-pocket Cα atoms, measured on the
   crystal pocket mask (all 90 inputs, apo included) and on the union of predicted contact
   residues (60 bound inputs), for comparison with the warning feature.

Section g of ``make supplementary``. Reads data/scores/*.csv, results/pocket_warning/heldout_risk_scores.csv, runs/ and data/cases/. Writes g_*.csv to results/supplementary/.
Run one section alone: ``PYTHONPATH=. python -m analysis.supplementary.run_all --only g``.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from .common import ARMS, BOUND, CUTOFF_A, PROTEINS, ROOT, STATES, load_cases_csv, r4, write_csv


def _model_path(arm: str, job: str, rank: int):
    """Path of the predicted structure file of sample ``rank`` of input ``job`` in run ``arm``."""
    return ROOT / "runs" / arm / "boltz_results_inputs" / "predictions" / job / f"{job}_model_{rank}.cif"


def _pairwise_core_median(models: List[Dict[int, np.ndarray]], core: List[int], pocket: List[int]) -> List[float]:
    """For each of the samples, the median pocket RMSD (angstrom) to the other samples after superposing each pair on the
    core residues. ``models`` map residue index -> C-alpha xyz; ``core``/``pocket`` are residue indices.
    """
    from pocket_warning.features import kabsch_aligned_rmsd
    n = len(models)
    out = []
    for i in range(n):
        dists = []
        for j in range(n):
            if i == j:
                continue
            common = set(models[i]) & set(models[j])
            c = [p for p in core if p in common]
            q = [p for p in pocket if p in common]
            dists.append(kabsch_aligned_rmsd(np.array([models[i][p] for p in c]), np.array([models[j][p] for p in c]),
                                             np.array([models[i][p] for p in q]), np.array([models[j][p] for p in q])))
        out.append(float(np.median(dists)))
    return out


def cutoff_sweep(scores: pd.DataFrame, cutoffs=(1.5, 2.0, 2.5)) -> pd.DataFrame:
    """How many inputs count as accurate under other accuracy cut-offs, for rank 0 and for the crystal oracle.

    Input: ``scores`` is the concatenated data/scores/*.csv of the arms to sweep (columns arm, protein,
    state, rank, own_pocket_rmsd); ``cutoffs`` are pocket RMSD cut-offs in angstrom (the benchmark
    uses 2.0). For every arm, cut-off and selector ("rank0" = the highest-confidence sample, "oracle"
    = the sample with the smallest own_pocket_rmsd) it counts the inputs whose selected sample is at
    or below the cut-off. Output columns: arm, cutoff_A, selector, apo_accurate_of_15,
    bound_accurate_of_30. Rows are ordered by arm (as in ``ARMS``), then cut-off, then rank0 before oracle.
    """
    sweep_rows = []
    for arm in ARMS:
        a = scores[scores.arm == arm]
        r0 = a[a["rank"] == 0]
        best = a.groupby(["protein", "state"])["own_pocket_rmsd"].min().reset_index()
        for cut in cutoffs:
            for label, df_ in (("rank0", r0), ("oracle", best)):
                sweep_rows.append({"arm": arm, "cutoff_A": cut, "selector": label,
                                   "apo_accurate_of_15": int((df_[df_.state == "apo"].own_pocket_rmsd <= cut).sum()),
                                   "bound_accurate_of_30": int((df_[df_.state.isin(BOUND)].own_pocket_rmsd <= cut).sum())})
    return pd.DataFrame(sweep_rows)


def run(scores: pd.DataFrame, oof: pd.DataFrame, out_dir) -> Dict:
    """Section g. The four geometry checks listed in the module docstring. ``scores`` is the concatenated
    data/scores/*.csv of the two main arms; ``oof`` is results/pocket_warning/heldout_risk_scores.csv
    (300 bound predictions, each scored by a model that never saw its protein).
    Writes g_*.csv to ``out_dir``; returns the numbers.
    """
    from analysis.crystal_geometry import aligned_pocket, evaluate, load_case, read_ca, rms
    from pocket_warning.features import parse_predicted_cif
    from pocket_warning.selection import nearer_holo_with_band, pick_best_of_five, two_ligand_counts

    out: Dict = {}
    frame_rows = []
    diversity_rows = []
    eligibility = []
    for case in load_cases_csv():
        gene = case["gene"]
        base = ROOT / "data" / "cases" / case["group"]
        definition = load_case(base / (case["case"] + ".json"))
        seq = definition["sequence"]
        mask = evaluate(definition, base)
        core, pocket = mask["core_positions"], mask["pocket_positions"]
        gaps = mask["reference_displacements_A"]
        eligibility.append({"protein": gene, "apo_A": r4(gaps["apo__A"]), "A_B": r4(gaps["A__B"]), "apo_B": r4(gaps["apo__B"]),
                            "margin_apo_A": r4(gaps["apo__A"] - CUTOFF_A), "margin_A_B": r4(gaps["A__B"] - CUTOFF_A),
                            "n_core": len(core), "n_pocket": len(pocket), "eligible": int(mask["eligible"])})
        crystals = {s: read_ca(definition["states"][s]["crystal"], base, seq)[0] for s in STATES}
        refs_A = {s: aligned_pocket(c, crystals["A"], core, pocket) for s, c in crystals.items()}
        own_frame = {s: aligned_pocket(crystals[s], crystals[s], core, pocket) for s in STATES}
        for arm in ARMS:
            for state in STATES:
                job = case[state + "_job"]
                models = []
                contacts = []
                for rank in range(5):
                    path = _model_path(arm, job, rank)
                    coords = read_ca({"path": str(path), "chain": "A", "chain_id_type": "label"}, base, seq)[0]
                    models.append(coords)
                    model_A = aligned_pocket(coords, crystals["A"], core, pocket)
                    a_frame = {s: rms(model_A, refs_A[s]) for s in STATES}
                    direct = {s: rms(aligned_pocket(coords, crystals[s], core, pocket), own_frame[s]) for s in STATES}
                    frame_rows.append({"arm": arm, "protein": gene, "state": state, "rank": rank,
                                       "own_rmsd_A_frame": a_frame[state], "own_rmsd_direct": direct[state],
                                       "abs_delta_own": abs(a_frame[state] - direct[state]),
                                       "rmsd_to_A_direct": direct["A"], "rmsd_to_B_direct": direct["B"],
                                       "rmsd_to_A_A_frame": a_frame["A"], "rmsd_to_B_A_frame": a_frame["B"]})
                    if state in BOUND:
                        contacts.append(parse_predicted_cif(path)["contact_residues"])
                med_crystal = _pairwise_core_median(models, core, pocket)
                med_union = _pairwise_core_median(models, core, sorted(set().union(*contacts))) if contacts else [np.nan] * 5
                for rank in range(5):
                    diversity_rows.append({"arm": arm, "protein": gene, "state": state, "rank": rank,
                                           "core_frame_crystal_pocket_peer_median": med_crystal[rank],
                                           "core_frame_union_pocket_peer_median": med_union[rank]})

    frame = pd.DataFrame(frame_rows)
    frame["wrong_A_frame"] = (frame["own_rmsd_A_frame"] > CUTOFF_A).astype(int)
    frame["wrong_direct"] = (frame["own_rmsd_direct"] > CUTOFF_A).astype(int)
    bound = frame[frame.state.isin(BOUND)]
    nearer_A = np.where(bound["rmsd_to_A_A_frame"] < bound["rmsd_to_B_A_frame"], "A", "B")
    nearer_direct = np.where(bound["rmsd_to_A_direct"] < bound["rmsd_to_B_direct"], "A", "B")
    merged = frame.merge(scores[["arm", "protein", "state", "rank", "own_pocket_rmsd"]], on=["arm", "protein", "state", "rank"])
    out["reference_frame_check"] = {
        "n_models": int(len(frame)),
        "max_abs_delta_own_rmsd_A": r4(frame["abs_delta_own"].max()),
        "mean_abs_delta_own_rmsd_A": r4(frame["abs_delta_own"].mean()),
        "wrong_pocket_label_flips": int((frame["wrong_A_frame"] != frame["wrong_direct"]).sum()),
        "nearer_holo_flips": int((nearer_A != nearer_direct).sum()),
        "max_abs_diff_vs_scores_csv": r4((merged["own_rmsd_A_frame"] - merged["own_pocket_rmsd"]).abs().max()),
    }
    write_csv(frame.round(5), out_dir, "g_reference_frame_check.csv")
    write_csv(pd.DataFrame(eligibility), out_dir, "g_crystal_eligibility_margins.csv")
    out["crystal_eligibility"] = {r["protein"]: {"apo_A": r["apo_A"], "A_B": r["A_B"], "apo_B": r["apo_B"]} for r in eligibility}
    out["crystal_eligibility_summary"] = {
        "min_margin_A": r4(min(min(r["margin_apo_A"], r["margin_A_B"]) for r in eligibility)),
        "proteins_apo_B_below_1p1_A": sorted(r["protein"] for r in eligibility if r["apo_B"] < 1.1),
        "proteins_margin_below_0p2_A": sorted(r["protein"] for r in eligibility if min(r["margin_apo_A"], r["margin_A_B"]) < 0.2),
    }

    # --- cutoff sweep ---
    sweep = cutoff_sweep(scores, (1.5, 2.0, 2.5))
    write_csv(sweep, out_dir, "g_cutoff_sweep.csv")
    near = scores[scores.state.isin(BOUND) & ((scores.own_pocket_rmsd - CUTOFF_A).abs() <= 0.15)]
    out["cutoff_sweep"] = {f"{r.arm}_{r.selector}_{r.cutoff_A}": {"apo": r.apo_accurate_of_15, "bound": r.bound_accurate_of_30} for r in sweep.itertuples()}
    out["bound_draws_within_0p15_of_cutoff"] = {"n": int(len(near)), "inputs": sorted(set(near.job))}

    # --- tie-band sensitivity ---
    ml = oof[["arm", "protein", "state", "rank", "ml_risk"]]
    sb = scores.merge(ml, on=["arm", "protein", "state", "rank"], how="left")
    bands = [1e-6, 0.01, 0.05, 0.1, 0.2]
    tie_rows = []
    for band in bands:
        sb["pref"] = nearer_holo_with_band(sb, band)
        for arm in ARMS:
            a = sb[(sb.arm == arm) & sb.state.isin(BOUND)]
            for name, col, asc in (("rank0_confidence", "confidence_score", False), ("ligand_iptm", "ligand_iptm", False),
                                   ("ml_risk", "ml_risk", True), ("oracle", "own_pocket_rmsd", True)):
                picks = pick_best_of_five(a, col, asc)
                counts = two_ligand_counts(picks, pref_col="pref")
                tie_rows.append({"tie_band_A": band, "arm": arm, "selector": name, **counts,
                                 "n_selected_ties": int((picks["pref"] == "tie").sum())})
    ties = pd.DataFrame(tie_rows)
    write_csv(ties, out_dir, "g_tie_band_sensitivity.csv")
    b_ = scores[scores.state.isin(BOUND)].copy()
    b_["abs_dA_minus_dB"] = (b_["rmsd_to_A"] - b_["rmsd_to_B"]).abs()
    narrow = b_[b_["abs_dA_minus_dB"] < 0.1].sort_values("abs_dA_minus_dB")[["arm", "job", "rank", "rmsd_to_A", "rmsd_to_B", "abs_dA_minus_dB", "nearer_holo"]]
    write_csv(narrow, out_dir, "g_narrow_nearer_holo_margins.csv")
    out["tie_band_sensitivity"] = {f"{r.arm}_{r.selector}_band{r.tie_band_A}": {"both_own": r.both_own, "both_same": r.both_same, "neither": r.neither}
                                   for r in ties.itertuples()}
    out["narrow_nearer_holo_margins_below_0p1_A"] = narrow.round(5).to_dict(orient="records")
    ren = scores[(scores.arm == "scale12") & (scores.job == "REN_B") & (scores["rank"] == 0)].iloc[0]
    out["ren_b_scale12_rank0_margin_A"] = r4(abs(ren.rmsd_to_A - ren.rmsd_to_B))

    # --- core-frame diversity ---
    div = pd.DataFrame(diversity_rows).merge(oof[["arm", "protein", "state", "rank", "peer_pocket_rmsd_median"]],
                                             on=["arm", "protein", "state", "rank"], how="left")
    write_csv(div.round(4), out_dir, "g_core_frame_diversity.csv")
    from scipy import stats
    def _arm_summary(col: str, subset: pd.DataFrame) -> Dict:
        per = subset.groupby(["protein", "arm"])[col].mean().unstack("arm").loc[list(PROTEINS)]
        w = stats.wilcoxon(per["scale12"], per["scale15"])
        return {"mean_scale15": r4(subset.loc[subset.arm == "scale15", col].mean()),
                "mean_scale12": r4(subset.loc[subset.arm == "scale12", col].mean()),
                "relative_increase_pct": r4(100 * (subset.loc[subset.arm == "scale12", col].mean() / subset.loc[subset.arm == "scale15", col].mean() - 1)),
                "proteins_higher_at_scale12": int((per["scale12"] > per["scale15"]).sum()),
                "wilcoxon_per_protein_p": r4(w.pvalue), "n_inputs": int(subset.groupby(["arm", "protein", "state"]).ngroups // 2)}
    out["core_frame_diversity"] = {
        "crystal_pocket_all_90_inputs": _arm_summary("core_frame_crystal_pocket_peer_median", div),
        "crystal_pocket_bound_60_inputs": _arm_summary("core_frame_crystal_pocket_peer_median", div[div.state.isin(BOUND)]),
        "union_pocket_bound_60_inputs": _arm_summary("core_frame_union_pocket_peer_median", div[div.state.isin(BOUND)]),
        "nonpocket_feature_bound_60_inputs": _arm_summary("peer_pocket_rmsd_median", div[div.state.isin(BOUND)]),
    }
    bd = div[div.state.isin(BOUND)].copy()
    bd["inflation_nonpocket_minus_core_union"] = bd["peer_pocket_rmsd_median"] - bd["core_frame_union_pocket_peer_median"]
    infl = bd.groupby(["arm", "protein", "state"])["inflation_nonpocket_minus_core_union"].max().reset_index().sort_values("inflation_nonpocket_minus_core_union", ascending=False)
    out["peer_rmsd_inflation_by_nonpocket_alignment"] = {
        "pearson_r_feature_vs_core_union": r4(np.corrcoef(bd["peer_pocket_rmsd_median"], bd["core_frame_union_pocket_peer_median"])[0, 1]),
        "spearman_rho_feature_vs_core_union": r4(stats.spearmanr(bd["peer_pocket_rmsd_median"], bd["core_frame_union_pocket_peer_median"]).correlation),
        "top5_inputs_max_inflation_A": infl.head(5).round(3).to_dict(orient="records"),
    }
    for job in ("HSP90AA1_B", "AURKA_B", "PYL2_B", "CSNK2A1_A"):
        for arm in ARMS:
            sub = bd[(bd.arm == arm) & (bd.protein + "_" + bd.state == job)]
            out.setdefault("case_study_peer_rmsd", {})[f"{job}_{arm}"] = {
                "nonpocket_feature_range": [r4(sub.peer_pocket_rmsd_median.min()), r4(sub.peer_pocket_rmsd_median.max())],
                "core_frame_union_range": [r4(sub.core_frame_union_pocket_peer_median.min()), r4(sub.core_frame_union_pocket_peer_median.max())],
                "core_frame_crystal_pocket_range": [r4(sub.core_frame_crystal_pocket_peer_median.min()), r4(sub.core_frame_crystal_pocket_peer_median.max())]}
    return out
