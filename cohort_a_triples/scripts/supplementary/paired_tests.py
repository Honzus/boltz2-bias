"""(b) Paired protein-level hypothesis tests and multiplicity adjustment.

Test unit is always the protein (N = 15) unless stated otherwise, as the brief requires.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from scipy import stats

from .common import ARMS, PROTEINS, holm, r4, write_csv


def _exact_binomial_two_sided(k: int, n: int) -> float:
    if n == 0:
        return 1.0
    return float(stats.binomtest(k, n, 0.5, alternative="two-sided").pvalue)


def mcnemar_exact(b: int, c: int) -> float:
    """Exact (binomial) McNemar test on discordant pair counts b and c."""
    return _exact_binomial_two_sided(min(b, c), b + c)


def sign_test(wins: int, losses: int) -> float:
    return _exact_binomial_two_sided(min(wins, losses), wins + losses)


def wilcoxon_paired(x, y) -> Dict:
    x, y = np.asarray(x, float), np.asarray(y, float)
    d = x - y
    nonzero = d[d != 0]
    if len(nonzero) == 0:
        return {"n": int(len(d)), "n_nonzero": 0, "statistic": float("nan"), "p_value": 1.0}
    res = stats.wilcoxon(x, y, zero_method="wilcox", alternative="two-sided", method="auto")
    return {"n": int(len(d)), "n_nonzero": int(len(nonzero)), "statistic": float(res.statistic), "p_value": float(res.pvalue),
            "n_positive": int((d > 0).sum()), "n_negative": int((d < 0).sum()), "mean_diff": r4(d.mean()), "median_diff": r4(np.median(d))}


def run(scores: pd.DataFrame, oof: pd.DataFrame, out_dir) -> Dict:
    from pocket_warning.selection import pick_best_of_five
    out: Dict = {}
    rows = []

    # --- 1. Diversity: per-protein mean peer_pocket_rmsd_median (bound rows), scale12 vs scale15 ---
    per = oof.groupby(["protein", "arm"])["peer_pocket_rmsd_median"].mean().unstack("arm").loc[list(PROTEINS)]
    w = wilcoxon_paired(per["scale12"], per["scale15"])
    out["diversity_peer_rmsd_bound"] = {
        "mean_scale15": r4(oof.loc[oof.arm == "scale15", "peer_pocket_rmsd_median"].mean()),
        "mean_scale12": r4(oof.loc[oof.arm == "scale12", "peer_pocket_rmsd_median"].mean()),
        "relative_increase_pct": r4(100 * (oof.loc[oof.arm == "scale12", "peer_pocket_rmsd_median"].mean()
                                           / oof.loc[oof.arm == "scale15", "peer_pocket_rmsd_median"].mean() - 1)),
        "proteins_higher_at_scale12": int((per["scale12"] > per["scale15"]).sum()),
        "inputs_higher_at_scale12": int((oof.groupby(["protein", "state", "arm"])["peer_pocket_rmsd_median"].mean()
                                         .unstack("arm").eval("scale12 > scale15")).sum()),
        "wilcoxon_per_protein_mean": w,
    }
    rows.append({"test": "diversity_peer_rmsd_scale12_vs_scale15", "unit": "protein mean (bound)", "n": 15, "p_value": w["p_value"]})

    # --- 2. Oracle apo accuracy 9/15 vs 11/15: exact McNemar on per-protein discordance ---
    apo = scores[scores.state == "apo"].groupby(["protein", "arm"])["accurate"].max().unstack("arm")
    b = int(((apo["scale12"] == 1) & (apo["scale15"] == 0)).sum())
    c = int(((apo["scale12"] == 0) & (apo["scale15"] == 1)).sum())
    p_mc = mcnemar_exact(b, c)
    out["oracle_apo_mcnemar"] = {"scale15_accurate": int(apo["scale15"].sum()), "scale12_accurate": int(apo["scale12"].sum()),
                                 "discordant_scale12_only": b, "discordant_scale15_only": c, "p_value_exact": p_mc}
    rows.append({"test": "oracle_apo_scale12_vs_scale15", "unit": "protein", "n": 15, "p_value": p_mc})

    # --- 3. Selector comparison at scale12: highest ligand ipTM vs rank 0 on bound accuracy (sign test on inputs) ---
    bound12 = scores[(scores.arm == "scale12") & scores.state.isin(["A", "B"])]
    conf = pick_best_of_five(bound12, "confidence_score", ascending=False).set_index(["protein", "state"])
    iptm = pick_best_of_five(bound12, "ligand_iptm", ascending=False).set_index(["protein", "state"])
    wins = int(((iptm["accurate"] == 1) & (conf["accurate"] == 0)).sum())
    losses = int(((iptm["accurate"] == 0) & (conf["accurate"] == 1)).sum())
    p_sign = sign_test(wins, losses)
    out["iptm_vs_rank0_bound_accuracy_scale12"] = {"iptm_accurate": int(iptm["accurate"].sum()), "rank0_accurate": int(conf["accurate"].sum()),
                                                   "inputs_iptm_only": wins, "inputs_rank0_only": losses, "sign_test_p": p_sign}
    rows.append({"test": "iptm_vs_rank0_bound_accuracy_scale12", "unit": "input (discordant)", "n": wins + losses, "p_value": p_sign})

    # --- 4. Selector comparison at scale12: continuous own RMSD, ipTM vs rank 0 ---
    d_input = (iptm["own_pocket_rmsd"] - conf["own_pocket_rmsd"])
    w_input = wilcoxon_paired(iptm["own_pocket_rmsd"], conf["own_pocket_rmsd"])
    per_prot = pd.DataFrame({"iptm": iptm["own_pocket_rmsd"], "rank0": conf["own_pocket_rmsd"]}).groupby(level="protein").mean()
    w_prot = wilcoxon_paired(per_prot["iptm"], per_prot["rank0"])
    out["iptm_vs_rank0_rmsd_scale12"] = {"median_iptm": r4(iptm["own_pocket_rmsd"].median()), "median_rank0": r4(conf["own_pocket_rmsd"].median()),
                                         "wilcoxon_per_input_n30": w_input, "wilcoxon_per_protein_mean_n15": w_prot}
    rows.append({"test": "iptm_vs_rank0_rmsd_scale12", "unit": "protein mean", "n": 15, "p_value": w_prot["p_value"]})

    # --- 5. Error rate per arm (65/150 vs 68/150): per-protein error-rate Wilcoxon ---
    er = oof.groupby(["protein", "arm"])["wrong_pocket"].mean().unstack("arm").loc[list(PROTEINS)]
    w_er = wilcoxon_paired(er["scale12"], er["scale15"])
    out["bound_error_rate_by_arm"] = {"errors_scale15": int(oof.loc[oof.arm == "scale15", "wrong_pocket"].sum()),
                                      "errors_scale12": int(oof.loc[oof.arm == "scale12", "wrong_pocket"].sum()),
                                      "n_per_arm": 150, "wilcoxon_per_protein": w_er}
    rows.append({"test": "bound_error_rate_scale12_vs_scale15", "unit": "protein", "n": 15, "p_value": w_er["p_value"]})

    # --- 6. Equal-effort warnings: ML vs each baseline ---
    from pocket_warning.selection import flag_top_k
    warn = {}
    for name, col, asc in (("ml_risk", "ml_risk", False), ("confidence_score", "confidence_score", True),
                           ("ligand_iptm", "ligand_iptm", True), ("local_pocket_plddt", "local_pocket_plddt", True)):
        flagged = flag_top_k(oof, col, asc, k=2)
        warn[name] = flagged.set_index(["arm", "protein", "state", "rank"]).index
    errors = oof[oof.wrong_pocket == 1].set_index(["arm", "protein", "state", "rank"]).index
    tests = {}
    block_tp = {}
    for name in warn:
        flagged = oof.set_index(["arm", "protein", "state", "rank"]).index.isin(warn[name])
        block_tp[name] = oof.assign(f=flagged & (oof.wrong_pocket == 1)).groupby(["arm", "protein"])["f"].sum()
    for base in ("confidence_score", "ligand_iptm", "local_pocket_plddt"):
        ml_caught = errors.isin(warn["ml_risk"])
        base_caught = errors.isin(warn[base])
        b_ = int((ml_caught & ~base_caught).sum())
        c_ = int((~ml_caught & base_caught).sum())
        diff = (block_tp["ml_risk"] - block_tp[base])
        tests[f"ml_vs_{base}"] = {
            "tp_ml": int(block_tp["ml_risk"].sum()), "tp_baseline": int(block_tp[base].sum()),
            "mcnemar_errors_caught_only_by_ml": b_, "mcnemar_errors_caught_only_by_baseline": c_,
            "mcnemar_exact_p": mcnemar_exact(b_, c_),
            "blocks_ml_better": int((diff > 0).sum()), "blocks_baseline_better": int((diff < 0).sum()),
            "sign_test_blocks_p": sign_test(int((diff > 0).sum()), int((diff < 0).sum())),
            "wilcoxon_blocks": wilcoxon_paired(block_tp["ml_risk"].values, block_tp[base].values),
        }
        rows.append({"test": f"warnings_ml_vs_{base}", "unit": "error sample (discordant)", "n": b_ + c_, "p_value": tests[f"ml_vs_{base}"]["mcnemar_exact_p"]})
    out["equal_effort_warning_tests"] = tests

    # --- Holm adjustment over the pre-specified benchmark family (tests 1-4) ---
    family = ["diversity_peer_rmsd_scale12_vs_scale15", "oracle_apo_scale12_vs_scale15",
              "iptm_vs_rank0_bound_accuracy_scale12", "iptm_vs_rank0_rmsd_scale12"]
    table = pd.DataFrame(rows)
    fam = table[table.test.isin(family)].copy()
    fam["p_holm"] = holm(fam["p_value"].tolist())
    table = table.merge(fam[["test", "p_holm"]], on="test", how="left")
    table["p_value"] = table["p_value"].map(r4)
    table["p_holm"] = table["p_holm"].map(lambda v: r4(v) if pd.notna(v) else "")
    write_csv(table, out_dir, "b_paired_tests.csv")
    out["holm_family"] = {r["test"]: {"p": r4(r["p_value"]), "p_holm": r["p_holm"]} for _, r in table[table.test.isin(family)].iterrows()}
    return out
