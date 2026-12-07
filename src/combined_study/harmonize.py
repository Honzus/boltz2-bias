"""Cross-study harmonization tables linking Cohort A (ml-project2-2) and Cohort B (ml-project2).

Strict protocol separation rule
-------------------------------
Cohort A (15 matched-sequence triples, 450 controlled Boltz-2 draws, C-alpha pocket RMSD,
potentials OFF) and Cohort B (25 PDB ensemble targets / 5,714 units, heavy-atom P2P S/F,
crystal-PCA projections, causal ablations, and 559 synthetic counterfactuals) are NEVER
pooled into a single averaged metric. Every table explicitly tags its cohort and metric.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, wilcoxon

from combined_study.config import BRIDGE_TARGETS, MECHANISTIC_EXEMPLARS, StudyPaths


def build_t1_benchmark_grounding(paths: StudyPaths) -> pd.DataFrame:
    """Table 1: Tier-level PDB noise-floor grounding, Stage 2 intrinsic baseline, Stage 3 & 4 W0."""
    ens = paths.ensemble_root / "reports" / "tables"
    s1 = pd.read_csv(paths.require(ens / "stage1_verdicts.csv"))
    s2 = pd.read_csv(paths.require(ens / "stage2_primary.csv"))
    s3_v = pd.read_csv(paths.require(ens / "stage3_q2_verdicts.csv"))
    s3_t = pd.read_csv(paths.require(ens / "stage3_q2_per_tier.csv"))
    s4_a = pd.read_csv(paths.require(ens / "stage4_audit_per_tier.csv"))

    s3_v_all = s3_v[s3_v["atoms"] == "all"]

    # Fisher exact on pass_ident_matched: primary vs control
    pri_pass = int(s3_v_all[s3_v_all["tier"] == "primary"]["pass_ident_matched"].sum())
    pri_n = int((s3_v_all["tier"] == "primary").sum())
    ctrl_pass = int(s3_v_all[s3_v_all["tier"] == "control"]["pass_ident_matched"].sum())
    ctrl_n = int((s3_v_all["tier"] == "control").sum())
    _, fisher_p = fisher_exact(
        [[pri_pass, pri_n - pri_pass], [ctrl_pass, ctrl_n - ctrl_pass]],
        alternative="greater",
    )

    # Stage 2 confirmatory Flexpert-3D vs B-factors (core frame, primary tier only)
    s2_h1 = s2[(s2["hyp"] == "H1") & (s2["frame"] == "core")].iloc[0]
    s2_h2 = s2[(s2["hyp"] == "H2") & (s2["frame"] == "core")].iloc[0]

    tier_map = {
        "primary": "clear pass",
        "secondary": "pass, flagged",
        "control": "not above floor",
    }

    rows: List[Dict[str, object]] = []
    for tier, s1_class in tier_map.items():
        sub1 = s1[s1["final_class"] == s1_class]
        sub3 = s3_v_all[s3_v_all["tier"] == tier]

        prho_all = s3_t[(s3_t["atoms"] == "all") & (s3_t["tier"] == tier) & (s3_t["kind"] == "level") & (s3_t["metric"] == "prho") & (s3_t["score"] == "pred")].iloc[0]
        prho_obs = s3_t[(s3_t["atoms"] == "xtal_observed") & (s3_t["tier"] == tier) & (s3_t["kind"] == "level") & (s3_t["metric"] == "prho") & (s3_t["score"] == "pred")].iloc[0]
        prho_diff_all = s3_t[(s3_t["atoms"] == "all") & (s3_t["tier"] == tier) & (s3_t["kind"] == "difference") & (s3_t["metric"] == "prho") & (s3_t["score"] == "pred") & (s3_t["reference"] == "plddt")].iloc[0]
        prho_diff_obs = s3_t[(s3_t["atoms"] == "xtal_observed") & (s3_t["tier"] == tier) & (s3_t["kind"] == "difference") & (s3_t["metric"] == "prho") & (s3_t["score"] == "pred") & (s3_t["reference"] == "plddt")].iloc[0]

        sr_any = s4_a[(s4_a["tier"] == tier) & (s4_a["arm"] == "S_matched") & (s4_a["kind"] == "Sr") & (s4_a["sg"] == "any")].iloc[0]
        sr_sg = s4_a[(s4_a["tier"] == tier) & (s4_a["arm"] == "S_matched") & (s4_a["kind"] == "Sr") & (s4_a["sg"] == "same_sg")].iloc[0]
        fr_any = s4_a[(s4_a["tier"] == tier) & (s4_a["arm"] == "F_ident") & (s4_a["kind"] == "Fr") & (s4_a["sg"] == "any")].iloc[0]

        rows.append({
            "cohort": "Cohort_B_PDB_Ensembles",
            "tier": tier,
            "n_targets": int(len(sub1)),
            "n_units": int(sub1["n_units"].sum()),
            "n_pdb_entries": int(sub1["n_entries"].sum()),
            "xtal_sf_median": round(float(sub1["sf"].median()), 3),
            "xtal_same_form_pass": int((sub1["same_form_rule"] == "pass").sum()),
            "stage2_flexpert3d_rho": round(float(s2_h1["mean_exact"]), 3) if tier == "primary" else np.nan,
            "stage2_flexpert_minus_bfac": round(float(s2_h2["mean_exact"]), 3) if tier == "primary" else np.nan,
            "boltz2_target_pass": int(sub3["pass_ident_matched"].sum()),
            "boltz2_target_pass_rate": round(float(sub3["pass_ident_matched"].mean()), 3),
            "fisher_primary_vs_control_p": round(float(fisher_p), 4) if tier in ("primary", "control") else np.nan,
            "boltz2_prho_atoms_all": round(float(prho_all["mean"]), 3),
            "boltz2_prho_atoms_all_p": round(float(prho_all["p"]), 4),
            "boltz2_prho_minus_plddt_all": round(float(prho_diff_all["mean"]), 3),
            "boltz2_prho_minus_plddt_all_p": round(float(prho_diff_all["p"]), 4),
            "boltz2_prho_xtal_obs": round(float(prho_obs["mean"]), 3),
            "boltz2_prho_minus_plddt_obs": round(float(prho_diff_obs["mean"]), 3),
            "boltz2_prho_minus_plddt_obs_p": round(float(prho_diff_obs["p"]), 4),
            "stage4_pairmatched_Sr_geomean": round(float(sr_any["ratio_geomean"]), 3),
            "stage4_pairmatched_Sr_same_sg": round(float(sr_sg["ratio_geomean"]), 3),
            "stage4_pairmatched_Fr_geomean": round(float(fr_any["ratio_geomean"]), 3),
            "stage4_Sr_compressed_p": round(float(sr_any["p_below_1"]), 4),
        })

    out = pd.DataFrame(rows)
    out.to_csv(paths.tables_dir / "t1_benchmark_grounding_and_controls.csv", index=False)
    return out


def build_t2_matched_triple_master(
    paths: StudyPaths,
    oof_df: pd.DataFrame,
) -> pd.DataFrame:
    """Table 2: Cohort A master selector/oracle comparison augmented with SDE spread & clash parity."""
    master = pd.read_csv(paths.require(paths.triples_root / "results/benchmark/master_comparison_table.csv"))
    s15 = pd.read_csv(paths.require(paths.triples_root / "scores_scale15.csv"))
    s12 = pd.read_csv(paths.require(paths.triples_root / "scores_scale12.csv"))
    all_scores = pd.concat([s15, s12], ignore_index=True)

    # Compute per-arm intra-ensemble pocket diversity (mean peer_pocket_rmsd_median across 15 proteins)
    prot_spread = oof_df.groupby(["arm", "protein"])["peer_pocket_rmsd_median"].mean().unstack(0)
    w_stat, w_p = wilcoxon(prot_spread["scale12"], prot_spread["scale15"])
    mean_spread = {
        "scale15": round(float(prot_spread["scale15"].mean()), 3),
        "scale12": round(float(prot_spread["scale12"].mean()), 3),
    }
    spread_higher_count = int((prot_spread["scale12"] > prot_spread["scale15"]).sum())

    # Arm-level raw error rates & PoseBusters clash counts across all 150 bound draws per arm
    arm_meta: Dict[str, Dict[str, object]] = {}
    for arm in ("scale15", "scale12"):
        sub = oof_df[oof_df["arm"] == arm]
        sub_all = all_scores[(all_scores["arm"] == arm) & (all_scores["state"].isin(["A", "B"]))]
        n_0of5 = 0
        n_sel_miss = 0
        for _, grp in sub_all.groupby(["protein", "state"]):
            g = grp.sort_values("rank")
            n_acc = int((g["wrong_pocket"] == 0).sum())
            if n_acc == 0:
                n_0of5 += 1
            elif int(g.iloc[0]["wrong_pocket"]) == 1:
                n_sel_miss += 1
        arm_meta[arm] = {
            "arm_mean_peer_pocket_rmsd_A": mean_spread[arm],
            "arm_spread_wilcoxon_p_12vs15": round(float(w_p), 4),
            "arm_proteins_higher_spread_12vs15": f"{spread_higher_count}/15",
            "arm_raw_bound_error_pct": round(100.0 * float(sub["wrong_pocket"].mean()), 1),
            "arm_posebusters_clashes_of_150": int(sub["posebusters_clash_flag"].sum()),
            "arm_severe_clashes_of_150": int(sub["severe_clash_flag"].sum()),
            "arm_bound_0of5_sampling_misses": n_0of5,
            "arm_bound_selection_misses_vs_r0": n_sel_miss,
        }

    out = master.copy()
    out.insert(0, "cohort", "Cohort_A_Matched_Triples")
    for col in next(iter(arm_meta.values())).keys():
        out[col] = out["setting"].map(lambda a: arm_meta[str(a)][col])

    out.to_csv(paths.tables_dir / "t2_matched_triple_master_and_sde.csv", index=False)
    return out


def build_t3_bridge_targets(
    paths: StudyPaths,
    oof_df: pd.DataFrame,
) -> pd.DataFrame:
    """Table 3: Reconciliation of the 4 shared bridge targets + 5 Cohort B mechanistic exemplars."""
    ens = paths.ensemble_root / "reports" / "tables"
    s1 = pd.read_csv(paths.require(ens / "stage1_verdicts.csv")).set_index("target")
    s3_v = pd.read_csv(paths.require(ens / "stage3_q2_verdicts.csv"))
    s3_v = s3_v[s3_v["atoms"] == "all"].set_index("target")
    s3_r = pd.read_csv(paths.require(ens / "stage3_q2_per_residue.csv"))
    s3_r = s3_r[(s3_r["atoms"] == "all") & (s3_r["variant"] == "ident_matched")].set_index("target")
    s4_pca = pd.read_csv(paths.require(ens / "stage4_subspace_pca.csv"))
    s4_pca = s4_pca[s4_pca["atom_kind"] == "ca"].set_index("target")
    s4_cal = pd.read_csv(paths.require(ens / "stage4_calibration_targets.csv")).set_index("target")
    s4_2b = pd.read_csv(paths.require(ens / "stage4_phase2b_q1.csv")).set_index("target")
    s4_dec = pd.read_csv(paths.require(ens / "stage4_phase3_decoys.csv")).set_index("target")

    # Cohort A summaries per protein
    s15 = pd.read_csv(paths.require(paths.triples_root / "scores_scale15.csv"))
    s12 = pd.read_csv(paths.require(paths.triples_root / "scores_scale12.csv"))
    cases = pd.read_csv(paths.require(paths.triples_root / "cases.csv")).set_index("case")

    def _cohort_a_summary(prot: str) -> Dict[str, object]:
        c = cases.loc[prot]
        res: Dict[str, object] = {
            "cohortA_A_vs_B_xtal_A": round(float(c["A_B_A"]), 2),
        }
        for arm_name, sdf in (("s15", s15), ("s12", s12)):
            sub = sdf[sdf["protein"] == prot]
            for st in ("apo", "A", "B"):
                g = sub[sub["state"] == st].sort_values("rank")
                res[f"cohortA_{arm_name}_{st}_r0_A"] = round(float(g.iloc[0]["own_pocket_rmsd"]), 2)
                res[f"cohortA_{arm_name}_{st}_best_A"] = round(float(g["own_pocket_rmsd"].min()), 2)
            ga = sub[sub["state"] == "A"].sort_values("rank").iloc[0]["nearer_holo"]
            gb = sub[sub["state"] == "B"].sort_values("rank").iloc[0]["nearer_holo"]
            res[f"cohortA_{arm_name}_r0_pref"] = f"{ga}/{gb}"
        sub_oof = oof_df[oof_df["protein"] == prot]
        res["cohortA_max_vdw_overlap_A"] = round(float(sub_oof["max_vdw_overlap_A"].max()), 3)
        res["cohortA_mean_peer_rmsd_s12_A"] = round(float(sub_oof[sub_oof["arm"] == "scale12"]["peer_pocket_rmsd_median"].mean()), 3)
        return res

    rows: List[Dict[str, object]] = []
    # First: 4 shared bridge targets
    bridge_notes = {
        "GRIA2": "Consistent across cohorts: tracks crystal PC1, lowest decoy/cognate pocket-shift ratio of the 6 decoy targets (0.28x), and passes A/B switching in both step scales. The msa_d16 var_PC1 gain (0.66->1.00) is exploratory and within upstream run-to-run drift (stage4_failure_report.md s9).",
        "MAPK14": "Clears the Stage 3 target verdict (prho=0.279, |r(PC1)|=0.711, var_PC1=1.34) yet rank 0 lands on B for both ligands on the matched triple; the A pocket is sampled (0.66 A) in 2/5 scale15 draws and not selected. Single input; descriptive.",
        "EGFR": "apo and B crystals are 0.53 A apart, so B accuracy is also apo-likeness; the shifted A state (3.73 A) is 0/5 at both step scales. Secondary tier in Cohort B (crystal-form confound).",
        "HSP90AA1": "Control tier in Stage 1 because same-ligand lid switching across crystal forms inflates the floor (2 residues >1 A); on the 3.35 A matched triple all 10 B draws sit on the A pocket with no steric clash (pLDDT 97.6, ipTM 0.995). One input.",
    }
    for prot_a, prot_b in BRIDGE_TARGETS:
        r1 = s1.loc[prot_b]
        r3v = s3_v.loc[prot_b]
        r3r = s3_r.loc[prot_b]
        row: Dict[str, object] = {
            "role": "Shared_Bridge_Target",
            "cohortA_protein": prot_a,
            "cohortB_target": prot_b,
            "cohortB_tier": str(r3v["tier"]),
            "cohortB_n_units": int(r1["n_units"]),
            "cohortB_xtal_sf": round(float(r1["sf"]), 2),
            "cohortB_boltz_pass": bool(r3v["pass_ident_matched"]),
            "cohortB_prho_pred": round(float(r3r["prho_pred"]), 3),
            "cohortB_abs_r_pc1": round(float(s4_pca.loc[prot_b, "abs_pearson_pc1"]), 3) if prot_b in s4_pca.index else np.nan,
            "cohortB_var_ratio_pc1": round(float(s4_pca.loc[prot_b, "var_ratio_pc1"]), 3) if prot_b in s4_pca.index else np.nan,
            "cohortB_spread_skill": round(float(s4_cal.loc[prot_b, "spread_skill_ratio"]), 3) if prot_b in s4_cal.index else np.nan,
            "cohortB_holo_self_floor_A": round(float(s4_2b.loc[prot_b, "holo_self_floor"]), 3) if prot_b in s4_2b.index else np.nan,
            "cohortB_decoy_ratio": round(float(s4_dec.loc[prot_b, "ratio_decoy_to_cognate_ah"]), 3) if prot_b in s4_dec.index else np.nan,
        }
        row.update(_cohort_a_summary(prot_a))
        row["reconciliation_note"] = bridge_notes[prot_a]
        rows.append(row)

    # Second: 5 mechanistic & specificity exemplars from Cohort B
    exemplar_notes = {
        "BACE1": "Pose accurate (|r(PC1)|=0.91-0.96) with amplitude shrinkage Sr<=0.49 across MSA depths, recycles 1-10 and a k=15 oracle; decoy shift 2.12x. One target, seed 0; H-Prior was falsified upstream on this target, so the shrinkage is a stable observation, not a localized mechanism.",
        "INHA": "+NAD raises pose success 3/24->12/24 and lowers steric ejection 7/10->2/10 while backbone var_PC1 stays ~0.01x. Upstream pre-registered test H-Ctx-1 was NOT confirmed (misplacement criterion missed); exploratory.",
        "PKM2": "Rigid negative control: 0 Boltz-2 false positives, stays null under d64/d16 multi-MSA (e3rd=0.03 A), large off-axis variance at msa_empty (141.5x). Note: after the upstream 2026-12-06 rerun PKM2 has 1 crystal residue moved >=1 A, not 0.",
        "TP53": "Rigid negative control: 0 crystal moved residues, 0 Boltz-2 false positives, 0/18 bioisostere null-edit violations.",
        "PPARG": "Stochastic-instability false alarm: holo_self_floor=3.05 A (the only target of 11 above a 2.0 A cut-off chosen on the same panel), dPkt->xtal=-5.89 A, 0/15 null-edit violations against a 9.10 A self-noise ceiling.",
    }
    for prot_b in MECHANISTIC_EXEMPLARS:
        r1 = s1.loc[prot_b]
        r3v = s3_v.loc[prot_b]
        r3r = s3_r.loc[prot_b]
        row = {
            "role": "CohortB_Mechanistic_or_Control_Exemplar",
            "cohortA_protein": "N/A",
            "cohortB_target": prot_b,
            "cohortB_tier": str(r3v["tier"]),
            "cohortB_n_units": int(r1["n_units"]),
            "cohortB_xtal_sf": round(float(r1["sf"]), 2),
            "cohortB_boltz_pass": bool(r3v["pass_ident_matched"]),
            "cohortB_prho_pred": round(float(r3r["prho_pred"]), 3) if pd.notna(r3r["prho_pred"]) else np.nan,
            "cohortB_abs_r_pc1": round(float(s4_pca.loc[prot_b, "abs_pearson_pc1"]), 3) if prot_b in s4_pca.index else np.nan,
            "cohortB_var_ratio_pc1": round(float(s4_pca.loc[prot_b, "var_ratio_pc1"]), 3) if prot_b in s4_pca.index else np.nan,
            "cohortB_spread_skill": round(float(s4_cal.loc[prot_b, "spread_skill_ratio"]), 3) if prot_b in s4_cal.index else np.nan,
            "cohortB_holo_self_floor_A": round(float(s4_2b.loc[prot_b, "holo_self_floor"]), 3) if prot_b in s4_2b.index else np.nan,
            "cohortB_decoy_ratio": round(float(s4_dec.loc[prot_b, "ratio_decoy_to_cognate_ah"]), 3) if prot_b in s4_dec.index else np.nan,
            "reconciliation_note": exemplar_notes[prot_b],
        }
        rows.append(row)

    out = pd.DataFrame(rows)
    out.to_csv(paths.tables_dir / "t3_bridge_targets_reconciliation.csv", index=False)
    return out


def build_t4_causal_localization(
    paths: StudyPaths,
    t2_df: pd.DataFrame,
) -> pd.DataFrame:
    """Table 4: Architectural localization across Reverse-SDE sampler and Pairformer trunk levers."""
    ens = paths.ensemble_root / "reports" / "tables"
    p2 = pd.read_csv(paths.require(ens / "stage4_phase2_arms.csv"))
    p2b = pd.read_csv(paths.require(ens / "stage4_phase2b_q1.csv"))
    m2 = pd.read_csv(paths.require(ens / "stage4_mitigation_m2_selection.csv"))
    m3 = pd.read_csv(paths.require(ens / "stage4_mitigation_m3_multimsa.csv"))

    rows: List[Dict[str, object]] = []

    # 1. Reverse-SDE drift scaling (Cohort A)
    r15 = t2_df[(t2_df["setting"] == "scale15") & (t2_df["selector"].str.contains("rank 0"))].iloc[0]
    r12 = t2_df[(t2_df["setting"] == "scale12") & (t2_df["selector"].str.contains("rank 0"))].iloc[0]
    r12_iptm = t2_df[(t2_df["setting"] == "scale12") & (t2_df["selector"].str.contains("ligand ipTM"))].iloc[0]
    rows.append({
        "architectural_component": "Reverse-SDE Sampler",
        "intervention": "step_scale 1.5 -> 1.2 (k=5)",
        "cohort": "Cohort_A (15 triples)",
        "target_scope": "All 15 moving targets",
        "baseline_metric": f"spread={r15['arm_mean_peer_pocket_rmsd_A']} A; rank0={r15['bound_accurate_of_30']}/30; clashes={r15['arm_posebusters_clashes_of_150']}/150",
        "intervened_metric": f"spread={r12['arm_mean_peer_pocket_rmsd_A']} A (+38%, p={r12['arm_spread_wilcoxon_p_12vs15']}); ipTM={r12_iptm['bound_accurate_of_30']}/30 (med {r12_iptm['bound_median_rmsd_A']} A); clashes={r12['arm_posebusters_clashes_of_150']}/150",
        "oracle_ceiling": "20/30 bound, 5/15 both_own, 9/30 persistent 0/5 misses",
        "ml_verdict": "Spread increases (12/15 proteins; Holm-adjusted p=0.10 upstream); accuracy unchanged; 0/5 inputs persist. Single seed.",
    })

    # 2. Unconditional Holo-Prior Bias & Entropy Quenching (Cohort B Phase 2B)
    pri_2b = p2b[p2b["tier"] == "primary"]
    n_close = int((pri_2b["apo_ensemble_to_xtal_pc1_z"] < 0.30).sum())
    quench_ratios = pri_2b["apo_self_floor"] / pri_2b["holo_self_floor"]
    rows.append({
        "architectural_component": "Prior / Conditioning",
        "intervention": "Matched-MSA Apo (k=15-30) vs Holo (k=5)",
        "cohort": "Cohort_B (Phase 2B)",
        "target_scope": "8 primaries (+3 controls)",
        "baseline_metric": f"{n_close}/8 primaries have apo PC1 centroid within 0.09-0.29 SD of crystal holo mean",
        "intervened_metric": f"Ligand quenches spread up to {quench_ratios.max():.1f}x (DOT1L 6.4x, GRIA2 3.5x, ABL1 2.1x); PPARG holo worsens pocket by -5.88 A",
        "oracle_ceiling": "EXPLORATORY: upstream H-Init-1 NOT confirmed; the SD figures are 1-D crystal PC1 only (MK14 is 2.96 A away yet 0.17 SD)",
        "ml_verdict": "Apo and holo ensembles overlap on PC1 for 6/8 primaries; spread ratio apo/holo ranges 0.94-6.4x across the 8 (INHA reversed). Hypothesis, not a localized mechanism.",
    })

    # 3. Biological Context Restoration (Phase 2A)
    for tgt, ctx_label in (("INHA", "+NAD"), ("IDH1", "+NDP+homodimer"), ("AKR1B1", "+NDP")):
        base = p2[(p2["ablation"] == "ablation_2a_context") & (p2["arm"] == "monomer_matched") & (p2["target"] == tgt)].iloc[0]
        ctx = p2[(p2["ablation"] == "ablation_2a_context") & (p2["arm"] == "context_restored") & (p2["target"] == tgt)].iloc[0]
        rows.append({
            "architectural_component": "Trunk Context Input",
            "intervention": f"Restore native {ctx_label}",
            "cohort": "Cohort_B (Phase 2A)",
            "target_scope": tgt,
            "baseline_metric": f"pose={100*base['pose_success_rate']:.1f}%, mispl={100*base['frac_misplaced_4A']:.1f}%, Sr={base['Sr_matched']:.2f}, var_PC1={base['var_ratio_pc1']:.2f}",
            "intervened_metric": f"pose={100*ctx['pose_success_rate']:.1f}%, mispl={100*ctx['frac_misplaced_4A']:.1f}%, Sr={ctx['Sr_matched']:.2f}, var_PC1={ctx['var_ratio_pc1']:.2f}, |r|={ctx['abs_pearson_pc1']:.2f}",
            "oracle_ceiling": "INHA k=5 oracle stays Sr=0.36, var_PC1=0.01" if tgt == "INHA" else "Single target, seed 0, n=24 units",
            "ml_verdict": "EXPLORATORY (H-Ctx-1 NOT confirmed upstream): pose 3/24->12/24 on INHA while var_PC1 stays ~0.01" if tgt == "INHA" else ("EXPLORATORY (H-Ctx-1 NOT confirmed): misplacement 21/24->12/24 after symmetry-matching fix" if tgt == "IDH1" else "Control target: small pose gain, no change in Sr"),
        })

    # 4. MSA Subsampling (Phase 2C) & Multi-MSA Pooling vs Centroid vs Oracle (Phase 4 M3)
    for tgt in ("BACE1", "GRIA2", "DOT1L", "PKM2"):
        f_row = p2[(p2["ablation"] == "ablation_2c_msa") & (p2["arm"] == "msa_full") & (p2["target"] == tgt)].iloc[0]
        d16_row = p2[(p2["ablation"] == "ablation_2c_msa") & (p2["arm"] == "msa_d16") & (p2["target"] == tgt)].iloc[0]
        emp_row = p2[(p2["ablation"] == "ablation_2c_msa") & (p2["arm"] == "msa_empty") & (p2["target"] == tgt)].iloc[0]
        pool_iptm = m3[(m3["target"] == tgt) & (m3["strategy"] == "pool_best_iptm_k15")].iloc[0]
        pool_cent = m3[(m3["target"] == tgt) & (m3["strategy"] == "pool_centroid_k15")].iloc[0]
        pool_ora = m3[(m3["target"] == tgt) & (m3["strategy"] == "pool_oracle_k15")].iloc[0]
        verdicts = {
            "BACE1": "H-Prior FALSIFIED upstream on this target: Sr flat (0.44-0.50) from full MSA to empty MSA and k=15 oracle",
            "GRIA2": "EXPLORATORY: d16 / multi-MSA pool raises var_PC1 0.66->1.00 and |r| 0.69->0.91, but the effect is within upstream run-to-run drift (holo_k5 vs msa_full Sr 0.75 vs 0.61)",
            "DOT1L": "Multi-MSA best_iptm raises spread/skill (0.58->1.05); d16 alone drifts off-axis",
            "PKM2": "Rigid control stays null under d64/d16 (e3rd=0.03 A); msa_empty produces large off-axis variance (141.5x)",
        }
        rows.append({
            "architectural_component": "Trunk Evolutionary Prior (MSA)",
            "intervention": "MSA full -> d16 -> empty + pool(full+d64+d16, k=15)",
            "cohort": "Cohort_B (Phase 2C / M3)",
            "target_scope": tgt,
            "baseline_metric": f"full: Sr={f_row['Sr_matched']:.2f}, |r|={f_row['abs_pearson_pc1']:.2f}, var={f_row['var_ratio_pc1']:.2f}, s/s={f_row['spread_skill_ratio']:.2f}",
            "intervened_metric": f"d16: Sr={d16_row['Sr_matched']:.2f}, var={d16_row['var_ratio_pc1']:.2f}; empty: var={emp_row['var_ratio_pc1']:.2f}; pool_iptm: Sr={pool_iptm['Sr_matched']:.2f}, var={pool_iptm['var_ratio_pc1']:.2f}, s/s={pool_iptm['spread_skill_ratio']:.2f}; centroid Sr={pool_cent['Sr_matched']:.2f}",
            "oracle_ceiling": f"pool_oracle_k15: Sr={pool_ora['Sr_matched']:.2f}, var_PC1={pool_ora['var_ratio_pc1']:.2f}, med_err={pool_ora['med_pocket_err']:.2f} A",
            "ml_verdict": verdicts[tgt],
        })

    # 5. Inference Mechanics: Potentials & Recycling (Phase 2D) + L2 Centroid Proof (M2)
    b_on3 = p2[(p2["ablation"] == "ablation_2d_inference") & (p2["arm"] == "pot_on_r3") & (p2["target"] == "BACE1")].iloc[0]
    b_off3 = p2[(p2["ablation"] == "ablation_2d_inference") & (p2["arm"] == "pot_off_r3") & (p2["target"] == "BACE1")].iloc[0]
    b_r1 = p2[(p2["ablation"] == "ablation_2d_inference") & (p2["arm"] == "pot_on_r1") & (p2["target"] == "BACE1")].iloc[0]
    b_r10 = p2[(p2["ablation"] == "ablation_2d_inference") & (p2["arm"] == "pot_on_r10") & (p2["target"] == "BACE1")].iloc[0]
    rows.append({
        "architectural_component": "Trunk Recycling & Steering Potentials",
        "intervention": "pot_on vs pot_off; recycles 1 -> 3 -> 10",
        "cohort": "Cohort_B (Phase 2D)",
        "target_scope": "BACE1 (+MAPK1, DOT1L, PPARG, PKM2)",
        "baseline_metric": f"pot_on_r3: Sr={b_on3['Sr_matched']:.2f}, s/s={b_on3['spread_skill_ratio']:.2f}, PIT_out={b_on3['pit_outside_frac']:.2f}",
        "intervened_metric": f"pot_off_r3: Sr={b_off3['Sr_matched']:.2f}; r1: Sr={b_r1['Sr_matched']:.2f}; r10: Sr={b_r10['Sr_matched']:.2f}, s/s={b_r10['spread_skill_ratio']:.2f}",
        "oracle_ceiling": "Protocol bridge: pot_off changes BACE1 Sr by +0.04 (one target); H-Inf-1 triggered on PPARG (var_ratio_total -33%)",
        "ml_verdict": "Potentials and recycle count do not change BACE1 shrinkage; consistent with, but not proof of, a weight-level origin",
    })

    # 6. L2 Coordinate Averaging (Centroid Regression-to-the-Mean)
    abl_r0 = m2[(m2["target"] == "ABL1") & (m2["strategy"] == "rank0")].iloc[0]
    abl_c = m2[(m2["target"] == "ABL1") & (m2["strategy"] == "centroid")].iloc[0]
    abl_o = m2[(m2["target"] == "ABL1") & (m2["strategy"] == "oracle_best_k5")].iloc[0]
    rows.append({
        "architectural_component": "Loss Geometry (L2 Denoising)",
        "intervention": "Coordinate centroid averaging vs best_iptm vs oracle (k=5)",
        "cohort": "Cohort_B (Phase 4 M2)",
        "target_scope": "ABL1 (+BACE1, MK14, GRIA2)",
        "baseline_metric": f"ABL1 rank0: med_err={abl_r0['med_pocket_err']:.2f} A, Sr={abl_r0['Sr_matched']:.2f}, |r|={abl_r0['abs_pearson_pc1']:.2f}",
        "intervened_metric": f"ABL1 centroid: med_err={abl_c['med_pocket_err']:.2f} A (better point err!), Sr={abl_c['Sr_matched']:.2f} (worse shrinkage!)",
        "oracle_ceiling": f"ABL1 oracle_k5: med_err={abl_o['med_pocket_err']:.2f} A, Sr={abl_o['Sr_matched']:.2f}, |r|={abl_o['abs_pearson_pc1']:.2f}",
        "ml_verdict": "Coordinate averaging lowers point error and lowers Sr, as expected arithmetically for any mean of samples; it does not by itself identify the training loss as the cause",
    })

    out = pd.DataFrame(rows)
    out.to_csv(paths.tables_dir / "t4_causal_trunk_and_oracle_wall.csv", index=False)
    return out


def build_t5_counterfactuals_and_physics(
    paths: StudyPaths,
    oof_df: pd.DataFrame,
) -> pd.DataFrame:
    """Table 5: Synthetic counterfactuals (559 complexes) + Clash-vs-Ejection Physics Duality."""
    ens = paths.ensemble_root / "reports" / "tables"
    push = pd.read_csv(paths.require(ens / "stage4_phase3_push.csv"))
    null = pd.read_csv(paths.require(ens / "stage4_phase3_null.csv"))
    dec = pd.read_csv(paths.require(ens / "stage4_phase3_decoys.csv"))
    gate = pd.read_csv(paths.require(ens / "stage4_mitigation_m1_gate_sweep.csv"))
    stab = pd.read_csv(paths.require(ens / "stage4_mitigation_m1_stability.csv"))

    rows: List[Dict[str, object]] = []

    # Suite 3A steric push
    for tgt, grp in push.groupby("target", sort=True):
        rows.append({
            "suite": "Suite_3A_Steric_Push (potentials ON)",
            "cohort": "Cohort_B",
            "target_or_scope": str(tgt),
            "n_cases": int(len(grp)),
            "primary_metric": f"med_rho={grp['spearman_step_vs_pocket'].median():.3f}; med_step5_dPkt={grp['d_pocket_step5'].median():.2f} A",
            "secondary_metric": f"ejected(>4A)={int(grp['ejected'].sum())}/{len(grp)} ({100*grp['ejected'].mean():.0f}%); pass(1.5x floor)={int(grp['sensitive_pass'].sum())}/{len(grp)}",
            "ml_interpretation": "Monotonic step-vs-pocket response, damped amplitude; with potentials ON the ligand is displaced >4 A in a fraction of ladders (n per target is 6-10)",
        })

    # Suite 3B bioisostere null edits
    tot_edits = int(null["n_edits"].sum())
    tot_viol = int(null["n_violations"].sum())
    pparg_null = null[null["target"] == "PPARG"].iloc[0]
    rows.append({
        "suite": "Suite_3B_Bioisostere_Null_Edits",
        "cohort": "Cohort_B",
        "target_or_scope": "All 7 targets (incl. PPARG)",
        "n_cases": tot_edits,
        "primary_metric": f"violations={tot_viol}/{tot_edits} ({100*tot_viol/tot_edits:.1f}%); TP53=0/18, PKM2=2/18",
        "secondary_metric": f"PPARG: {int(pparg_null['n_violations'])}/{int(pparg_null['n_edits'])} violations (dPkt={pparg_null['med_d_pocket']:.2f} A vs floor p95={pparg_null['med_f_sample_p95']:.2f} A)",
        "ml_interpretation": "Low violation rate overall; PPARG shows 0/15 against its own 9.10 A self-noise ceiling, consistent with stochastic instability rather than chemical oversensitivity",
    })

    # Suite 3C cross-target decoys (per target)
    for _, r in dec.iterrows():
        rows.append({
            "suite": "Suite_3C_CrossTarget_Decoys",
            "cohort": "Cohort_B",
            "target_or_scope": str(r["target"]),
            "n_cases": int(r["n_decoys"]),
            "primary_metric": f"ipTM_AUROC={r['auroc_iptm_cognate_vs_decoy']:.3f}; med_decoy_ipTM={r['med_decoy_iptm']:.3f}",
            "secondary_metric": f"decoy/cognate_dPkt={r['ratio_decoy_to_cognate_ah']:.2f}x ({r['decoy_apo_holo']:.2f} vs {r['cognate_apo_holo']:.2f} A)",
            "ml_interpretation": "Lowest decoy/cognate shift ratio (n=10 decoys)" if r["target"] == "GRIA2" else "ipTM separates decoys (n=10) while the pocket shift for decoys is comparable to cognates",
        })

    # Phase 4 M1a calibrated ipTM gate & M1b stability gate
    p4 = gate[gate["scope"] == "primary_4"].set_index("threshold")
    pparg_s = stab[stab["target"] == "PPARG"].iloc[0]
    rows.append({
        "suite": "Phase4_M1a_ipTM_Decoy_Gate",
        "cohort": "Cohort_B",
        "target_or_scope": "primary_4 (BACE1, DOT1L, MAPK1, GRIA2)",
        "n_cases": 136,
        "primary_metric": f"tau=0.80: decoy_rej={100*p4.loc[0.80,'decoy_rejection']:.0f}% (ratio={p4.loc[0.80,'gated_ratio_mean']:.2f}x) -> tau=0.98: decoy_rej={100*p4.loc[0.98,'decoy_rejection']:.0f}% (ratio={p4.loc[0.98,'gated_ratio_mean']:.3f}x)",
        "secondary_metric": f"tau=0.98 cognate_retention={100*p4.loc[0.98,'cognate_retention']:.1f}%; balanced_acc={100*p4.loc[0.98,'balanced_accuracy']:.1f}%",
        "ml_interpretation": "IN-SAMPLE: tau=0.98 selected from this sweep on the same 136 complexes it is scored on; no held-out targets were run upstream",
    })
    rows.append({
        "suite": "Phase4_M1b_SelfFloor_Stability_Gate",
        "cohort": "Cohort_B",
        "target_or_scope": "All 11 panel targets (threshold > 2.0 A)",
        "n_cases": len(stab),
        "primary_metric": f"PPARG holo_self_floor={pparg_s['holo_self_floor']:.2f} A (dPkt->xtal={pparg_s['med_delta_toward_xtal']:.2f} A)",
        "secondary_metric": "1 of 11 targets flagged (PPARG); 10 others at 0.16-1.13 A; threshold chosen on this same panel, one positive, no held-out set",
        "ml_interpretation": "Self-consistency flags the one unstable target in the panel; precision/recall are not estimable from n=1",
    })

    # Cohort A Physics Clash Audit (potentials OFF counterpart to Suite 3A potentials ON)
    pb_df = oof_df[oof_df["posebusters_clash_flag"] == 1]
    sev_df = oof_df[oof_df["severe_clash_flag"] == 1]
    grin = oof_df[(oof_df["protein"] == "GRIN1") & (oof_df["state"] == "B")]
    rows.append({
        "suite": "CohortA_PoseBusters_Clash_Audit (potentials OFF)",
        "cohort": "Cohort_A",
        "target_or_scope": "All 300 bound draws (highlight: GRIN1_B, CDK2_A)",
        "n_cases": 300,
        "primary_metric": f"PB clashes={len(pb_df)}/300 ({int(pb_df['wrong_pocket'].sum())}/{len(pb_df)} = {100*pb_df['wrong_pocket'].mean():.1f}% errors); severe(>=0.25A)={len(sev_df)} ({int(sev_df['wrong_pocket'].sum())}/{len(sev_df)} = {100*sev_df['wrong_pocket'].mean():.1f}% errors)",
        "secondary_metric": f"GRIN1_B: 10/10 PB clashes (min dist {grin['min_interatomic_dist_A'].min():.2f} A, max ov {grin['max_vdw_overlap_A'].max():.2f} A) at ipTM={grin['ligand_iptm'].min():.3f}-{grin['ligand_iptm'].max():.3f}",
        "ml_interpretation": "Severe overlaps (>=0.25 A) occur in 2 inputs (GRIN1_B: 9 draws, CDK2_A: 1 draw); threshold chosen in-sample; all are pocket errors",
    })

    out = pd.DataFrame(rows)
    out.to_csv(paths.tables_dir / "t5_counterfactuals_and_physics_duality.csv", index=False)
    return out
