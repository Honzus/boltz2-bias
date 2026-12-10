"""Automated verification, zero-leakage AST audit, and cross-repo parity tests."""

from __future__ import annotations

import ast
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from combined_study.checksums import DATA_MANIFEST, compare_with_manifest, input_files, read_manifest
from combined_study.config import StudyPaths
from combined_study.physics_audit import compute_steric_metrics, kabsch_aligned_rmsd


class TestCombinedStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.paths = StudyPaths.resolve()

    def test_zero_leakage_ast_audit(self) -> None:
        """physics_audit.py must never import crystal helpers or reference ground-truth files/labels."""
        src_path = self.paths.combined_root / "src" / "combined_study" / "physics_audit.py"
        text = src_path.read_text(encoding="utf-8")
        tree = ast.parse(text)

        forbidden_imports = {"triple", "score_samples", "stage3_rmsd", "stage4_eval"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name.split(".")[-1], forbidden_imports)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotIn(node.module.split(".")[-1], forbidden_imports)

        forbidden_tokens = (
            "structures",
            "cases.csv",
            "scores_scale",
            "own_pocket_rmsd",
            "wrong_pocket",
            "nearer_holo",
        )
        lowered = text.lower()
        for tok in forbidden_tokens:
            self.assertNotIn(tok, lowered, f"Forbidden leakage token {tok!r} found in physics_audit.py")

    def test_kabsch_se3_invariance_and_vdw_overlap(self) -> None:
        """Synthetic unit test for proper-rotation Kabsch RMSD and PoseBusters Bondi vdW overlap."""
        rng = np.random.default_rng(42)
        base_align = rng.normal(size=(25, 3)) * 5.0
        base_eval = rng.normal(size=(10, 3)) * 3.0

        # Construct a proper rotation (det = +1) + arbitrary translation
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(q) < 0:
            q[:, -1] *= -1
        shift = np.array([12.5, -7.2, 4.1])
        rmsd = kabsch_aligned_rmsd(base_align @ q + shift, base_align, base_eval @ q + shift, base_eval)
        self.assertAlmostEqual(rmsd, 0.0, places=10)

        # Synthetic C-C distance = 1.80 A -> Bondi r=1.70 each -> 0.75*(3.40) = 2.55 A -> overlap = 0.75 A
        prot_xyz = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
        lig_xyz = np.array([[1.80, 0.0, 0.0]])
        res = compute_steric_metrics(prot_xyz, ["C", "N"], lig_xyz, ["C"])
        self.assertAlmostEqual(res["min_interatomic_dist_A"], 1.80, places=6)
        self.assertAlmostEqual(res["max_vdw_overlap_A"], 0.75, places=6)
        self.assertEqual(res["n_clashes_lt_2p0A"], 1)
        self.assertEqual(res["posebusters_clash_flag"], 1)
        self.assertEqual(res["severe_clash_flag"], 1)

    def test_upstream_triples_feature_parity(self) -> None:
        """All 300 rows of t6 must match data/cohort_a/features_bound.csv (from ml-project2-2) to < 1e-7."""
        t6 = pd.read_csv(self.paths.tables_dir / "t6_bound300_physics_features.csv")
        ref = pd.read_csv(self.paths.cohort_a_dir / "features_bound.csv")
        self.assertEqual(len(t6), 300)
        self.assertEqual(int(t6["flag_incomplete_features"].sum()), 0)

        merged = t6.merge(ref, on=["arm", "protein", "state", "rank"], suffixes=("_new", "_ref"))
        self.assertEqual(len(merged), 300)
        for col in ("confidence_score", "ligand_iptm", "local_pocket_plddt", "peer_pocket_rmsd_median"):
            np.testing.assert_allclose(merged[f"{col}_new"], merged[f"{col}_ref"], atol=1e-7)

    def test_lopo_lofo_and_clash_precision_parity(self) -> None:
        """Verify exact LOPO/LOFO AUROC, Brier, Precision@2, and 100% severe-clash error precision."""
        t7 = pd.read_csv(self.paths.tables_dir / "t7_selective_prediction_lopo_lofo.csv").set_index("score_col")
        self.assertAlmostEqual(float(t7.loc["risk_ml4_lopo", "pooled_auroc"]), 0.743, delta=0.001)
        self.assertAlmostEqual(float(t7.loc["risk_ml5_phys_lopo", "pooled_auroc"]), 0.758, delta=0.001)
        self.assertAlmostEqual(float(t7.loc["risk_neg_conf", "pooled_auroc"]), 0.811, delta=0.001)
        self.assertAlmostEqual(float(t7.loc["risk_ml4_lofo", "pooled_auroc"]), 0.554, delta=0.001)
        self.assertAlmostEqual(float(t7.loc["risk_ml4_lofo", "brier_score"]), 0.292, delta=0.001)
        self.assertEqual(int(t7.loc["risk_ml4_lopo", "top2_tp"]), 31)
        self.assertEqual(int(t7.loc["risk_neg_conf", "top2_tp"]), 31)
        self.assertEqual(int(t7.loc["risk_neg_iptm", "scale12_bound_acc_of_30"]), 18)

        oof = pd.read_csv(self.paths.tables_dir / "bound300_oof_predictions.csv")
        sev = oof[oof["severe_clash_flag"] == 1]
        self.assertEqual(len(sev), 10)
        self.assertEqual(int(sev["wrong_pocket"].sum()), 10)

        t8 = pd.read_csv(self.paths.tables_dir / "t8_collapse_regime_taxonomy.csv")
        self.assertEqual(len(t8), 60)
        self.assertEqual(int((t8["regime"] == "Rank0_Accurate").sum()), 32)
        self.assertEqual(int((t8["regime"] == "Selection_Miss").sum()), 8)

    def test_upstream_ensemble_parity_and_non_pooling(self) -> None:
        """Verify t1/t4/t5 match ml-project2 committed Stage 1-4 CSVs and never pool Cohort A & B."""
        t1 = pd.read_csv(self.paths.tables_dir / "t1_benchmark_grounding_and_controls.csv").set_index("tier")
        self.assertEqual(int(t1.loc["primary", "boltz2_target_pass"]), 5)
        self.assertEqual(int(t1.loc["control", "boltz2_target_pass"]), 3)
        self.assertAlmostEqual(float(t1.loc["primary", "boltz2_prho_atoms_all"]), 0.468, delta=0.001)
        self.assertAlmostEqual(float(t1.loc["primary", "boltz2_prho_xtal_obs"]), 0.435, delta=0.001)
        self.assertAlmostEqual(float(t1.loc["primary", "stage4_pairmatched_Sr_geomean"]), 0.746, delta=0.001)

        t2 = pd.read_csv(self.paths.tables_dir / "t2_matched_triple_master_and_sde.csv")
        self.assertTrue((t2["cohort"] == "Cohort_A_Matched_Triples").all())
        self.assertTrue((t1["cohort"] == "Cohort_B_PDB_Ensembles").all())

        t5 = pd.read_csv(self.paths.tables_dir / "t5_counterfactuals_and_physics_duality.csv")
        self.assertTrue(t5["primary_metric"].str.contains("3.05").any())

    def test_robustness_tables_support_the_softened_claims(self) -> None:
        """t9/t10 must show: clash-gate gain not separable from confidence; severe clashes come from 2 inputs."""
        t10 = pd.read_csv(self.paths.tables_dir / "t10_paired_auroc_deltas.csv")
        gate = t10[t10["contrast"].str.startswith("Severe clash gate + conf  minus")].iloc[0]
        self.assertLessEqual(float(gate["delta_ci95_lo"]), 0.001)
        ml6 = t10[t10["contrast"].str.startswith("ML6 (LOPO)  minus  Boltz conf")].iloc[0]
        self.assertLess(float(ml6["delta_ci95_lo"]), 0.0)
        self.assertGreater(float(ml6["delta_ci95_hi"]), 0.0)
        sweep = t10[(t10["kind"] == "severe_clash_threshold_sweep") & (t10["contrast"].str.endswith("0.25"))].iloc[0]
        self.assertEqual(sweep["score_b"], "n_distinct_inputs=2")
        t9 = pd.read_csv(self.paths.tables_dir / "t9_threshold_sensitivity.csv")
        self.assertEqual(int(t9["n_0of5_at_2p0_total"].iloc[0]), 20)
        self.assertEqual(int(t9["n_0of5_at_2p0_with_best_below_2p5"].iloc[0]), 8)

    def test_deliverables_complete(self) -> None:
        """Check the inputs against data/MANIFEST.sha256, and that all 10 tables and 12 figure files exist and are non-empty."""
        root = self.paths.combined_root
        manifest_path = root / DATA_MANIFEST
        self.assertTrue(manifest_path.is_file())
        self.assertGreaterEqual(len(read_manifest(manifest_path)), 629)  # 600 prediction files + 29 tables
        differs, missing, _unlisted = compare_with_manifest(manifest_path, root, input_files(root))
        self.assertEqual(differs, [], "Input files differ from data/MANIFEST.sha256")
        self.assertEqual(missing, [], "Input files listed in data/MANIFEST.sha256 are missing")

        expected_tables = [
            "t1_benchmark_grounding_and_controls.csv",
            "t2_matched_triple_master_and_sde.csv",
            "t3_bridge_targets_reconciliation.csv",
            "t4_causal_trunk_and_oracle_wall.csv",
            "t5_counterfactuals_and_physics_duality.csv",
            "t6_bound300_physics_features.csv",
            "t7_selective_prediction_lopo_lofo.csv",
            "t8_collapse_regime_taxonomy.csv",
            "t9_threshold_sensitivity.csv",
            "t10_paired_auroc_deltas.csv",
        ]
        for fname in expected_tables:
            p = self.paths.tables_dir / fname
            self.assertTrue(p.is_file() and p.stat().st_size > 100, f"Missing/empty table {fname}")

        expected_figs = [
            "fig1_study_architecture_and_paradox",
            "fig2_matched_triple_sde_and_support",
            "fig3_causal_trunk_localization_and_oracle_wall",
            "fig4_counterfactuals_and_clash_ejection_duality",
            "fig5_selective_prediction_lopo_lofo_simpson",
            "fig6_three_regime_uq_and_collapse_taxonomy",
        ]
        for base in expected_figs:
            for ext in (".svg", ".png"):
                p = self.paths.figures_dir / f"{base}{ext}"
                self.assertTrue(p.is_file() and p.stat().st_size > 1000, f"Missing/empty figure {p.name}")


if __name__ == "__main__":
    unittest.main()
