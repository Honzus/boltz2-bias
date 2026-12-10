"""Tests that the committed tables in results/tables/ contain the numbers the report quotes.

Run with `make test` (after `make all`, which writes the tables).
"""

from __future__ import annotations

import unittest

import pandas as pd

from combined_study.config import StudyPaths


class TestResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.paths = StudyPaths.resolve()

    def test_lopo_lofo_and_clash_precision_parity(self) -> None:
        """t7, t8 and the out-of-fold predictions hold the headline numbers of the warning evaluation.

        A "pool" is the 5 samples of one input in one arm (30 inputs x 2 arms = 60 pools).
        t7: AUROC (to within 0.001) and Brier score of the warning scores, under leave-one-protein-out
        (LOPO) and leave-one-superfamily-out (LOFO) cross-validation; how many wrong pockets are
        among the 2 highest-risk of the 10 samples of every protein in every arm (top2_tp); and
        how many of the 30 scale12 inputs are accurate when the sample with the highest
        ligand_iptm is picked.
        Out-of-fold predictions: all 10 samples with a severe clash have a wrong pocket.
        t8: 60 pools, of which 32 are accurate at rank 0 and 8 are selection misses.
        """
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

    def test_cohort_b_numbers_and_cohort_column(self) -> None:
        """t1 and t5 hold the Cohort B numbers the report quotes; the `cohort` column of t1 and t2 names one cohort.

        Reads the committed tables in results/tables/ (not the Cohort B inputs). The `cohort`
        column of t1 says Cohort B in every row and that of t2 says Cohort A in every row. This
        checks the label only: the builders write that text into every row. That the two
        tables are really built from one cohort each is tested in test_file_access.py, which
        records the input files each builder opens.
        """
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

    def test_t9_t10_quoted_numbers(self) -> None:
        """t9 and t10 hold the robustness numbers behind the cautious wording of the report.

        t10: the 95% interval of the AUROC difference "severe-clash gate minus Boltz confidence"
        reaches zero, the interval of "ML6 minus Boltz confidence" contains zero, and the severe
        clashes (overlap >= 0.25 A) come from 2 inputs. t9: 20 of the 60 pools (5 samples of one
        input in one arm) have no sample within 2.0 A of the crystal structure, and in 8 of
        them the best sample is below 2.5 A.
        """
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


if __name__ == "__main__":
    unittest.main()
