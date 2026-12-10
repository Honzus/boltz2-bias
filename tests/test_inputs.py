"""Test that the input data match data/MANIFEST.sha256 and that every table and figure file exists.

Two tests:
- the files under data/ are exactly the files of data/MANIFEST.sha256: none changed, none
  missing, none extra;
- all 11 table files and 12 figure files (6 SVG, 6 PNG) exist and are not empty.

Run with `make test` (after `make all`, which writes the tables and figures).
"""

from __future__ import annotations

import unittest

from combined_study.checksums import DATA_MANIFEST, compare_with_manifest, input_files, read_manifest
from combined_study.config import StudyPaths


class TestInputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.paths = StudyPaths.resolve()

    def test_inputs_match_manifest(self) -> None:
        """The files under data/ are exactly those listed in data/MANIFEST.sha256, with the same content.

        An extra file fails too: the feature step reads every folder under
        data/cohort_a/predictions/, so a file the manifest does not know could change the results.
        """
        root = self.paths.combined_root
        manifest_path = root / DATA_MANIFEST
        self.assertTrue(manifest_path.is_file())
        self.assertGreaterEqual(len(read_manifest(manifest_path)), 629)  # 600 prediction files + 29 tables
        differs, missing, unlisted = compare_with_manifest(manifest_path, root, input_files(root))
        self.assertEqual(differs, [], "Input files differ from data/MANIFEST.sha256")
        self.assertEqual(missing, [], "Input files listed in data/MANIFEST.sha256 are missing")
        self.assertEqual(unlisted, [], "Files under data/ that data/MANIFEST.sha256 does not list")

    def test_all_outputs_exist(self) -> None:
        """All 11 table files and 12 figure files exist and are non-empty.

        The PNG copies are required too, because REPORT.md shows them. They are committed, so
        this holds on a machine without rsvg-convert as long as they have not been deleted.
        """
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
            "bound300_oof_predictions.csv",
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
