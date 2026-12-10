"""Tests of combined_study/clash_features.py, the module that turns predicted structures into features.

Three tests:
- the leakage audit: the feature code must not import the scoring helpers or mention the
  experimental reference files and label columns (checked on the parsed source, its AST);
- a unit test of the superposition (Kabsch) RMSD and the van der Waals overlap on made-up coordinates;
- a parity test: the features in results/tables/t6 equal data/cohort_a/features_bound.csv.

Run with `make test` (after `make all`, because the parity test reads results/tables/).
"""

from __future__ import annotations

import ast
import unittest

import numpy as np
import pandas as pd

from combined_study.clash_features import compute_steric_metrics, kabsch_aligned_rmsd
from combined_study.config import StudyPaths


class TestClashFeatures(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.paths = StudyPaths.resolve()

    def test_zero_leakage_ast_audit(self) -> None:
        """clash_features.py must never import crystal helpers or reference ground-truth files/labels."""
        src_path = self.paths.combined_root / "combined_study" / "clash_features.py"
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
            self.assertNotIn(tok, lowered, f"Forbidden leakage token {tok!r} found in clash_features.py")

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


if __name__ == "__main__":
    unittest.main()
