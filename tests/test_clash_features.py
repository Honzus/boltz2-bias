"""Tests of combined_study/clash_features.py, the module that turns predicted structures into features.

Three tests:
- the leakage audit: the features must come from the predictions alone, so the feature code must
  not import the upstream modules that read the experimental (crystal) structures, and its text
  must not mention the reference files or the label columns;
- a unit test of the Kabsch alignment (the rotation and shift that best superimposes two sets of
  points) and of the van der Waals overlap, on made-up coordinates;
- a parity test: four feature columns of results/tables/t6 equal the values that the upstream
  study computed itself (data/cohort_a/features_bound.csv).

Run with `make test` (after `make all`, because the parity test reads results/tables/).
"""

from __future__ import annotations

import ast
import unittest

import numpy as np
import pandas as pd

from combined_study.clash_features import compute_steric_metrics, kabsch_transform, rmsd_after_superposition
from combined_study.config import StudyPaths


class TestClashFeatures(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.paths = StudyPaths.resolve()

    def test_zero_leakage_ast_audit(self) -> None:
        """clash_features.py must not import the scoring modules nor name the reference files or label columns.

        Two checks on the source file. (1) Its import statements, found by parsing the file into
        a syntax tree (AST), must not name a module that compares predictions with crystal
        structures. (2) Its text, docstrings and comments included, must not contain the names
        of the reference folder, the label tables or the label columns.
        """
        src_path = self.paths.combined_root / "combined_study" / "clash_features.py"
        text = src_path.read_text(encoding="utf-8")
        tree = ast.parse(text)

        # Modules of the two upstream repositories that read crystal structures or labels:
        # their current names in ml-project2-2 (crystal_geometry, score_samples), the earlier
        # name of crystal_geometry (triple), and the two scoring modules of ml-project2.
        forbidden_imports = {"crystal_geometry", "score_samples", "triple", "stage3_rmsd", "stage4_eval"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name.split(".")[-1], forbidden_imports)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotIn(node.module.split(".")[-1], forbidden_imports)

        # "structures" is the upstream folder of crystal files, the next two are the label
        # tables, and the last three are label columns. The scan ignores upper/lower case.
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
        """Kabsch alignment undoes a rotation plus shift exactly; a known atom pair gives the expected overlap.

        "SE(3)" in the test name is the set of all rigid motions in 3D (rotation plus shift).
        """
        rng = np.random.default_rng(42)
        base_align = rng.normal(size=(25, 3)) * 5.0
        base_eval = rng.normal(size=(10, 3)) * 3.0

        # Rotate (matrix q with determinant +1, i.e. no mirroring) and shift both point sets.
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(q) < 0:
            q[:, -1] *= -1
        shift = np.array([12.5, -7.2, 4.1])
        # Align on one point set, measure on the other: the moved copy must land on the original.
        superposition = kabsch_transform(base_align @ q + shift, base_align)
        rmsd = rmsd_after_superposition(base_eval @ q + shift, base_eval, superposition)
        self.assertAlmostEqual(rmsd, 0.0, places=10)

        # Two carbon atoms 1.80 A apart. Carbon has a van der Waals radius of 1.70 A, so the
        # allowed distance is 0.75 * (1.70 + 1.70) = 2.55 A and the overlap is 2.55 - 1.80 = 0.75 A.
        prot_xyz = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
        lig_xyz = np.array([[1.80, 0.0, 0.0]])
        res = compute_steric_metrics(prot_xyz, ["C", "N"], lig_xyz, ["C"])
        self.assertAlmostEqual(res["min_interatomic_dist_A"], 1.80, places=6)
        self.assertAlmostEqual(res["max_vdw_overlap_A"], 0.75, places=6)
        self.assertEqual(res["n_clashes_lt_2p0A"], 1)
        self.assertEqual(res["posebusters_clash_flag"], 1)
        self.assertEqual(res["severe_clash_flag"], 1)

    def test_upstream_triples_feature_parity(self) -> None:
        """The four upstream feature columns of t6 equal data/cohort_a/features_bound.csv (from ml-project2-2).

        Checked for all 300 samples, to within 1e-7. Also: no sample has an incomplete feature.
        """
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
