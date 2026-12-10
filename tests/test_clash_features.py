"""Tests of combined_study/clash_features.py, the module that turns predicted structures into features.

Four tests:
- the leakage audit: the features must come from the predictions alone. This test reads the
  source text of the feature code. It may import only the standard library and four packages
  (gemmi, numpy, pandas, scipy), and its text must not mention the reference files or the label columns. A text
  scan has limits: it cannot see a file name that is built at run time. The test in
  test_file_access.py covers that case by recording the files the code really opens;
- the warning scores use feature columns only: every model feature is a column of t6, none is a
  label column, and the scores that need no training can be computed from t6 alone;
- a unit test of the Kabsch alignment (the rotation and shift that best superimposes two sets of
  points) and of the van der Waals overlap, on made-up coordinates;
- a parity test: four feature columns of results/tables/t6 equal the values that the upstream
  study computed itself (data/cohort_a/features_bound.csv).

Run with `make test` (after `make all`, because two of the tests read results/tables/).
"""

from __future__ import annotations

import ast
import sys
import unittest

import numpy as np
import pandas as pd

from combined_study.clash_features import compute_steric_metrics, kabsch_transform, rmsd_after_superposition
from combined_study.config import StudyPaths
from combined_study.warning_evaluation import (
    LABEL_COL,
    SCORE_TABLE_COLS,
    TRAINED_SCORES,
    WARNING_METHODS,
    add_training_free_scores,
)

# Packages that clash_features.py may import besides the Python standard library.
ALLOWED_PACKAGES = {"gemmi", "numpy", "pandas", "scipy"}


class TestClashFeatures(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.paths = StudyPaths.resolve()

    def test_zero_leakage_ast_audit(self) -> None:
        """clash_features.py imports only four packages and does not name the reference files or label columns.

        Three checks on the source file. Its import statements are found by parsing the file
        into a syntax tree (AST). (1) Every import must be from the Python standard library or
        from ALLOWED_PACKAGES. In particular the module may not import another module of this
        repository, which could read the labels for it. (2) No import may name a module of the
        upstream studies that compares predictions with crystal structures. (3) The text,
        docstrings and comments included, must not contain the names of the reference folder,
        the label tables or the label columns.

        What this does not catch: a label read through a name that is put together at run time
        ("wrong" + "_pocket"), and files opened by name inside an allowed package.
        test_file_access.py therefore also records which files the code opens when it runs.
        """
        src_path = self.paths.combined_root / "combined_study" / "clash_features.py"
        text = src_path.read_text(encoding="utf-8")
        tree = ast.parse(text)

        # Modules of the two upstream repositories that read crystal structures or labels:
        # their current names in ml-project2-2 (crystal_geometry, score_samples), the earlier
        # name of crystal_geometry (triple), and the two scoring modules of ml-project2.
        forbidden_imports = {"crystal_geometry", "score_samples", "triple", "stage3_rmsd", "stage4_eval"}
        allowed_top_level = set(sys.stdlib_module_names) | ALLOWED_PACKAGES
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                self.assertEqual(node.level, 0, f"relative import in clash_features.py (line {node.lineno})")
                imported = [node.module or ""]
            else:
                continue
            for module in imported:
                self.assertNotIn(module.split(".")[-1], forbidden_imports)
                self.assertTrue(  # assertTrue prints only this message, not the long list of allowed modules
                    module.split(".")[0] in allowed_top_level,
                    f"clash_features.py imports {module!r} (line {node.lineno}); only the standard library "
                    f"and {sorted(ALLOWED_PACKAGES)} are allowed",
                )

        # "structures" is the upstream folder of crystal files; the next nine are tables that
        # hold labels or values computed from the crystals (the two score tables, the case list,
        # three upstream result tables, and the folder and the three summary tables of all 8
        # upstream arms); the last three are label columns. The scan ignores upper/lower case.
        forbidden_tokens = (
            "structures",
            "cases.csv",
            "scores_scale",
            "heldout_risk_scores",
            "features_bound",
            "master_comparison",
            "upstream_summaries",
            "grid_master_table",
            "grid_persistent_misses",
            "top2_pooled_tests",
            "own_pocket_rmsd",
            "wrong_pocket",
            "nearer_holo",
        )
        lowered_lines = text.lower().splitlines()
        for tok in forbidden_tokens:
            hits = [number for number, line in enumerate(lowered_lines, start=1) if tok in line]
            # assertFalse prints only this short message, not the whole source file.
            self.assertFalse(hits, f"Forbidden leakage token {tok!r} found in clash_features.py (line {hits[0] if hits else 0})")

    def test_warning_scores_use_feature_columns_only(self) -> None:
        """Every input of a warning score is a column of t6, and none is a label column.

        The scores are computed in warning_evaluation.py from a table that also holds the
        labels, so the feature code being clean is not enough. (1) Every feature of the trained
        models is a t6 column and is not one of the columns taken from the crystal-based score
        tables. (2) The scores that need no training are computed here from t6 alone, which has
        no label column: if one of them used a label, this would fail with a KeyError. (3) All
        12 scores of t7 are covered by (1) or (2).
        """
        t6 = pd.read_csv(self.paths.tables_dir / "t6_bound300_physics_features.csv")
        # confidence_score and ligand_iptm are in both tables; the other score-table columns are crystal-based.
        crystal_based = set(SCORE_TABLE_COLS[2:]) | {LABEL_COL}
        self.assertEqual(crystal_based & set(t6.columns), set())

        trained_scores = set()
        for score_col, feature_cols, _ in TRAINED_SCORES:
            trained_scores.add(score_col)
            self.assertLessEqual(set(feature_cols), set(t6.columns), f"{score_col} uses a column that is not in t6")
            self.assertEqual(set(feature_cols) & crystal_based, set(), f"{score_col} uses a crystal-based column")

        features_only = t6.copy()
        add_training_free_scores(features_only)
        training_free_scores = set(features_only.columns) - set(t6.columns)
        self.assertEqual(trained_scores | training_free_scores, {method.score_col for method in WARNING_METHODS})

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
