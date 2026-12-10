"""Tests that watch which files the code opens while it runs.

The leakage audit in test_clash_features.py reads the source text of clash_features.py. A text
scan cannot see a file name that is put together at run time. The tests here run the code and
record every file it opens, with a Python "audit hook" (`sys.addaudithook`): a function that
Python calls whenever a file is opened from Python code.

Two tests:
- the feature code, run on a copy of a few prediction folders in an otherwise empty directory,
  opens files only inside that directory (so it reads no score table and no label), and gives
  the same numbers as t6;
- the builder of t1 opens no Cohort A input and the builder of t2 opens no Cohort B input, so
  neither table can mix the two cohorts.

What the hook does not see: a file opened by compiled code that bypasses Python's `open`. The
library gemmi reads the .cif files that way. The import allowlist in test_clash_features.py
covers that side: clash_features.py may import nothing that could read other files for it.

Run with `make test` (after `make all`, because the tests read results/tables/).
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, List, Optional

import numpy as np
import pandas as pd

from combined_study.clash_features import extract_bound_physics_features
from combined_study.config import StudyPaths
from combined_study.cross_study_tables import build_t1_benchmark_grounding, build_t2_matched_triple_master
from combined_study.loading import ARMS
from combined_study.warning_evaluation import OOF_PREDICTIONS_CSV

# The list that the audit hook appends to while a `recorded_opens()` block runs; None otherwise.
_opened_now: Optional[List[str]] = None
_hook_installed = False


def _record_open(event: str, args: tuple) -> None:
    """Audit hook: note the path of every file opened by name while recording is switched on."""
    if _opened_now is not None and event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
        _opened_now.append(os.path.realpath(os.fsdecode(args[0])))


@contextmanager
def recorded_opens() -> Iterator[List[str]]:
    """Inside the `with` block, collect the full path of every file that Python code opens."""
    global _opened_now, _hook_installed
    if not _hook_installed:  # an audit hook cannot be removed again, so it is added once and switched
        sys.addaudithook(_record_open)
        _hook_installed = True
    opened: List[str] = []
    _opened_now = opened
    try:
        yield opened
    finally:
        _opened_now = None


def is_inside(path: str, directory: Path) -> bool:
    """True if `path` is `directory` itself or lies somewhere below it."""
    directory_text = os.path.realpath(directory)
    return path == directory_text or path.startswith(directory_text + os.sep)


class TestFileAccess(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.paths = StudyPaths.resolve()

    def test_features_open_only_prediction_files(self) -> None:
        """The feature code opens files only under the predictions directory it is given.

        Two inputs (both arms, 20 samples) are copied to a temporary directory that holds
        nothing else. Every file opened during the feature extraction must lie in that
        directory, or in the Python installation (a library may load a part of itself late).
        The 20 feature rows must also equal the rows of t6 for the same samples.
        """
        jobs = ("EGFR_A", "GRIA2_B")
        python_dirs = {Path(sys.prefix), Path(sys.base_prefix), Path(sys.exec_prefix)}
        with tempfile.TemporaryDirectory() as tmp:
            for arm in ARMS:
                for job in jobs:
                    shutil.copytree(self.paths.cohort_a_predictions_dir / arm / job, Path(tmp) / arm / job)
            with recorded_opens() as opened:
                features = extract_bound_physics_features(Path(tmp), ARMS)
            in_copy = [path for path in opened if is_inside(path, Path(tmp))]
            elsewhere = [
                path for path in opened
                if not is_inside(path, Path(tmp)) and not any(is_inside(path, d) for d in python_dirs)
            ]
        self.assertEqual(elsewhere, [], "the feature code opened files outside the predictions directory")
        # The 20 confidence files are opened from Python; the .cif files are read inside gemmi.
        self.assertEqual(len(in_copy), len(ARMS) * len(jobs) * 5)
        self.assertEqual(len(features), len(ARMS) * len(jobs) * 5)

        t6 = pd.read_csv(self.paths.tables_dir / "t6_bound300_physics_features.csv")
        keys = ["arm", "protein", "state", "rank"]
        merged = features.merge(t6, on=keys, suffixes=("_copy", "_t6"))
        self.assertEqual(len(merged), len(features))
        for column in features.columns:
            if column in keys:
                continue
            if pd.api.types.is_float_dtype(features[column]):
                np.testing.assert_allclose(merged[f"{column}_copy"], merged[f"{column}_t6"], rtol=1e-9, atol=1e-12)
            else:
                self.assertTrue((merged[f"{column}_copy"] == merged[f"{column}_t6"]).all(), column)

    def test_t1_reads_only_cohort_b_and_t2_only_cohort_a(self) -> None:
        """The two cohorts are not pooled: building t1 opens no Cohort A input, building t2 no Cohort B input.

        Both tables are built again into a temporary directory (results/ is not written) while
        the opened files are recorded. t1 must read Cohort B tables only. t2 must read Cohort A
        files only; the per-sample table it is given is itself made from Cohort A alone.
        """
        cohort_a = self.paths.cohort_a_dir
        cohort_b = self.paths.cohort_b_tables_dir.parent
        oof = pd.read_csv(self.paths.tables_dir / OOF_PREDICTIONS_CSV)
        with tempfile.TemporaryDirectory() as tmp:
            scratch_paths = StudyPaths.resolve(out_dir=Path(tmp))
            scratch_paths.tables_dir.mkdir(parents=True)
            with recorded_opens() as opened_for_t1:
                build_t1_benchmark_grounding(scratch_paths)
            with recorded_opens() as opened_for_t2:
                build_t2_matched_triple_master(scratch_paths, oof)

        self.assertEqual([p for p in opened_for_t1 if is_inside(p, cohort_a)], [], "t1 opened a Cohort A file")
        self.assertTrue(any(is_inside(p, cohort_b) for p in opened_for_t1), "t1 opened no Cohort B file")
        self.assertEqual([p for p in opened_for_t2 if is_inside(p, cohort_b)], [], "t2 opened a Cohort B file")
        self.assertTrue(any(is_inside(p, cohort_a) for p in opened_for_t2), "t2 opened no Cohort A file")


if __name__ == "__main__":
    unittest.main()
