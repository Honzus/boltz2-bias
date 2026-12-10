"""Small helpers shared by several modules: reading input tables and picking one sample. Imported, not run.

Reads   data/cohort_a/scores/scores_scale15.csv and scores_scale12.csv (load_scores)
        data/cohort_b/tables/<name>                                    (cohort_b_table)
Writes  nothing.

Words used below:
- A "sample" (also "draw") is one structure predicted by Boltz-2. Boltz-2 is a generative
  model, so each input is predicted 5 times; `rank` numbers the 5 samples 0..4, where rank 0
  is the one Boltz-2 itself is most confident about.
- An "arm" is one setting of the sampler: `scale15` (step_scale 1.5, the default) or
  `scale12` (step_scale 1.2).
- "Cohort A" and "Cohort B" are the two upstream studies this repository combines; their
  files live in data/cohort_a/ and data/cohort_b/.
"""

from __future__ import annotations

import pandas as pd

from combined_study.config import StudyPaths

# The two sampling arms of Cohort A, in the order their score tables are stacked.
ARMS = ("scale15", "scale12")


def load_scores(paths: StudyPaths) -> pd.DataFrame:
    """Read the Cohort A score tables of both arms and stack them (scale15 rows first).

    One row per predicted sample. The column `arm` says which arm a row belongs to. The other
    columns compare the sample with the experimental (crystal) structures, for example
    `own_pocket_rmsd` (distance in Angstrom from the correct binding pocket) and the label
    `wrong_pocket` (1 if that distance is above 2.0 Angstrom).
    """
    per_arm = [
        pd.read_csv(paths.require(paths.cohort_a_dir / "scores" / f"scores_{arm}.csv", f"scores_{arm}.csv"))
        for arm in ARMS
    ]
    return pd.concat(per_arm, ignore_index=True)


def cohort_b_table(paths: StudyPaths, name: str) -> pd.DataFrame:
    """Read one Cohort B summary table, e.g. cohort_b_table(paths, "stage1_verdicts.csv")."""
    return pd.read_csv(paths.require(paths.cohort_b_tables_dir / name, "Cohort B table"))


def lowest_risk_sample(group: pd.DataFrame, risk_col: str) -> pd.Series:
    """Return the row of `group` with the lowest value in `risk_col`.

    `group` holds the samples of one input. If two samples have the same risk, the one with the
    smaller `rank` wins. kind="mergesort" is a stable sort, so the result never depends on the
    order of the rows that come in.
    """
    return group.sort_values([risk_col, "rank"], ascending=[True, True], kind="mergesort").iloc[0]
