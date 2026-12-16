"""Single source of truth for selection and warning rules used across the benchmark.

Every selector (Boltz confidence, ligand ipTM, held-out ML risk, local pLDDT, crystal
oracle) and the equal-effort warning comparison use the same deterministic rules:

* Candidates are ordered by the score column; exact score ties are broken by the
  **smaller Boltz rank** (``TIE_BREAK_RANK``). This is the rule stated in
  sampling/pocket_warning.md step 5 and it is applied identically to selection and to
  warning flags. No exact ties occur in the 450 predictions of the two main arms (seed 0,
  MSA 256), which ``tests/test_pipeline.py`` verifies.
* The two-ligand preference ``nearer_holo`` is ``"A"`` when the A-crystal distance is
  smaller, ``"B"`` when the B-crystal distance is smaller and ``"tie"`` when the two
  distances differ by at most ``band`` Å. The scorer uses ``band = 1e-6`` (from
  analysis/crystal_geometry.py); ``nearer_holo_with_band`` lets the sensitivity analysis widen it.

Imported by the analysis scripts and by pocket_warning/train_eval.py; it has no command line.
"""
from __future__ import annotations

from typing import Dict, Iterable, Sequence

import numpy as np
import pandas as pd

TIE_BREAK_RANK = "smaller"
DEFAULT_TIE_BAND_A = 1e-6
# Grouping keys: a selector picks one sample per (arm, protein, state); a warning flags the k riskiest of
# the 10 bound samples of one (arm, protein), ligands A and B pooled.
GROUP_SELECTION = ("arm", "protein", "state")
GROUP_WARNING = ("arm", "protein")


def order_by_score(df: pd.DataFrame, col: str, ascending: bool) -> pd.DataFrame:
    """Order rows so the preferred candidate comes first; ties go to the smaller rank."""
    return df.sort_values(by=[col, "rank"], ascending=[ascending, True], kind="mergesort")


def pick_best_of_five(
    df: pd.DataFrame,
    col: str,
    ascending: bool,
    group_cols: Sequence[str] = GROUP_SELECTION,
) -> pd.DataFrame:
    """Select one sample per group (default: arm, protein, state)."""
    picks = [order_by_score(grp, col, ascending).iloc[0] for _, grp in df.groupby(list(group_cols), sort=True)]
    return pd.DataFrame(picks).reset_index(drop=True)


def flag_top_k(
    df: pd.DataFrame,
    col: str,
    ascending: bool,
    k: int = 2,
    group_cols: Sequence[str] = GROUP_WARNING,
) -> pd.DataFrame:
    """Flag the k riskiest rows per group (default: 10 bound models per arm and protein)."""
    parts = [order_by_score(grp, col, ascending).head(k) for _, grp in df.groupby(list(group_cols), sort=True)]
    return pd.concat(parts).reset_index(drop=True)


def nearer_holo(d_a: float, d_b: float, band: float = DEFAULT_TIE_BAND_A) -> str:
    """Return which holo crystal a bound model is nearer to, with an explicit tie band in Å."""
    if abs(d_a - d_b) <= band:
        return "tie"
    return "A" if d_a < d_b else "B"


def nearer_holo_with_band(df: pd.DataFrame, band: float) -> pd.Series:
    """Recompute ``nearer_holo`` for every bound row of a scores-like frame with a given band."""
    out = pd.Series("", index=df.index, dtype=object)
    bound = df["state"].isin(["A", "B"])
    out[bound] = [nearer_holo(a, b, band) for a, b in zip(df.loc[bound, "rmsd_to_A"], df.loc[bound, "rmsd_to_B"])]
    return out


def two_ligand_counts(bound_picks: pd.DataFrame, pref_col: str = "nearer_holo") -> Dict[str, int]:
    """Count proteins whose selected A and B models both favour their own crystal, the same crystal, or neither.

    ``neither`` holds swaps (A nearer B and B nearer A) and any tie (the project rule for "neither").
    """
    both_own = both_same = neither = 0
    for _, grp in bound_picks.groupby("protein"):
        by_state = {row["state"]: row[pref_col] for _, row in grp.iterrows()}
        pa, pb = by_state["A"], by_state["B"]
        if pa == "A" and pb == "B":
            both_own += 1
        elif pa == pb and pa in ("A", "B"):
            both_same += 1
        else:
            neither += 1
    return {"both_own": both_own, "both_same": both_same, "neither": neither}


def exact_tie_report(df: pd.DataFrame, cols: Iterable[str], group_cols: Sequence[str]) -> pd.DataFrame:
    """List groups in which a score column has an exact duplicate value (where the tie rule would matter)."""
    rows = []
    for col in cols:
        for key, grp in df.groupby(list(group_cols), sort=True):
            values = grp[col].to_numpy(dtype=float)
            if len(np.unique(values)) != len(values):
                rows.append({"column": col, **dict(zip(group_cols, key)), "n_rows": len(grp), "n_unique": len(np.unique(values))})
    return pd.DataFrame(rows, columns=["column", *group_cols, "n_rows", "n_unique"])
