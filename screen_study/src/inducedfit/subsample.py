"""Rarefaction: compare max-type statistics across targets at a common ensemble size.

Why this is needed
------------------
A statistic such as "the largest displacement seen between any two structures" can only grow when more
structures are added: with 50 structures you simply get more chances to see an extreme pair than with 5.
Comparing such maxima between a well-studied target (many PDB entries) and a sparse one would mostly measure
how many structures each has. Rarefaction (the ecologists' fix for species counts) puts every target on equal
footing: repeatedly draw the same number ``n_sub`` of units without replacement, recompute the statistic on
each draw, and compare the distributions of those draws.

``stat_fn`` receives the sub-table of ``units_df`` for one draw. Its index holds the drawn units' row
positions in ``units_df`` (whatever index ``units_df`` carried), i.e. their rows/columns in the N×N metric
matrices, e.g. ``lambda sub: np.nanmax(rmsd[np.ix_(sub.index, sub.index)])``. It may return a float, or a
dict of named floats to rarefy several statistics on the same draws.
"""
from __future__ import annotations

from typing import Callable, Mapping, Sequence

import numpy as np
import pandas as pd

StatFn = Callable[[pd.DataFrame], "float | Mapping[str, float]"]


def _as_stats(value) -> dict[str, float]:
    if isinstance(value, Mapping):
        return {str(k): float(v) for k, v in value.items()}
    return {"stat": float(value)}


def rarefy(
    stat_fn: StatFn,
    units_df: pd.DataFrame,
    n_sub: int = 10,
    n_draws: int = 200,
    seed: int = 0,
) -> pd.DataFrame:
    """Evaluate ``stat_fn`` on ``n_draws`` random subsets of ``n_sub`` units (without replacement).

    Returns one row per draw: ``draw, n_sub, undersampled`` plus one column per statistic (``stat`` for a
    scalar ``stat_fn``). If the target has at most ``n_sub`` units every draw would be the full set, so a
    single row on all units is returned; ``undersampled`` is True when it has fewer than ``n_sub`` (its
    statistic is then biased low relative to targets that were rarefied, and must be reported as such).
    Draws are reproducible for a given ``seed``.
    """
    units_df = units_df.reset_index(drop=True)  # index = row position, as promised to stat_fn
    n = len(units_df)
    if n_sub < 1 or n_draws < 1:
        raise ValueError("n_sub and n_draws must be >= 1")
    if n <= n_sub:
        return pd.DataFrame([{"draw": 0, "n_sub": n, "undersampled": n < n_sub, **_as_stats(stat_fn(units_df))}])
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(n_draws):
        pick = np.sort(rng.choice(n, size=n_sub, replace=False))
        rows.append({"draw": d, "n_sub": n_sub, "undersampled": False, **_as_stats(stat_fn(units_df.iloc[pick]))})
    return pd.DataFrame(rows)


def rarefaction_curve(
    stat_fn: StatFn,
    units_df: pd.DataFrame,
    ns: Sequence[int] = (2, 4, 6, 8, 10, 15, 20),
    n_draws: int = 200,
    seed: int = 0,
) -> pd.DataFrame:
    """How a statistic grows with ensemble size: ``rarefy`` at each ``n_sub`` in ``ns`` and summarise.

    One row per (n_sub, statistic): ``n_sub, stat, n_draws, mean, median, p05, p95``. Sizes larger than the
    target's number of units are skipped (they would only repeat the full-set value); a curve that is still
    rising at the target's full size means its max statistics are not yet saturated.
    """
    rows = []
    for n_sub in sorted(set(ns)):
        if n_sub > len(units_df):
            continue
        draws = rarefy(stat_fn, units_df, n_sub=n_sub, n_draws=n_draws, seed=seed)
        for stat in draws.columns.difference(["draw", "n_sub", "undersampled"], sort=False):
            v = draws[stat].to_numpy(float)
            v = v[np.isfinite(v)]
            rows.append({
                "n_sub": n_sub,
                "stat": stat,
                "n_draws": len(draws),
                "mean": float(v.mean()) if len(v) else np.nan,
                "median": float(np.median(v)) if len(v) else np.nan,
                "p05": float(np.quantile(v, 0.05)) if len(v) else np.nan,
                "p95": float(np.quantile(v, 0.95)) if len(v) else np.nan,
            })
    return pd.DataFrame(rows, columns=["n_sub", "stat", "n_draws", "mean", "median", "p05", "p95"])
