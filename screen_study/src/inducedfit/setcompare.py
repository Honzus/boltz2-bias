"""Two-sample comparison of per-target statistics between two target sets (e.g. literature vs LIT-PCBA).

Small and plain on purpose: with about 10-15 targets per set only rank statistics are used.

* ``cliffs_delta(a, b)``: P(a > b) - P(a < b) over all cross-set pairs, in [-1, 1]; 0 = no tendency.
* ``cliffs_delta_boot(a, b)``: percentile CI of Cliff's delta, resampling targets with replacement within each set.
* ``compare(a, b)``: medians, Mann-Whitney U (two-sided, scipy), Cliff's delta and its bootstrap CI, in one dict.
* ``one_per_family(df)``: keep one row per (set, family), the one with the most units.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu


def _finite(x) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return x[np.isfinite(x)]


def cliffs_delta(a, b) -> float:
    """Cliff's delta of ``a`` vs ``b`` (NaNs dropped); NaN if either side is empty."""
    a, b = _finite(a), _finite(b)
    if not len(a) or not len(b):
        return np.nan
    d = np.sign(a[:, None] - b[None, :])
    return float(d.mean())


def cliffs_delta_boot(a, b, *, n_boot: int = 2000, seed: int = 0, level: float = 0.95) -> tuple[float, float]:
    """Percentile bootstrap CI of Cliff's delta: each draw resamples ``a`` and ``b`` (targets) with replacement."""
    a, b = _finite(a), _finite(b)
    if len(a) < 2 or len(b) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for k in range(n_boot):
        out[k] = cliffs_delta(rng.choice(a, len(a)), rng.choice(b, len(b)))
    lo = (1 - level) / 2 * 100
    return float(np.percentile(out, lo)), float(np.percentile(out, 100 - lo))


def compare(a, b, *, n_boot: int = 2000, seed: int = 0) -> dict:
    """Median of each side, two-sided Mann-Whitney U (U of ``a``), Cliff's delta (a vs b) with a bootstrap CI."""
    fa, fb = _finite(a), _finite(b)
    out = {"n_a": len(fa), "n_b": len(fb),
           "median_a": float(np.median(fa)) if len(fa) else np.nan,
           "median_b": float(np.median(fb)) if len(fb) else np.nan,
           "mw_u": np.nan, "mw_p": np.nan, "cliffs_delta": cliffs_delta(fa, fb),
           "delta_ci_lo": np.nan, "delta_ci_hi": np.nan}
    if len(fa) >= 2 and len(fb) >= 2:
        r = mannwhitneyu(fa, fb, alternative="two-sided")
        out["mw_u"], out["mw_p"] = float(r.statistic), float(r.pvalue)
        out["delta_ci_lo"], out["delta_ci_hi"] = cliffs_delta_boot(fa, fb, n_boot=n_boot, seed=seed)
    return out


def separation(delta_lo: float, delta_hi: float) -> str:
    """Plain verdict from the Cliff's delta CI: 'a higher', 'b higher' or 'no separation' (CI covers 0)."""
    if not (np.isfinite(delta_lo) and np.isfinite(delta_hi)):
        return "undefined"
    if delta_lo > 0:
        return "a higher"
    if delta_hi < 0:
        return "b higher"
    return "no separation"


def one_per_family(df: pd.DataFrame, *, set_col: str = "set", family_col: str = "family_group",
                   size_col: str = "n_units", name_col: str = "target") -> pd.DataFrame:
    """One row per (set, family): the largest by ``size_col``; ties broken by ``name_col`` (alphabetical)."""
    o = df.sort_values([set_col, family_col, size_col, name_col], ascending=[True, True, False, True])
    return o.drop_duplicates([set_col, family_col], keep="first").sort_index()
