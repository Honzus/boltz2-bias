"""Small statistics helpers shared by the analysis scripts.

Everything here is a thin, documented wrapper around numpy / scipy so that the same test
is computed identically wherever it is used. Inputs are plain sequences of numbers;
outputs are floats or dicts. This module is imported, not run (unit tests: tests/test_stats.py).
Two Wilcoxon wrappers exist on purpose because the two analyses that use them differ in their
zero-difference guard and rounding:

* ``wilcoxon_paired_tol``   : treats |d| <= 1e-12 as zero, rounds outputs to 4 decimals.
* ``wilcoxon_paired_exact`` : treats only d == 0 as zero, returns unrounded p-values.

One call site, ``supplementary/geometry.py``, calls ``scipy.stats.wilcoxon`` directly on purpose:
it needs scipy's default zero handling and rounds the p-value with ``r4``, which neither wrapper does.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy import stats

BOOT_SEED = 0  # one seed for every bootstrap of the repository (the combined study in ../cross_study uses the same)
_TOL = 1e-12


def holm(pvalues: Sequence[float]) -> List[float]:
    """Holm step-down adjusted p-values, in input order.

    Testing m hypotheses at p < 0.05 gives false positives by chance; Holm raises the p-values so that
    the chance of any false positive among the m stays below 0.05. Call it on one family only,
    for example the same metric under 4 contrasts, never on unrelated metrics together.
    """
    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adjusted = np.empty(m)
    running = 0.0
    for i, idx in enumerate(order):
        running = max(running, (m - i) * p[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted.tolist()


def binom_two_sided_p(k: int, n: int) -> float:
    """Exact two-sided binomial test p-value for k successes in n fair-coin trials (1.0 if n == 0).

    Used for sign tests (k = min(wins, losses), n = wins + losses). Unrounded.
    """
    if n == 0:
        return 1.0
    return float(stats.binomtest(k, n, 0.5, alternative="two-sided").pvalue)


def mcnemar_exact(b: int, c: int, ndigits: int | None = 4) -> float:
    """Exact McNemar test on discordant counts b and c; ``ndigits=None`` returns the raw p-value."""
    p = binom_two_sided_p(min(b, c), b + c)
    return p if ndigits is None else round(p, ndigits)


def _wilcoxon(x: np.ndarray, y: np.ndarray):
    """The single scipy call behind both wrappers (Wilcoxon signed-rank, two-sided, zeros dropped)."""
    return stats.wilcoxon(x, y, zero_method="wilcox", alternative="two-sided", method="auto")


def wilcoxon_paired_tol(x, y) -> Dict[str, object]:
    """Paired Wilcoxon signed-rank test (non-parametric test of whether paired values differ in one direction).

    ``x``, ``y``: one value per protein. Differences within 1e-12 of zero count as ties. Rounded to 4 d.p.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    d = x - y
    is_nonzero = np.abs(d) > _TOL
    nz = d[is_nonzero]
    if len(nz) == 0:
        return {
            "n": int(len(d)), "n_nonzero": 0, "p_value": 1.0,
            "n_positive": 0, "n_negative": 0, "mean_diff": 0.0, "median_diff": 0.0,
        }
    # Differences that are only float rounding noise are set to exactly 0 before the test, so scipy
    # treats them like any other tie and the p-value belongs to the pairs counted in n_nonzero.
    res = _wilcoxon(np.where(is_nonzero, d, 0.0), np.zeros_like(d))
    return {
        "n": int(len(d)),
        "n_nonzero": int(len(nz)),
        "p_value": round(float(res.pvalue), 4),
        "n_positive": int((d > _TOL).sum()),
        "n_negative": int((d < -_TOL).sum()),
        "mean_diff": round(float(d.mean()), 4),
        "median_diff": round(float(np.median(d)), 4),
    }


def wilcoxon_paired_exact(x, y) -> Dict[str, object]:
    """Paired Wilcoxon signed-rank test with an exact ``d != 0`` guard; p-value and statistic unrounded."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    d = x - y
    nonzero = d[d != 0]
    if len(nonzero) == 0:
        return {"n": int(len(d)), "n_nonzero": 0, "statistic": float("nan"), "p_value": 1.0}
    res = _wilcoxon(x, y)
    return {
        "n": int(len(d)), "n_nonzero": int(len(nonzero)),
        "statistic": float(res.statistic), "p_value": float(res.pvalue),
        "n_positive": int((d > 0).sum()), "n_negative": int((d < 0).sum()),
        "mean_diff": float(round(float(d.mean()), 4)), "median_diff": float(round(float(np.median(d)), 4)),
    }


def bootstrap_percentile_ci(values, n_boot: int = 5000, seed: int = BOOT_SEED, stat: str = "mean") -> Tuple[float, float]:
    """Percentile 95% bootstrap CI (2.5th, 97.5th) of ``stat`` ("mean" or "median") over resampled ``values``.

    Resamples with replacement ``n_boot`` times from one ``default_rng(seed)``. For a
    protein-clustered CI pass one value per protein. Returns raw floats (callers round).
    """
    arr = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    reducer = {"mean": np.mean, "median": np.median}[stat]
    lo, hi = np.percentile(reducer(arr[idx], axis=1), [2.5, 97.5])
    return float(lo), float(hi)
