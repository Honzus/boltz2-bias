"""Alternative noise floors and their uncertainty, computed from a finished ``results/<name>/`` folder.

The pipeline's floor pools every noise pair (same entry / other chain, and same ligand / other entry). Most of those
pairs are chain copies inside one crystal, while signal pairs mostly cross crystals and crystal forms. This module
splits the noise by crystal form (space group, from ``units.csv``) so that a **cross-crystal-form floor** can be
compared like-for-like with cross-crystal-form signal, and gives the entry-cluster bootstrap of S/F used by the
go/no-go rule (entries resampled with replacement; see ``entry_bootstrap_sf``).

Everything works on plain arrays: ``units`` (``units.csv``), ``pairs`` (``pairs.csv``: ``i, j, pair_type``) and the
(N, N) / (R, N, N) metric arrays the pipeline writes.
"""
from __future__ import annotations

import gemmi
import numpy as np
import pandas as pd

from inducedfit import noise

# Pair components (one per pair) used by the expansion analysis.
C_SAME_ENTRY = "same_entry"
C_SAME_LIGAND_SAME_SG = "same_ligand_same_sg"
C_SAME_LIGAND_CROSS_SG = "same_ligand_cross_sg"
C_SAME_LIGAND_SG_UNKNOWN = "same_ligand_sg_unknown"
C_SAME_SCAFFOLD = "same_scaffold"
C_SIGNAL = "signal"
EXCLUDED = "excluded"


def wmedian(v: np.ndarray, w: np.ndarray) -> float:
    """Exact midpoint weighted median (matches ``np.median`` identically under unit weights)."""
    m = w > 0
    if not m.any():
        return np.nan
    v, w = v[m], w[m]
    o = np.argsort(v, kind="mergesort")
    v, w = v[o], w[o]
    c = np.cumsum(w)
    half = 0.5 * c[-1]
    lo = int(np.searchsorted(c, half, side="left"))
    if lo < len(v) - 1 and c[lo] == half:
        hi = int(np.searchsorted(c, half, side="right"))
        return float(0.5 * (v[lo] + v[min(hi, len(v) - 1)]))
    return float(v[min(lo, len(v) - 1)])


def _canon_sg(val: object) -> int | str | None:
    """Canonical space-group identifier: International Tables number when recognised, else stripped string."""
    if val is None or pd.isna(val):
        return None
    s = str(val).strip()
    if not s:
        return None
    sg = gemmi.find_spacegroup_by_name(s)
    return int(sg.number) if sg is not None else s


def same_space_group(units: pd.DataFrame, pairs: pd.DataFrame) -> pd.Series:
    """Per pair: True (same canonical space group), False (different) or NA (unknown for either unit)."""
    canon = [_canon_sg(x) for x in units["space_group"].reset_index(drop=True)]
    i, j = pairs["i"].to_numpy(int), pairs["j"].to_numpy(int)
    vals: list[object] = [
        pd.NA if (canon[a] is None or canon[b] is None) else (canon[a] == canon[b])
        for a, b in zip(i, j)
    ]
    return pd.Series(vals, index=pairs.index, dtype="boolean")


def same_crystal_form(units: pd.DataFrame, pairs: pd.DataFrame, *,
                      cell_rel_tol: float = 0.05, angle_abs_tol: float = 2.0) -> pd.Series:
    """Per pair: same canonical space group AND (when unit-cell columns ``cell_a..cell_gamma`` are present
    and finite) isomorphic unit-cell dimensions within ``cell_rel_tol`` (5%) and ``angle_abs_tol`` (2°)."""
    same_sg = same_space_group(units, pairs)
    length_cols = ("cell_a", "cell_b", "cell_c")
    angle_cols = ("cell_alpha", "cell_beta", "cell_gamma")
    if not all(c in units.columns for c in length_cols + angle_cols):
        return same_sg
    i, j = pairs["i"].to_numpy(int), pairs["j"].to_numpy(int)
    L = units.loc[:, list(length_cols)].to_numpy(float)
    A = units.loc[:, list(angle_cols)].to_numpy(float)
    ok_cell = np.isfinite(L).all(1) & np.isfinite(A).all(1) & (L > 0).all(1)
    both_cell = ok_cell[i] & ok_cell[j]
    # Sort cell lengths for axis-setting invariance when matching equivalent HM settings.
    Ls = np.sort(L, axis=1)
    rel_diff = np.abs(Ls[i] - Ls[j]) / np.maximum(0.5 * (Ls[i] + Ls[j]), 1e-12)
    ang_diff = np.abs(np.sort(A, axis=1)[i] - np.sort(A, axis=1)[j])
    cell_match = (rel_diff <= cell_rel_tol).all(1) & (ang_diff <= angle_abs_tol).all(1)
    out = same_sg.copy()
    check_mask = out.fillna(False).to_numpy(bool) & both_cell
    out_arr = out.to_numpy(dtype=object)
    out_arr[check_mask] = cell_match[check_mask]
    return pd.Series(out_arr, index=pairs.index, dtype="boolean")


def pair_components(units: pd.DataFrame, pairs: pd.DataFrame) -> pd.Series:
    """One component label per pair: the pipeline's pair type, with same-ligand pairs split by crystal form."""
    same_sg = same_space_group(units, pairs)
    t = pairs["pair_type"].to_numpy(object)
    out = np.full(len(pairs), EXCLUDED, dtype=object)
    out[t == noise.SAME_ENTRY] = C_SAME_ENTRY
    out[t == noise.SAME_SCAFFOLD] = C_SAME_SCAFFOLD
    out[t == noise.SIGNAL] = C_SIGNAL
    sl = t == noise.SAME_LIGAND
    unknown = same_sg.isna().to_numpy()
    ss = same_sg.fillna(False).to_numpy(bool)
    out[sl & ~unknown & ss] = C_SAME_LIGAND_SAME_SG
    out[sl & ~unknown & ~ss] = C_SAME_LIGAND_CROSS_SG
    out[sl & unknown] = C_SAME_LIGAND_SG_UNKNOWN
    return pd.Series(out, index=pairs.index, name="component")


def entry_bootstrap_sf(entries: np.ndarray, pi: np.ndarray, pj: np.ndarray, v: np.ndarray,
                       noise_mask: np.ndarray, signal_mask: np.ndarray, *, n_boot: int = 2000,
                       rng: np.random.Generator | None = None, seed: int = 0,
                       fixed_floor: float | None = None,
                       min_noise_pairs: int = noise.MIN_NOISE_PAIRS,
                       clusters: np.ndarray | None = None) -> dict:
    """S/F = median(signal) / median(noise), with a cluster bootstrap (by PDB entry or deposition group).

    ``entries`` is the PDB ID of every unit (row order of ``units.csv``); ``clusters`` optionally specifies
    a coarser clustering (e.g. deposition groups ``target|deposit_date``) and defaults to ``entries``.
    Each draw resamples clusters with replacement. Cross-cluster pairs receive weight ``c[i] * c[j]`` while
    same-cluster pairs receive linear weight ``c[i]`` (matching ``stage2_labels.bootstrap_pair_weights``),
    eliminating quadratic ``c^2`` over-weighting of same-entry chain copies (whose expected weight was >2x).
    """
    rng = rng if rng is not None else np.random.default_rng(seed)
    entries = np.asarray(entries, dtype=object)
    cl = entries if clusters is None else np.asarray(clusters, dtype=object)
    pi, pj, v = np.asarray(pi, int), np.asarray(pj, int), np.asarray(v, float)
    ok = np.isfinite(v)
    nm, sm = np.asarray(noise_mask, bool) & ok, np.asarray(signal_mask, bool) & ok
    uniq = np.unique(cl)
    cl_idx = {e: np.where(cl == e)[0] for e in uniq}
    same_cl = cl[pi] == cl[pj]
    noise_med = float(np.median(v[nm])) if nm.sum() >= min_noise_pairs else np.nan
    sig_med = float(np.median(v[sm])) if sm.any() else np.nan
    floor = fixed_floor if fixed_floor is not None else noise_med
    boot, n_undef = [], 0
    for _ in range(n_boot):
        draw = rng.choice(uniq, size=len(uniq), replace=True)
        c = np.zeros(len(cl))
        for e in draw:
            c[cl_idx[e]] += 1
        w = np.where(same_cl, c[pi], c[pi] * c[pj])
        s = wmedian(v[sm], w[sm])
        if fixed_floor is None:
            f = wmedian(v[nm], w[nm])
            if (w[nm] > 0).sum() < min_noise_pairs:
                f = np.nan
        else:
            f = fixed_floor
        if not np.isfinite(f) or not np.isfinite(s) or f <= 0:
            n_undef += 1
            continue
        boot.append(s / f)
    boot = np.array(boot)
    noise_entries = set(entries[pi[nm]]) | set(entries[pj[nm]])
    return {
        "n_noise_pairs": int(nm.sum()), "n_noise_entries": len(noise_entries), "n_signal_pairs": int(sm.sum()),
        "floor": floor, "signal_median": sig_med,
        "sf": sig_med / floor if np.isfinite(floor) and floor > 0 else np.nan,
        "sf_boot_p025": float(np.percentile(boot, 2.5)) if len(boot) else np.nan,
        "sf_boot_median": float(np.median(boot)) if len(boot) else np.nan,
        "sf_boot_p975": float(np.percentile(boot, 97.5)) if len(boot) else np.nan,
        "frac_boot_below_1p0": float((boot < 1.0).mean()) if len(boot) else np.nan,
        "frac_boot_undefined": n_undef / n_boot if n_boot else np.nan,
        "n_boot_valid": int(len(boot)),
    }


def restrict_pairs(pairs: pd.DataFrame, noise_mask: np.ndarray | None = None,
                   signal_mask: np.ndarray | None = None) -> pd.DataFrame:
    """Copy of ``pairs`` where noise pairs outside ``noise_mask`` and signal pairs outside ``signal_mask`` are
    relabelled ``"excluded"``, so ``noise.moved_residues`` / ``noise.floor_summary`` only see the kept pairs."""
    out = pairs.copy()
    t = out["pair_type"].to_numpy(object).copy()
    if noise_mask is not None:
        t[np.isin(t, noise.NOISE_TYPES) & ~np.asarray(noise_mask, bool)] = EXCLUDED
    if signal_mask is not None:
        t[(t == noise.SIGNAL) & ~np.asarray(signal_mask, bool)] = EXCLUDED
    out["pair_type"] = t
    return out


def moved_counts(res_pair: np.ndarray, pairs: pd.DataFrame, residues: list[int], *,
                 noise_mask: np.ndarray | None = None, signal_mask: np.ndarray | None = None,
                 margins: tuple[float, ...] = (0.5, 1.0)) -> tuple[pd.DataFrame, dict[float, int]]:
    """Per-residue ``noise.moved_residues`` on the kept pairs, plus the number of residues whose excess
    (signal p90 - floor p95) is >= each margin (decidable residues only; the PoC rule's definition,
    ``reports/stage1_report.md``, TL;DR)."""
    per_res = noise.moved_residues(res_pair, restrict_pairs(pairs, noise_mask, signal_mask), residues=residues)
    ex = per_res["excess"].to_numpy(float)
    dec = np.isfinite(ex)
    return per_res, {m: int((ex[dec] >= m).sum()) for m in margins}


def subset_units(idx: np.ndarray, units: pd.DataFrame, *arrays: np.ndarray):
    """Restrict a result to the units ``idx`` (sorted): returns (units, pairs, *arrays) re-indexed 0..n-1.

    Pairs are re-classified with ``noise.classify_pairs`` (pair types depend only on the two units, so this equals
    filtering the original pairs). (N, N) arrays are cut on both axes; (R, N, N) arrays on the last two.
    """
    idx = np.sort(np.asarray(idx, int))
    sub = units.iloc[idx].reset_index(drop=True)
    out = []
    for a in arrays:
        a = np.asarray(a)
        out.append(a[np.ix_(idx, idx)] if a.ndim == 2 else a[:, idx][:, :, idx])
    return (sub, noise.classify_pairs(sub), *out)
