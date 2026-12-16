"""Noise floor: how different do two structures look when the ligand did NOT change?

Why this matters
----------------
Two crystal structures are never identical, even of the same protein with the same ligand: coordinate error,
different crystal packing, different refinement choices. That is the test-retest error of our measurement.
A pocket "moved" only if the difference between structures with *different* ligands clearly exceeds this
floor. Every pair of units is therefore labelled by what differs between them:

* ``same_entry_diff_chain``: two copies of the protein in one crystal (one PDB entry), same ligand. The
  tightest noise estimate; biased low, because the copies are often refined with NCS restraints that make
  them artificially similar.
* ``same_ligand_diff_entry``: the same ligand in two different PDB entries. A more honest noise estimate
  (different crystals, different refinement), though still low if both come from the same group/crystal form.
* ``same_scaffold_diff_ligand``: different ligands sharing a Bemis-Murcko scaffold (same core ring system).
  Neither clean noise nor clean signal, so it is kept apart.
* ``diff_scaffold``: chemically different ligands. These are the signal pairs.

The noise floor pools the first two types; each is also reported on its own.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SAME_ENTRY = "same_entry_diff_chain"
SAME_LIGAND = "same_ligand_diff_entry"
SAME_SCAFFOLD = "same_scaffold_diff_ligand"
SIGNAL = "diff_scaffold"
PAIR_TYPES = (SAME_ENTRY, SAME_LIGAND, SAME_SCAFFOLD, SIGNAL)
NOISE_TYPES = (SAME_ENTRY, SAME_LIGAND)
NOISE_POOLED = "noise_pooled"

MIN_NOISE_PAIRS = 3
# A residue is "moved" when the SIGNAL_Q quantile of its between-scaffold displacements exceeds the noise
# floor (q-quantile of noise pairs) by at least MIN_EXCESS Å. Quantiles, unlike a maximum, do not grow with the
# number of pairs, so the rule is safe under pure noise; using the 90th percentile still catches a flip seen in
# only a minority of structures (e.g. DFG-in vs DFG-out); the margin guards against an optimistic floor
# (same-crystal copies and same-lab replicates understate noise).
SIGNAL_Q = 0.90
MIN_EXCESS = 0.5
MIN_SIGNAL_PAIRS = 3
"""Fewer noise values than this cannot define a 95th percentile; fall back to the global (cross-target) floor."""


def scaffold_class(scaffold, comp_id: str) -> str:
    """Scaffold used for pairing. Acyclic ligands (empty scaffold) or ligands without a scaffold (no SMILES)
    have no ring core to share, so each such comp_id is its own class rather than all of them colliding on "".
    """
    if isinstance(scaffold, str) and scaffold:
        return scaffold
    return f"<none:{comp_id}>"


def classify_pairs(units_df: pd.DataFrame) -> pd.DataFrame:
    """Label every unordered pair of units (i < j, row positions in ``units_df``) with its pair type.

    ``units_df`` needs columns ``key, pdb_id, chain, comp_id, scaffold`` (the ``units.csv`` layout), in the
    same row order as the ensemble, so ``i, j`` index the N×N metric matrices directly.
    Returns columns ``i, j, key_i, key_j, pair_type``.
    """
    df = units_df.reset_index(drop=True)
    dup = df.duplicated(["pdb_id", "chain"])
    if dup.any():
        raise ValueError(f"more than one unit per (pdb_id, chain): {df.loc[dup, 'key'].tolist()}")
    scaffold = np.array([scaffold_class(s, c) for s, c in zip(df["scaffold"], df["comp_id"])], dtype=object)
    comp = df["comp_id"].to_numpy(object)
    pdb = df["pdb_id"].to_numpy(object)
    keys = df["key"].to_numpy(object)
    i, j = np.triu_indices(len(df), k=1)
    same_comp = comp[i] == comp[j]
    kind = np.select(
        [same_comp & (pdb[i] == pdb[j]), same_comp, scaffold[i] == scaffold[j]],
        [SAME_ENTRY, SAME_LIGAND, SAME_SCAFFOLD],
        default=SIGNAL,
    )
    return pd.DataFrame({"i": i, "j": j, "key_i": keys[i], "key_j": keys[j], "pair_type": kind})


def _pair_values(values: np.ndarray, pairs: pd.DataFrame, types) -> np.ndarray:
    """Values at the pairs of the given types. ``values`` is (N, N) -> (n_pairs,) or (R, N, N) -> (R, n_pairs).
    NaNs (pairs without a measurement) are kept, so callers decide how to count them."""
    sel = pairs.loc[pairs["pair_type"].isin(types)]
    i, j = sel["i"].to_numpy(int), sel["j"].to_numpy(int)
    return np.asarray(values)[..., i, j]


def noise_values(values: np.ndarray, pairs: pd.DataFrame) -> np.ndarray:
    """Finite pooled-noise values of an (N, N) matrix, or of every residue of an (R, N, N) stack, flattened.

    Concatenate this across targets to build the global floor used by ``moved_residues`` and
    ``signal_to_floor`` when a target has too few noise pairs of its own.
    """
    v = _pair_values(values, pairs, NOISE_TYPES).ravel()
    return v[np.isfinite(v)]


def _summary(v: np.ndarray) -> dict:
    v = v[np.isfinite(v)]
    if not len(v):
        return {"n": 0, "median": np.nan, "p95": np.nan}
    return {"n": int(len(v)), "median": float(np.median(v)), "p95": float(np.quantile(v, 0.95))}


def floor_summary(values: np.ndarray, pairs: pd.DataFrame) -> dict[str, dict]:
    """Distribution of an (N, N) metric (e.g. pocket RMSD) per pair type: ``{type: {n, median, p95}}``.

    Contains every type in ``PAIR_TYPES`` (``n = 0`` and NaN statistics if absent) plus ``"noise_pooled"``
    (the two noise types together). ``n`` counts pairs with a finite value.
    """
    out = {t: _summary(_pair_values(values, pairs, [t])) for t in PAIR_TYPES}
    out[NOISE_POOLED] = _summary(_pair_values(values, pairs, NOISE_TYPES))
    return out


def _quantile(v: np.ndarray, q: float) -> float:
    v = v[np.isfinite(v)]
    return float(np.quantile(v, q)) if len(v) else np.nan


def moved_residues(
    res_pair: np.ndarray,
    pairs: pd.DataFrame,
    q: float = 0.95,
    *,
    residues: list[int] | None = None,
    global_floor: float | None = None,
    fixed_floor: np.ndarray | None = None,
    min_noise_pairs: int = MIN_NOISE_PAIRS,
    signal_q: float = SIGNAL_Q,
    min_excess: float = MIN_EXCESS,
    min_signal_pairs: int = MIN_SIGNAL_PAIRS,
) -> pd.DataFrame:
    """Per residue: is its between-scaffold displacement above its own noise floor?

    ``res_pair`` is the ``(R, N, N)`` output of ``metrics.residue_pair_distance``; ``residues`` labels its
    rows (``Ensemble.residues``; defaults to 0..R-1).

    Columns:
        unp_num
        n_noise, n_signal: finite noise / diff_scaffold values for this residue.
        floor_p95: q-quantile over pooled noise pairs; floor_p95_same_entry / floor_p95_same_ligand per type.
        floor_source: ``"target"``; ``"global"`` when the residue has fewer than ``min_noise_pairs`` noise
            values and ``global_floor`` (a q-quantile of ``noise_values`` pooled across targets) is used;
            ``"none"`` if no floor is available, in which case ``moved`` is undecided (NA); ``"fixed"`` when
            ``fixed_floor`` (one value per residue, e.g. the full ensemble's ``floor_p95``) is finite for the
            residue: it is used as is instead of being re-estimated from ``pairs``. Rarefaction needs this:
            a 10-unit draw rarely holds 3 noise pairs, so a floor re-estimated per draw is mostly undefined.
        signal_max, signal_median: over diff_scaffold pairs.
        frac_signal_above_floor: share of diff_scaffold pairs above the floor. ``signal_max`` grows with the
            number of signal pairs (with many pairs it beats the floor's 95th percentile even under pure
            noise), whereas this fraction should be about ``1 - q`` if nothing moves.
        signal_p90: the ``signal_q`` quantile over diff_scaffold pairs.
        excess: ``signal_p90 - floor_p95`` in Å (the effect size above noise).
        moved: ``excess >= min_excess`` with at least ``min_signal_pairs`` signal pairs (NA when undecidable).
        moved_max_rule: the original ``signal_max > floor_p95`` rule, kept for transparency only. It is
            biased: with many signal pairs it fires even under pure noise.
    """
    res_pair = np.asarray(res_pair, dtype=float)
    if residues is None:
        residues = list(range(res_pair.shape[0]))
    noise = _pair_values(res_pair, pairs, NOISE_TYPES)
    same_entry = _pair_values(res_pair, pairs, [SAME_ENTRY])
    same_ligand = _pair_values(res_pair, pairs, [SAME_LIGAND])
    signal = _pair_values(res_pair, pairs, [SIGNAL])
    if fixed_floor is not None:
        fixed_floor = np.asarray(fixed_floor, dtype=float)
        if fixed_floor.shape != (res_pair.shape[0],):
            raise ValueError(f"fixed_floor has shape {fixed_floor.shape}, expected ({res_pair.shape[0]},)")
    rows = []
    for k, r in enumerate(residues):
        n_noise = int(np.isfinite(noise[k]).sum())
        sig = signal[k][np.isfinite(signal[k])]
        if fixed_floor is not None and np.isfinite(fixed_floor[k]):
            floor, source = float(fixed_floor[k]), "fixed"
        elif n_noise >= min_noise_pairs:
            floor, source = _quantile(noise[k], q), "target"
        elif global_floor is not None and np.isfinite(global_floor):
            floor, source = float(global_floor), "global"
        else:
            floor, source = np.nan, "none"
        decidable = len(sig) >= min_signal_pairs and np.isfinite(floor)
        frac = float(np.mean(sig > floor)) if decidable else np.nan
        sig_q = _quantile(sig, signal_q) if len(sig) else np.nan
        excess = sig_q - floor if decidable else np.nan
        rows.append({
            "unp_num": r,
            "n_noise": n_noise,
            "n_signal": len(sig),
            "floor_p95": floor,
            "floor_p95_same_entry": _quantile(same_entry[k], q),
            "floor_p95_same_ligand": _quantile(same_ligand[k], q),
            "floor_source": source,
            "signal_max": float(sig.max()) if len(sig) else np.nan,
            "signal_median": float(np.median(sig)) if len(sig) else np.nan,
            "signal_p90": sig_q,
            "excess": excess,
            "frac_signal_above_floor": frac,
            "moved": bool(excess >= min_excess) if decidable else pd.NA,
            "moved_max_rule": bool(sig.max() > floor) if decidable else pd.NA,
        })
    out = pd.DataFrame(rows, columns=[
        "unp_num", "n_noise", "n_signal", "floor_p95", "floor_p95_same_entry", "floor_p95_same_ligand",
        "floor_source", "signal_max", "signal_median", "signal_p90", "excess", "frac_signal_above_floor", "moved", "moved_max_rule",
    ])
    out["moved"] = out["moved"].astype("boolean")
    out["moved_max_rule"] = out["moved_max_rule"].astype("boolean")
    return out


def signal_to_floor(
    values: np.ndarray,
    pairs: pd.DataFrame,
    *,
    global_noise_median: float | None = None,
    min_noise_pairs: int = MIN_NOISE_PAIRS,
) -> float:
    """``median(diff_scaffold values) / median(pooled noise values)`` for an (N, N) metric such as pocket RMSD.

    About 1 means different chemotypes change the pocket no more than re-crystallising the same complex does.
    With fewer than ``min_noise_pairs`` finite noise values, ``global_noise_median`` (the median of
    ``noise_values`` pooled across targets) is used instead if given; otherwise, or without any signal pairs,
    the result is NaN.
    """
    noise = noise_values(values, pairs)
    signal = _pair_values(values, pairs, [SIGNAL])
    signal = signal[np.isfinite(signal)]
    if len(noise) >= min_noise_pairs:
        floor = float(np.median(noise))
    elif global_noise_median is not None:
        floor = float(global_noise_median)
    else:
        return np.nan
    if not len(signal):
        return np.nan
    return float(np.median(signal) / floor) if floor > 0 else np.nan


def pooled_quantile(groups: list[np.ndarray], q: float) -> float:
    """``q``-quantile of values pooled across targets, each target (group) carrying the same total weight.

    The global floor of the spec pools noise values across targets. Plain concatenation lets the target with the
    most chain copies dominate (ABL1 with 23 noise pairs vs 1-3 for most others); equal weight per target makes
    the floor a property of "a typical target". Non-finite values are ignored; empty groups contribute nothing.
    Returns NaN if no group has a finite value.
    """
    vals, weights = [], []
    for g in groups:
        g = np.asarray(g, dtype=float).ravel()
        g = g[np.isfinite(g)]
        if len(g):
            vals.append(g)
            weights.append(np.full(len(g), 1.0 / len(g)))
    if not vals:
        return np.nan
    return float(np.quantile(np.concatenate(vals), q, weights=np.concatenate(weights), method="inverted_cdf"))
