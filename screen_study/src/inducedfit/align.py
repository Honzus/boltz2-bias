"""Rigid-body superposition: the single source of RMSD truth for the pipeline.

Why this module exists
----------------------
Crystal structures of the same protein are deposited in arbitrary coordinate frames, so before we can ask
"did this pocket residue move?" we must put all structures into one common frame. We do that with a rigid
superposition (rotation + translation, no stretching), found in closed form by the Kabsch algorithm.

The choice of *which atoms to superpose on* decides what "moved" means:

* ``iterative_core`` superposes on a **stable core**: Cα atoms (one atom per residue, on the backbone) of
  residues that sit still across all structures. The pocket itself is excluded up front, because we want to
  measure pocket motion *relative to* the rest of the protein, not have it pull the fit. Residues that move a
  lot (a loop, a helix, a small hinged subdomain) are then dropped iteratively, so their motion does not
  smear error over the whole protein. Very large domain motions are a known blind spot; see
  ``iterative_core``.
* ``pocket_align`` superposes on the pocket Cα only, which answers the complementary question "how much does
  the pocket change shape locally, ignoring where it sits relative to the rest of the protein?".

Units are duck-typed: anything with ``.key`` (str) and ``.chain`` (a ``ChainAtoms``-like object whose
``.atoms`` DataFrame has columns ``unp_num``, ``atom_name``, ``x``, ``y``, ``z``) works. Residues are always
identified by their UniProt number (``unp_num``), never by author numbering.

``kabsch`` and ``apply`` are the arithmetic, and ``ca_table`` (one unit's Cα indexed by UniProt number) and
``superpose_on`` (fit a set of units on a chosen residue set) are the two building blocks the iterative fit is
made of; a caller that needs its own fit uses them rather than a fourth copy of the same loop. Both were
private until Stage 3 prep and keep their ``_``-prefixed names as aliases.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np
import pandas as pd

MIN_CORE = 20
"""Fewer core residues than this cannot define a trustworthy common frame, so ``iterative_core`` raises."""

COORD_PRECISION = 1e-3
"""mmCIF coordinates carry 3 decimals (Å). Deviations below this are rounding/float noise, so the relative
(mean + k·sd) rule never drops such a residue; otherwise identical structures would erode the core forever."""


class ChainLike(Protocol):
    """The part of ``structure.ChainAtoms`` alignment and pocket code rely on: heavy atoms keyed by UniProt number."""

    atoms: pd.DataFrame


class UnitLike(Protocol):
    """What the alignment functions need from a unit (one protein chain + its site ligand)."""

    key: str
    chain: ChainLike


Transform = tuple[np.ndarray, np.ndarray]
"""``(R, t)``: a 3x3 rotation and a length-3 translation, applied as ``X @ R.T + t``."""


class CoreTooSmallError(ValueError):
    """The stable core has fewer than ``MIN_CORE`` residues, so a core-based frame would be unreliable."""


@dataclass
class CoreResult:
    """Outcome of ``iterative_core``.

    ``transforms[key]`` maps that unit's original coordinates into the reference unit's frame.
    ``history`` lists the core size before each superposition round, so ``history[0]`` is the starting
    candidate set and ``history[-1] == len(core_unp)``. ``deviation[i]`` is the final per-residue
    deviation (Å) of ``core_unp[i]``. ``converged`` is False only if ``max_iter`` rounds ran out while
    residues were still being dropped.

    Diagnostic: for a sound core the deviations sit near the coordinate error (~0.1-0.5 Å). A mean
    deviation approaching 1 Å means the core still mixes rigid bodies that move relative to each other
    (see the limitation in ``iterative_core``), and the frame should not be trusted.
    """

    core_unp: list[int]
    transforms: dict[str, Transform]
    n_iter: int
    history: list[int]
    deviation: list[float]
    converged: bool = True


def kabsch(P: np.ndarray, Q: np.ndarray, w: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, float]:
    """Find the proper rotation ``R`` and translation ``t`` minimising ``|(P @ R.T + t) - Q|``.

    ``P`` and ``Q`` are matching ``(n, 3)`` point sets (row i of P corresponds to row i of Q). Optional
    non-negative per-point weights ``w`` give a weighted least-squares fit; the returned RMSD is then the
    weighted RMSD ``sqrt(sum w d^2 / sum w)``. Without weights it is ``sqrt(mean d^2)`` over the fitted points.

    Reflection correction: the plain SVD solution can be an improper rotation (a mirror image, det = -1),
    which is physically impossible for a molecule. We flip the sign of the last singular direction when
    needed so that ``det(R) = +1`` always, including for planar or near-degenerate inputs.
    """
    P = np.asarray(P, dtype=float)
    Q = np.asarray(Q, dtype=float)
    if P.shape != Q.shape or P.ndim != 2 or P.shape[1] != 3:
        raise ValueError(f"P and Q must both be (n, 3); got {P.shape} and {Q.shape}")
    if P.shape[0] < 3:
        raise ValueError(f"need at least 3 points to fix a rotation, got {P.shape[0]}")
    if not (np.isfinite(P).all() and np.isfinite(Q).all()):
        raise ValueError("P and Q must not contain NaN/inf; select observed atoms before fitting")

    if w is None:
        w = np.ones(P.shape[0])
    else:
        w = np.asarray(w, dtype=float)
        if w.shape != (P.shape[0],) or not np.isfinite(w).all() or (w < 0).any() or w.sum() <= 0:
            raise ValueError("w must be a finite, non-negative (n,) array with a positive sum")
    w = w / w.sum()

    p0 = w @ P
    q0 = w @ Q
    Pc = P - p0
    Qc = Q - q0
    H = (Pc * w[:, None]).T @ Qc  # weighted cross-covariance, 3x3
    U, _, Vt = np.linalg.svd(H)
    d = 1.0 if np.linalg.det(Vt.T @ U.T) >= 0 else -1.0
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    t = q0 - p0 @ R.T

    sq = np.sum((P @ R.T + t - Q) ** 2, axis=1)
    rmsd = float(np.sqrt(w @ sq))
    return R, t, rmsd


def apply(X: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Apply a rigid transform to points ``X`` of shape ``(..., 3)``. NaN coordinates stay NaN."""
    return np.asarray(X, dtype=float) @ R.T + t


def ca_table(unit: UnitLike) -> pd.DataFrame:
    """Cα coordinates of one unit indexed by UniProt number.

    The altloc policy upstream leaves one copy of each atom; if a duplicate still slips through we keep the
    first listed, matching the altloc tie-break rule.
    """
    atoms = unit.chain.atoms
    ca = atoms.loc[atoms["atom_name"] == "CA", ["unp_num", "x", "y", "z"]]
    return ca.drop_duplicates("unp_num").set_index("unp_num")


_ca_table = ca_table
"""Old private name, kept for callers that already import it."""


def iterative_core(
    units: Sequence[UnitLike],
    exclude: set[int],
    ref_idx: int,
    cutoff_sigma: float = 2.0,
    abs_cutoff: float = 2.0,
    max_iter: int = 20,
) -> CoreResult:
    """Find the residues that do not move across the ensemble and superpose every unit on them.

    Start from the Cα of residues observed in *all* units, minus ``exclude`` (the pocket). Each round:

    1. superpose every unit onto the reference unit using the current core;
    2. for each core residue, compute its deviation = RMS over units of the distance between that unit's Cα
       and the mean Cα position (the scatter of that residue across the ensemble);
    3. drop residues whose deviation exceeds ``mean + cutoff_sigma * sd`` (population sd over core residues)
       or ``abs_cutoff`` Å.

    Stop when a round drops nothing; the transforms from that round are fitted on exactly the final core.
    Residues are only ever dropped, never re-admitted, so the loop always terminates. Deviations below
    ``COORD_PRECISION`` are never dropped (they are indistinguishable from zero).

    Known limitation (inherent to fit-then-reject): the first fit is a least-squares compromise over all
    candidates. If a domain making up roughly a third or more of the candidates moves rigidly, that
    compromise spreads the error evenly over both domains, no residue stands out, and the domain is not
    removed. Check ``CoreResult.deviation`` (see ``CoreResult``) to catch this.

    Note that the deviation is measured about the ensemble mean, so with only two units it is *half* the
    Cα distance between them: ``abs_cutoff=2`` then drops a residue only once it moves more than 4 Å.

    Raises ``CoreTooSmallError`` if the core has (or shrinks to) fewer than ``MIN_CORE`` residues, and
    ``ValueError`` if two units share a key (their transforms would collide).
    """
    if not units:
        raise ValueError("iterative_core needs at least one unit")
    _check_unique_keys(units)
    tables = [ca_table(u) for u in units]
    common = set(tables[0].index)
    for tab in tables[1:]:
        common &= set(tab.index)
    core = sorted(common - set(exclude))
    if len(core) < MIN_CORE:
        raise CoreTooSmallError(
            f"only {len(core)} Cα residues observed in all {len(units)} units outside the pocket (< {MIN_CORE})"
        )

    history: list[int] = []
    for n_iter in range(1, max_iter + 1):
        history.append(len(core))
        transforms, Y = superpose_on(units, tables, core, ref_idx)
        dev = _deviation(Y)
        threshold = min(max(dev.mean() + cutoff_sigma * dev.std(), COORD_PRECISION), abs_cutoff)
        keep = dev <= threshold
        if keep.all():
            return CoreResult(core, transforms, n_iter, history, dev.tolist(), converged=True)

        core = [r for r, k in zip(core, keep) if k]
        if len(core) < MIN_CORE:
            raise CoreTooSmallError(
                f"stable core shrank to {len(core)} residues (< {MIN_CORE}); history {history + [len(core)]}"
            )

    # Out of rounds while still dropping: refit on the last core so the transforms match core_unp.
    history.append(len(core))
    transforms, Y = superpose_on(units, tables, core, ref_idx)
    return CoreResult(core, transforms, max_iter, history, _deviation(Y).tolist(), converged=False)


def _check_unique_keys(units: Sequence[UnitLike]) -> None:
    """Transforms are returned keyed by ``unit.key``; a repeated key would silently overwrite a transform."""
    keys = [u.key for u in units]
    dupes = sorted({k for k in keys if keys.count(k) > 1})
    if dupes:
        raise ValueError(f"unit keys must be unique; repeated: {dupes}")


def _deviation(Y: np.ndarray) -> np.ndarray:
    """Per-residue RMS distance to the ensemble-mean position, for superposed coordinates (N, C, 3) -> (C,)."""
    return np.sqrt(np.mean(np.sum((Y - Y.mean(axis=0)) ** 2, axis=2), axis=0))


def superpose_on(
    units: Sequence[UnitLike], tables: list[pd.DataFrame], residues: list[int], ref_idx: int
) -> tuple[dict[str, Transform], np.ndarray]:
    """Fit every unit onto the reference on the given residues' Cα.

    Returns the transforms and the superposed Cα coordinates, shape (n_units, n_residues, 3). ``tables`` are the
    units' :func:`ca_table` frames in the same order, so a caller that already has them does not rebuild them.
    """
    X = np.stack([tab.loc[residues, ["x", "y", "z"]].to_numpy(dtype=float) for tab in tables])
    transforms: dict[str, Transform] = {}
    Y = np.empty_like(X)
    for i, unit in enumerate(units):
        R, t, _ = kabsch(X[i], X[ref_idx])
        transforms[unit.key] = (R, t)
        Y[i] = apply(X[i], R, t)
    return transforms, Y


_superpose_on = superpose_on
"""Old private name, kept for callers that already import it."""


def pocket_align(units: Sequence[UnitLike], pocket: list[int], ref_idx: int) -> dict[str, Transform]:
    """Superpose every unit onto the reference using only pocket Cα atoms.

    Each unit is fitted on the pocket residues whose Cα is observed in *both* that unit and the reference,
    so a disordered pocket residue in one structure only removes itself from that one fit. Raises
    ``ValueError`` if a unit shares fewer than 3 pocket Cα with the reference (no rotation is defined).
    """
    _check_unique_keys(units)
    tables = [ca_table(u) for u in units]
    ref_tab = tables[ref_idx]
    ref_pocket = set(pocket) & set(ref_tab.index)
    out: dict[str, Transform] = {}
    for unit, tab in zip(units, tables):
        shared = sorted(ref_pocket & set(tab.index))
        if len(shared) < 3:
            raise ValueError(f"{unit.key}: only {len(shared)} pocket Cα shared with the reference (< 3)")
        cols = ["x", "y", "z"]
        R, t, _ = kabsch(tab.loc[shared, cols].to_numpy(dtype=float), ref_tab.loc[shared, cols].to_numpy(dtype=float))
        out[unit.key] = (R, t)
    return out
