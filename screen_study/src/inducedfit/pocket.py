"""Binding-pocket definition and site-ligand selection.

A *pocket* is the set of protein residues (by UniProt number) that touch the ligand: a residue is in contact
if any of its heavy atoms lies closer than a cutoff (typically 4, 5 or 6 Å) to any ligand heavy atom.

Across an ensemble of structures each unit (one chain + its site ligand) yields its own contact set, and we
combine them in one of two ways:

* ``union``: residues that touch the ligand in *at least one* unit. This is the default because induced fit
  is exactly about residues that come into contact with some ligands but not others.
* ``intersection``: residues that touch the ligand in *every* unit, a conservative "always-pocket" set used
  as a robustness check. A residue that is unobserved (disordered) in some unit cannot touch the ligand
  there, so it drops out of the intersection.

``select_site_ligand`` decides which ligand copy in a chain is "the" site ligand: an entry often contains
second-site binders or ligands from neighbouring molecules in the crystal. After core alignment all units
share one frame, so the site ligand is simply the candidate occupying the space of the reference ligand.

Units are duck-typed: ``define_pocket`` needs ``.chain`` (``ChainAtoms``-like, heavy-atom ``.atoms`` DataFrame
with ``unp_num, x, y, z``) and ``.ligand`` (``Ligand``-like, heavy-atom ``.coords`` array), both in the same
(original crystal) coordinate frame.
"""
from __future__ import annotations

from typing import Literal, Protocol, Sequence

import numpy as np
from scipy.spatial import cKDTree

from inducedfit.align import ChainLike, Transform, apply


class _LigandLike(Protocol):
    coords: np.ndarray


class SiteUnit(Protocol):
    """What ``define_pocket`` needs from a unit: its protein chain and its site ligand."""

    chain: ChainLike
    ligand: _LigandLike


def contact_residues(chain: ChainLike, lig: _LigandLike, cutoff: float, *, strict: bool = True) -> set[int]:
    """UniProt numbers of residues with any heavy atom strictly closer than ``cutoff`` Å to any ligand atom.

    Both inputs must be heavy-atom only and in the same coordinate frame (they come from the same file).

    The boundary is **strict** (``distance < cutoff``), and that is what every published pocket was built with:
    the ``pocket_union_{4,5,6}.json`` of Stage 1 and therefore the Stage 2 labels. ``strict=False`` includes a
    distance of exactly ``cutoff`` (``distance <= cutoff``), the convention of
    ``scripts/check_memory_residues.py``, which lists memory residues from its own distance table. The two differ
    only for an atom pair whose distance rounds to the cutoff in float64, so no measured pocket changes; the
    parameter exists so that a Stage 3 caller can state which boundary it means instead of guessing. Never pass
    ``strict=False`` when reproducing a Stage 1 or Stage 2 number.
    """
    lig_xyz = np.asarray(lig.coords, dtype=float).reshape(-1, 3)
    if len(lig_xyz) == 0 or chain.atoms.empty:
        return set()
    prot_xyz = chain.atoms[["x", "y", "z"]].to_numpy(dtype=float)
    # Nearest ligand atom for every protein atom; atoms beyond the cutoff come back as inf. The bound is widened
    # by one float step for the inclusive boundary, so an atom at exactly the cutoff is not pruned away.
    bound = cutoff if strict else float(np.nextafter(cutoff, np.inf))
    dist, _ = cKDTree(lig_xyz).query(prot_xyz, k=1, distance_upper_bound=bound)
    hit = (dist < cutoff) if strict else (dist <= cutoff)
    return {int(n) for n in chain.atoms["unp_num"].to_numpy()[hit]}


def define_pocket(
    units: Sequence[SiteUnit], cutoff: float, mode: Literal["union", "intersection"] = "union"
) -> list[int]:
    """Combine per-unit contact sets into one pocket (sorted UniProt numbers); see the module docstring."""
    if mode not in ("union", "intersection"):
        raise ValueError(f"mode must be 'union' or 'intersection', got {mode!r}")
    if not units:
        raise ValueError("define_pocket needs at least one unit")
    sets = [contact_residues(u.chain, u.ligand, cutoff) for u in units]
    combined = set.union(*sets) if mode == "union" else set.intersection(*sets)
    return sorted(combined)


def select_site_ligand(
    candidates: Sequence[_LigandLike],
    ref_coords: np.ndarray,
    transform: Transform,
    overlap_dist: float = 2.0,
) -> _LigandLike | None:
    """Pick the candidate ligand that occupies the same space as the reference ligand, after ``transform``.

    ``transform`` is the unit's core-alignment ``(R, t)`` into the reference frame, and ``ref_coords`` are the
    reference ligand's heavy atoms in that frame. A candidate is *in the site* if some of its atoms come within
    ``overlap_dist`` Å of reference atoms, i.e. the two ligands would clash if both were present. Two ligands
    bound at the same time never overlap (atoms in contact are >= ~3 Å apart), so this cannot confuse a
    neighbouring second-site ligand with the site ligand, while a 2 Å margin absorbs frame error.

    Overlap rather than centroid distance, because ligands sharing a site can have distant centroids: in ABL1 a
    type-I inhibitor in the adenine pocket (2HZ4 4ST) sits 6.6 Å, centroid to centroid, from imatinib, which
    reaches deep into the back pocket, yet their atoms overlap to 0.3 Å.

    Among overlapping candidates the one covering the most reference atoms wins (ties: first listed). Returns
    ``None`` if no candidate overlaps, i.e. this chain has no ligand in the site of interest. A candidate with no
    (or non-finite) coordinates is never chosen.
    """
    ref = np.asarray(ref_coords, dtype=float).reshape(-1, 3)
    if not candidates or len(ref) == 0:
        return None
    R, t = transform
    scores = [_overlap(c, R, t, ref, overlap_dist) for c in candidates]
    best = int(np.argmax(scores))
    return candidates[best] if scores[best] > 0 else None


def _overlap(lig: _LigandLike, R: np.ndarray, t: np.ndarray, ref: np.ndarray, overlap_dist: float) -> int:
    """Number of reference atoms within ``overlap_dist`` of the transformed ligand (0 if it has no usable atoms)."""
    xyz = np.asarray(lig.coords, dtype=float).reshape(-1, 3)
    if len(xyz) == 0 or not np.isfinite(xyz).all():
        return 0
    dist, _ = cKDTree(apply(xyz, R, t)).query(ref, k=1, distance_upper_bound=overlap_dist)
    return int(np.sum(dist <= overlap_dist))
