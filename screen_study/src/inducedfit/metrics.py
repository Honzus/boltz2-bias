"""Shape-change metrics on an ensemble of superposed binding pockets.

What this module measures
-------------------------
After ``align.py`` has put every unit (one protein chain + its site ligand) into a common frame, we ask how
much the pocket differs between units. Three complementary views:

* **Pairwise pocket RMSD** (``pairwise_rmsd``): one number per pair of units, the root-mean-square distance
  between matching pocket atoms. Computed on Cα only (backbone shape), side-chain atoms only, or all atoms.
* **Per-residue displacement** (``residue_pair_distance``, ``per_residue_displacement``): which residues
  move, and how far.
* **Side-chain rotamers** (``chi1``, ``chi1_stats``): the χ1 torsion angle says which way a side chain points.
  A side chain that swings from one rotamer to another is a discrete conformational change that RMSD can
  blur, and angles need *circular* statistics (10° and 350° are only 20° apart, and their mean is 0°, not 180°).

Everything works on an ``Ensemble``: a dense ``(N units, K atoms, 3)`` coordinate array, NaN where an atom is
not modelled in a unit. Atoms are identified by ``(UniProt residue number, atom name)``, so structures with
different author numbering compare correctly.

Symmetric atom naming
---------------------
Some side chains contain pairs of chemically equivalent atoms (the two ring edges of PHE/TYR, the two
carboxylate oxygens of ASP/GLU, ...). Which one is called ``OD1`` vs ``OD2`` is arbitrary in a crystal
structure, so a pure renaming can masquerade as a 2 Å "movement". ``canonicalise_symmetric`` relabels such
pairs consistently before any RMSD is computed. Call it on the ensemble you pass to the RMSD/displacement
functions; ``chi1`` gives the same answer on the canonicalised or the deposited ensemble (see ``chi1``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Protocol, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from inducedfit.align import Transform, apply, kabsch

BACKBONE_ATOMS = frozenset({"N", "CA", "C", "O", "OXT"})
"""Main-chain atoms. ``OXT`` (C-terminal oxygen) is backbone too, so it never counts as side chain."""

MIN_COMMON_ATOMS = 3
"""An RMSD over fewer than 3 shared atoms (or a superposition on fewer than 3 Cα) is not meaningful."""

SYMMETRIC_PAIRS: dict[str, tuple[tuple[str, str], ...]] = {
    "PHE": (("CD1", "CD2"), ("CE1", "CE2")),
    "TYR": (("CD1", "CD2"), ("CE1", "CE2")),
    "PTR": (("CD1", "CD2"), ("CE1", "CE2")),  # phosphotyrosine (kinase activation loops): same ring as TYR
    "ASP": (("OD1", "OD2"),),
    "GLU": (("OE1", "OE2"),),
    "ARG": (("NH1", "NH2"),),
}
"""True C2-symmetric atom-name pairs whose labels can be exchanged by a proper 180° rotation without changing
chemistry. All pairs of one residue are swapped together, since an aromatic ring flip moves both edges at once.
Prochiral VAL (CG1/CG2) and LEU (CD1/CD2) are intentionally excluded here: swapping them by proximity performs an
unphysical chiral reflection and erases half of squared displacement on 120° rotamer flips; they are handled only
by IUPAC chirality validation (``PROCHIRAL_CHIRALITY``). HIS, ASN and GLN "flips" are absent because they exchange
different elements (N vs C/O)."""

SYMMETRIC_EQUIV: dict[str, str] = {"PTR": "TYR"}
"""Post-translational modifications that share the exact same C2-symmetric ring with their parent residue and
must be canonicalised against one shared anchor (preventing spurious ~2.4 Å TYR<->PTR ring-flip artefacts)."""

PROCHIRAL_CHIRALITY: dict[str, tuple[str, str, str, str]] = {
    "VAL": ("CA", "CB", "CG1", "CG2"),
    "LEU": ("CB", "CG", "CD1", "CD2"),
}
"""Prochiral branch groups ``(a, b, p1, p2)`` where IUPAC L-amino-acid stereochemistry satisfies
``det([r_b - r_a, r_p1 - r_b, r_p2 - r_b]) > 0``. Labels ``(p1, p2)`` are exchanged only when the deposited
coordinates have negative determinant (misnamed prochiral methyls), never by proximity to a reference."""

GAMMA_ATOM: dict[str, str] = {
    "SER": "OG", "THR": "OG1", "CYS": "SG", "VAL": "CG1", "ILE": "CG1",
    # Common modified residues that SIFTS maps onto their parent amino acid.
    "SEP": "OG", "TPO": "OG1", "CSO": "SG", "CSD": "SG", "CME": "SG", "OCS": "SG", "SEC": "SE",
}
"""Fourth atom of the χ1 torsion N-CA-CB-X. Residues not listed use ``CG`` (the IUPAC default)."""

NO_CHI1 = frozenset({"GLY", "ALA"})
"""Residues without a χ1 (no side-chain atom beyond CB)."""

ROTAMER_BINS = ("g_plus", "t", "g_minus")
"""χ1 rotamer wells, centred at +60°, 180° and -60°, each ±60° wide."""

FLIP_THRESHOLD_DEG = 60.0


class _ChainLike(Protocol):
    atoms: pd.DataFrame


class UnitLike(Protocol):
    """What ``build_ensemble`` needs from a unit: its key and a ``ChainAtoms``-like chain."""

    key: str
    chain: _ChainLike


@dataclass(eq=False)  # holds numpy arrays, so field-wise == would be ambiguous
class Ensemble:
    """Dense coordinate view of one pocket across N units, all in one frame.

    The first four fields are the spec contract. The remaining ones carry per-unit, per-residue facts that
    the dense array cannot express; if left empty they are derived from ``X`` and ``resnames`` (handy for
    synthetic inputs in tests).

    Attributes:
        keys: unit keys, length N.
        atom_ids: ``(unp_num, atom_name)`` for the K pocket atoms, sorted.
        resnames: consensus residue name per pocket residue (most common across units).
        X: ``(N, K, 3)`` coordinates in Å, NaN where the atom is not modelled in that unit.
        residues: pocket residues (UniProt numbers), sorted, length R. Can include residues with no atoms.
        unit_resnames: ``(N, R)`` residue name in each unit, ``""`` where the residue is unobserved. Differs
            from ``resnames`` at point mutations, so symmetric swaps and χ1 use the residue actually present.
        had_altloc: ``(N, R)`` True where the residue had alternate conformations (the altloc policy picked one).
        swapped: ``(N, R)`` True where ``canonicalise_symmetric`` exchanged symmetric atom names.
    """

    keys: list[str]
    atom_ids: list[tuple[int, str]]
    resnames: dict[int, str]
    X: np.ndarray
    residues: list[int] = field(default_factory=list)
    unit_resnames: np.ndarray | None = None
    had_altloc: np.ndarray | None = None
    swapped: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.X = np.asarray(self.X, dtype=float)
        n, k = len(self.keys), len(self.atom_ids)
        if self.X.shape != (n, k, 3):
            raise ValueError(f"X has shape {self.X.shape}, expected {(n, k, 3)}")
        if list(self.atom_ids) != sorted(self.atom_ids):
            raise ValueError("atom_ids must be sorted")
        atom_residues = {r for r, _ in self.atom_ids}
        if not self.residues:
            self.residues = sorted(atom_residues)
        elif not atom_residues <= set(self.residues):
            raise ValueError(f"atoms of residues {sorted(atom_residues - set(self.residues))} not in residues")
        self._atom_index = {aid: i for i, aid in enumerate(self.atom_ids)}
        unp = np.array([r for r, _ in self.atom_ids], dtype=int)
        self._res_atoms = {r: np.flatnonzero(unp == r) for r in self.residues}
        shape = (n, len(self.residues))
        if self.unit_resnames is None:
            observed = np.array(
                [[np.isfinite(self.X[u, self._res_atoms[r]]).all(-1).any() for r in self.residues] for u in range(n)]
            ).reshape(shape)
            names = np.array([self.resnames.get(r, "") for r in self.residues], dtype=object)
            self.unit_resnames = np.where(observed, names[None, :], "").astype(object)
        if self.had_altloc is None:
            self.had_altloc = np.zeros(shape, dtype=bool)
        if self.swapped is None:
            self.swapped = np.zeros(shape, dtype=bool)

    def atom_index(self, unp_num: int, atom_name: str) -> int | None:
        """Column of ``(unp_num, atom_name)`` in ``X``, or None if no unit has that atom."""
        return self._atom_index.get((unp_num, atom_name))

    def residue_atoms(self, unp_num: int) -> np.ndarray:
        """Columns of ``X`` holding the atoms of one residue."""
        return self._res_atoms[unp_num]


def build_ensemble(units: Sequence[UnitLike], pocket: Sequence[int], transforms: dict[str, Transform]) -> Ensemble:
    """Gather the pocket atoms of every unit into one ``Ensemble``, mapped into a common frame.

    ``transforms[unit.key] = (R, t)`` maps that unit's deposited coordinates into the shared frame as
    ``X @ R.T + t`` (the output of ``align.iterative_core`` or ``align.pocket_align``). Every unit needs one.
    The atom set is the union over units, so an atom modelled in only some structures is NaN elsewhere.
    """
    pocket_set = set(int(r) for r in pocket)
    residues = sorted(pocket_set)
    tables = []
    for unit in units:
        if unit.key not in transforms:
            raise KeyError(f"no transform for unit {unit.key}")
        atoms = unit.chain.atoms
        sel = atoms.loc[atoms["unp_num"].isin(pocket_set)]
        # The altloc policy upstream leaves one copy per atom; keep the first if a duplicate slips through.
        tables.append(sel.drop_duplicates(["unp_num", "atom_name"]))

    atom_ids = sorted({(int(r), str(a)) for t in tables for r, a in zip(t["unp_num"], t["atom_name"])})
    col = {aid: i for i, aid in enumerate(atom_ids)}
    res_col = {r: i for i, r in enumerate(residues)}
    n = len(units)
    X = np.full((n, len(atom_ids), 3), np.nan)
    unit_resnames = np.full((n, len(residues)), "", dtype=object)
    had_altloc = np.zeros((n, len(residues)), dtype=bool)

    for u, (unit, t) in enumerate(zip(units, tables)):
        if t.empty:
            continue
        R, tr = transforms[unit.key]
        idx = [col[(int(r), str(a))] for r, a in zip(t["unp_num"], t["atom_name"])]
        X[u, idx] = apply(t[["x", "y", "z"]].to_numpy(float), R, tr)
        per_res = t.groupby("unp_num", sort=False).agg(
            resname=("resname", "first"), had_altloc=("had_altloc", "any")
        )
        for r, row in per_res.iterrows():
            unit_resnames[u, res_col[int(r)]] = row["resname"]
            had_altloc[u, res_col[int(r)]] = bool(row["had_altloc"])

    resnames = {}
    for r, j in res_col.items():
        seen = [name for name in unit_resnames[:, j] if name]
        # Most common name wins; among tied names, the one seen first (in unit order).
        resnames[r] = max(seen, key=seen.count) if seen else ""

    return Ensemble(
        keys=[u.key for u in units], atom_ids=atom_ids, resnames=resnames, X=X,
        residues=residues, unit_resnames=unit_resnames, had_altloc=had_altloc,
    )


def canonicalise_symmetric(ens: Ensemble, ref_idx: int) -> Ensemble:
    """Relabel true C2-symmetric atom pairs consistently with one anchor unit, and fix misnamed prochiral methyls.

    For true C2-symmetric residues (``SYMMETRIC_PAIRS``: PHE, TYR/PTR, ASP, GLU, ARG), each unit is compared with
    an anchor unit carrying the same equivalence class (TYR and phosphotyrosine PTR share one anchor): the squared
    distance to the anchor as deposited vs with all of the residue's pairs exchanged. The exchange is kept only if
    strictly closer.

    For prochiral branched residues (``PROCHIRAL_CHIRALITY``: VAL CG1/CG2, LEU CD1/CD2), labels are NEVER swapped
    by proximity to an anchor (which would perform an unphysical chiral inversion on genuine 120° rotamer flips).
    Instead, ``(p1, p2)`` is swapped only if the deposited coordinates violate IUPAC L-amino-acid stereochemistry
    (``det([r_b - r_a, r_p1 - r_b, r_p2 - r_b]) < 0``). Returns a new ``Ensemble``; the input is unchanged.
    """
    n = len(ens.keys)
    if not 0 <= ref_idx < n:
        raise IndexError(f"ref_idx {ref_idx} out of range for {n} units")
    X = ens.X.copy()
    swapped = ens.swapped.copy()
    for j, r in enumerate(ens.residues):
        # 1. True C2-symmetric groups, unifying PTM equivalence classes (TYR <-> PTR).
        groups: dict[str, list[int]] = {}
        for u in range(n):
            name = ens.unit_resnames[u, j]
            if name in SYMMETRIC_PAIRS:
                groups.setdefault(SYMMETRIC_EQUIV.get(name, name), []).append(u)
        for rep_name, members in groups.items():
            cols = [(ens.atom_index(r, a), ens.atom_index(r, b)) for a, b in SYMMETRIC_PAIRS[rep_name]]
            cols = np.array([c for c in cols if None not in c], dtype=int).reshape(-1, 2)  # (P pairs, 2)
            if not len(cols):
                continue
            complete = np.isfinite(ens.X[:, cols]).all(axis=(-1, -2))
            anchor = min(members, key=lambda u: (-complete[u].sum(), u != ref_idx, u))
            if not complete[anchor].any():
                continue
            ref = ens.X[anchor]
            for u in members:
                usable = cols[complete[u] & complete[anchor]]
                if u == anchor or not len(usable):
                    continue
                a, b = usable[:, 0], usable[:, 1]
                as_named = np.sum((X[u, a] - ref[a]) ** 2) + np.sum((X[u, b] - ref[b]) ** 2)
                exchanged = np.sum((X[u, b] - ref[a]) ** 2) + np.sum((X[u, a] - ref[b]) ** 2)
                if exchanged < as_named:
                    X[u, cols.ravel()] = X[u, cols[:, ::-1].ravel()]  # fancy indexing copies the RHS first
                    swapped[u, j] = not swapped[u, j]

        # 2. Prochiral VAL/LEU: enforce IUPAC L-chirality only (never proximity-based inversion).
        for name, (a_nm, b_nm, p1_nm, p2_nm) in PROCHIRAL_CHIRALITY.items():
            ca_i, cb_i = ens.atom_index(r, a_nm), ens.atom_index(r, b_nm)
            p1_i, p2_i = ens.atom_index(r, p1_nm), ens.atom_index(r, p2_nm)
            if None in (ca_i, cb_i, p1_i, p2_i):
                continue
            for u in range(n):
                if ens.unit_resnames[u, j] != name:
                    continue
                pts = X[u, [ca_i, cb_i, p1_i, p2_i]]
                if not np.isfinite(pts).all():
                    continue
                v0, v1, v2 = pts[1] - pts[0], pts[2] - pts[1], pts[3] - pts[1]
                if float(np.dot(np.cross(v0, v1), v2)) < 0.0:
                    X[u, [p1_i, p2_i]] = X[u, [p2_i, p1_i]]
                    swapped[u, j] = not swapped[u, j]
    return Ensemble(
        keys=list(ens.keys), atom_ids=list(ens.atom_ids), resnames=dict(ens.resnames), X=X,
        residues=list(ens.residues), unit_resnames=ens.unit_resnames.copy(),
        had_altloc=ens.had_altloc.copy(), swapped=swapped,
    )


def _subset_mask(ens: Ensemble, subset: Literal["ca", "sidechain", "all"]) -> np.ndarray:
    names = np.array([a for _, a in ens.atom_ids], dtype=object)
    if subset == "ca":
        return names == "CA"
    if subset == "sidechain":
        return ~np.isin(names, list(BACKBONE_ATOMS))
    if subset == "all":
        return np.ones(len(names), dtype=bool)
    raise ValueError(f"unknown subset {subset!r}")


def _rmsd_common(A: np.ndarray, B: np.ndarray, min_atoms: int) -> float:
    """RMSD over the atoms present in both ``(K, 3)`` arrays; NaN if fewer than ``min_atoms`` are shared."""
    common = np.isfinite(A).all(-1) & np.isfinite(B).all(-1)
    if common.sum() < min_atoms:
        return np.nan
    return float(np.sqrt(np.mean(np.sum((A[common] - B[common]) ** 2, axis=-1))))


def pairwise_rmsd(
    ens: Ensemble,
    subset: Literal["ca", "sidechain", "all"] = "all",
    superpose: Literal["none", "pair"] = "none",
) -> np.ndarray:
    """N×N pocket RMSD (Å) between all pairs of units.

    Each pair uses only the atoms of ``subset`` modelled in both units, so a residue missing from one
    structure simply drops out of the pairs involving that structure. Fewer than 3 shared atoms gives NaN.

    ``subset``: ``"ca"`` (one backbone atom per residue: overall pocket shape), ``"sidechain"`` (every atom
    except N, CA, C, O, OXT; CB included: where the side chains point), ``"all"``.

    ``superpose``: ``"none"`` measures in the ensemble's frame as given (typically the stable-core frame, so a
    rigid shift of the whole pocket counts as motion). ``"pair"`` first re-superposes unit i onto unit j on
    their shared pocket Cα, so only the pocket's internal shape change is counted.

    Run ``canonicalise_symmetric`` first, otherwise arbitrary naming of symmetric atoms inflates the result.
    """
    if superpose not in ("none", "pair"):
        raise ValueError(f"unknown superpose {superpose!r}")
    mask = _subset_mask(ens, subset)
    ca = _subset_mask(ens, "ca")
    n = len(ens.keys)
    out = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(i, n):
            A, B = ens.X[i], ens.X[j]
            if superpose == "pair":
                fit = np.isfinite(A[ca]).all(-1) & np.isfinite(B[ca]).all(-1)
                if fit.sum() < MIN_COMMON_ATOMS:
                    continue
                R, t, _ = kabsch(A[ca][fit], B[ca][fit])
                A = apply(A, R, t)
            out[i, j] = out[j, i] = _rmsd_common(A[mask], B[mask], MIN_COMMON_ATOMS)
    return out


def residue_pair_distance(ens: Ensemble, mode: Literal["ca", "all"] = "all") -> np.ndarray:
    """``(R, N, N)`` per-residue distance between every pair of units, in the ensemble's frame (Å).

    ``mode="ca"``: the Cα-Cα distance. ``mode="all"``: the RMSD over the residue's atoms modelled in both
    units (one shared atom is enough here, since a single atom distance is already meaningful). NaN where the
    residue shares no atom between the two units.

    For ``mode="all"`` on true C2-symmetric residues (``SYMMETRIC_PAIRS``: PHE, TYR/PTR, ASP, GLU, ARG), pairs of
    units sharing the same symmetric atom pairs are evaluated with exact pairwise symmetry invariance
    ``min(d_same, d_swapped)``, eliminating star-anchor ~90° flip artefacts and cross-anchor PHE<->TYR/PTR flips.
    """
    if mode not in ("ca", "all"):
        raise ValueError(f"unknown mode {mode!r}")
    n = len(ens.keys)
    out = np.full((len(ens.residues), n, n), np.nan)
    for j, r in enumerate(ens.residues):
        cols = ens.residue_atoms(r)
        if mode == "ca":
            cols = cols[[ens.atom_ids[c][1] == "CA" for c in cols]]
        # Accumulate atom by atom: an (N, N, atoms, 3) difference array would need hundreds of MB for 1000 units.
        sum_sq = np.zeros((n, n))
        n_common = np.zeros((n, n), dtype=int)
        for c in cols:
            d2 = np.sum((ens.X[:, None, c] - ens.X[None, :, c]) ** 2, axis=-1)  # (N, N), NaN if missing in either
            shared = np.isfinite(d2)
            sum_sq += np.where(shared, d2, 0.0)
            n_common += shared
        # Pairwise symmetry-invariant correction for true C2-symmetric pairs (eliminates 90° anchor & PHE/TYR flips).
        if mode == "all":
            by_pairs: dict[tuple[tuple[str, str], ...], list[int]] = {}
            for u in range(n):
                nm = ens.unit_resnames[u, j]
                if nm in SYMMETRIC_PAIRS:
                    by_pairs.setdefault(SYMMETRIC_PAIRS[nm], []).append(u)
            for pair_spec, members in by_pairs.items():
                if len(members) < 2:
                    continue
                pcols = [(ens.atom_index(r, a), ens.atom_index(r, b)) for a, b in pair_spec]
                pcols = [(a, b) for a, b in pcols if a is not None and b is not None]
                if not pcols:
                    continue
                idx = np.asarray(members, dtype=int)
                same_d2 = np.zeros((len(idx), len(idx)))
                swap_d2 = np.zeros((len(idx), len(idx)))
                both_ok = np.zeros((len(idx), len(idx)), dtype=bool)
                for a, b in pcols:
                    Xa, Xb = ens.X[idx, a], ens.X[idx, b]
                    ok_a = np.isfinite(Xa).all(-1)
                    ok_b = np.isfinite(Xb).all(-1)
                    ok_both = ok_a & ok_b
                    pair_ok = ok_both[:, None] & ok_both[None, :]
                    d_aa = np.sum((Xa[:, None] - Xa[None, :]) ** 2, axis=-1)
                    d_bb = np.sum((Xb[:, None] - Xb[None, :]) ** 2, axis=-1)
                    d_ab = np.sum((Xa[:, None] - Xb[None, :]) ** 2, axis=-1)
                    d_ba = np.sum((Xb[:, None] - Xa[None, :]) ** 2, axis=-1)
                    same_d2 += np.where(pair_ok, d_aa + d_bb, 0.0)
                    swap_d2 += np.where(pair_ok, d_ab + d_ba, 0.0)
                    both_ok |= pair_ok
                delta = np.where(both_ok & (swap_d2 < same_d2), swap_d2 - same_d2, 0.0)
                if np.any(delta != 0.0):
                    sum_sq[np.ix_(idx, idx)] = np.maximum(0.0, sum_sq[np.ix_(idx, idx)] + delta)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[j] = np.where(n_common > 0, np.sqrt(sum_sq / n_common), np.nan)
    return out


def per_residue_displacement(ens: Ensemble, mode: Literal["ca", "all"] = "all") -> pd.DataFrame:
    """One row per pocket residue summarising how much it moves across the ensemble.

    Columns:
        unp_num, resname: residue identity (consensus name).
        n_obs: units in which the residue has at least one atom of ``mode`` (Cα for ``"ca"``).
        missing_frac: ``1 - n_obs / N``. A residue disordered in many structures may be flexible, or just
            poorly resolved, so it is reported rather than silently dropped.
        max_pairwise: the largest ``residue_pair_distance`` over all unit pairs. A max grows with the number
            of units, so compare it across targets only after ``subsample.rarefy``.
        std_about_mean: for each atom, ``sqrt(mean over observing units of |x - mean position|^2)``; averaged
            over the residue's atoms that are observed in at least 2 units (a single observation has no spread).
        had_altloc_any: some unit had alternate conformations here (a hint of intrinsic flexibility).
    """
    pair = residue_pair_distance(ens, mode)
    n = len(ens.keys)
    iu = np.triu_indices(n, k=1)
    rows = []
    for j, r in enumerate(ens.residues):
        cols = ens.residue_atoms(r)
        if mode == "ca":
            cols = cols[[ens.atom_ids[c][1] == "CA" for c in cols]]
        Xr = ens.X[:, cols]
        present = np.isfinite(Xr).all(-1)  # (N, a)
        n_obs = int(present.any(-1).sum())
        upper = pair[j][iu]
        max_pw = float(np.nanmax(upper)) if np.isfinite(upper).any() else np.nan
        spread = present.sum(0) >= 2
        if spread.any():
            Xs = Xr[:, spread]
            mean = np.nanmean(Xs, axis=0)
            per_atom = np.sqrt(np.nanmean(np.sum((Xs - mean) ** 2, axis=-1), axis=0))
            std = float(per_atom.mean())
        else:
            std = np.nan
        rows.append({
            "unp_num": r,
            "resname": ens.resnames.get(r, ""),
            "n_obs": n_obs,
            "missing_frac": 1.0 - n_obs / n if n else np.nan,
            "max_pairwise": max_pw,
            "std_about_mean": std,
            "had_altloc_any": bool(ens.had_altloc[:, j].any()),
        })
    return pd.DataFrame(rows, columns=[
        "unp_num", "resname", "n_obs", "missing_frac", "max_pairwise", "std_about_mean", "had_altloc_any",
    ])


def dihedral(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> np.ndarray:
    """Torsion angle p0-p1-p2-p3 in degrees, in (-180, 180]; inputs ``(..., 3)``, NaN propagates.

    IUPAC sign convention: looking down the p1→p2 bond, positive means p3 is rotated clockwise from p0.
    """
    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2
    with np.errstate(invalid="ignore", divide="ignore"):
        b1 = b1 / np.linalg.norm(b1, axis=-1, keepdims=True)
    v = b0 - np.sum(b0 * b1, axis=-1, keepdims=True) * b1
    w = b2 - np.sum(b2 * b1, axis=-1, keepdims=True) * b1
    x = np.sum(v * w, axis=-1)
    y = np.sum(np.cross(b1, v) * w, axis=-1)
    return _wrap_deg(np.degrees(np.arctan2(y, x)))


def _wrap_deg(a: np.ndarray | float) -> np.ndarray:
    """Map angles (degrees) into (-180, 180]; NaN stays NaN."""
    a = np.asarray(a, dtype=float)
    w = np.mod(a + 180.0, 360.0) - 180.0
    return np.where(w == -180.0, 180.0, w)


def circular_difference(a_deg, b_deg) -> np.ndarray:
    """Smallest absolute angle between two directions, in degrees, in [0, 180]. 10° vs 350° gives 20°."""
    return np.abs(_wrap_deg(np.asarray(a_deg, float) - np.asarray(b_deg, float)))


def rotamer_bin(angle_deg) -> np.ndarray:
    """χ1 rotamer well for each angle: ``"g_plus"`` [0, 120), ``"t"`` [120, 180] ∪ (-180, -120),
    ``"g_minus"`` [-120, 0); ``""`` for NaN. Bins are centred at +60, 180, -60 with ±60 half-width."""
    a = _wrap_deg(angle_deg)
    out = np.full(a.shape, "", dtype=object)
    out[(a >= 0) & (a < 120)] = "g_plus"
    out[(a >= -120) & (a < 0)] = "g_minus"
    out[(a >= 120) | (a < -120)] = "t"
    return out


def chi1(ens: Ensemble) -> pd.DataFrame:
    """χ1 side-chain torsion N-CA-CB-X (degrees, (-180, 180]) for every unit × pocket residue.

    X is CG for most residues, OG (SER), OG1 (THR), SG (CYS), CG1 (VAL, ILE); see ``GAMMA_ATOM``. Rows are
    unit keys, columns are UniProt numbers; GLY and ALA (no χ1) are left out, NaN marks a residue or atom that
    is not modelled, or a unit carrying a residue type without χ1 at that position.

    VAL χ1 always uses the atom deposited as CG1. If ``canonicalise_symmetric`` exchanged that unit's
    CG1/CG2 names (a relabelling meant only for RMSD), the deposited CG1 now sits under the name CG2 and we
    read it from there, so the result does not depend on whether the ensemble was canonicalised.

    PRO is included, but its χ1 is held near ±30° by the ring, so its rotamer bins are not meaningful;
    ``chi1_stats`` flags it (``is_pro``). Consensus residue names are stored in ``df.attrs["resnames"]``.
    """
    cols = [r for r in ens.residues if ens.resnames.get(r, "") not in NO_CHI1]
    out = pd.DataFrame(np.nan, index=pd.Index(ens.keys, name="key"), columns=pd.Index(cols, name="unp_num"))
    for r in cols:
        j = ens.residues.index(r)
        for u in range(len(ens.keys)):
            name = ens.unit_resnames[u, j]
            if not name or name in NO_CHI1:
                continue
            gamma = GAMMA_ATOM.get(name, "CG")
            if name == "VAL" and ens.swapped[u, j]:
                gamma = "CG2"
            idx = [ens.atom_index(r, a) for a in ("N", "CA", "CB", gamma)]
            if any(i is None for i in idx):
                continue
            p = ens.X[u, idx]
            out.loc[ens.keys[u], r] = float(dihedral(p[0], p[1], p[2], p[3]))
    out.attrs["resnames"] = {r: ens.resnames.get(r, "") for r in cols}
    return out


def chi1_stats(chi1_df: pd.DataFrame, resnames: dict[int, str] | None = None) -> pd.DataFrame:
    """Circular summary of χ1 per residue across units.

    Columns:
        unp_num, resname, is_pro: identity; PRO's χ1 is ring-constrained, so treat its bins with caution.
        n: units with a defined χ1.
        circ_mean: direction of the mean resultant vector, degrees in (-180, 180]; NaN if undefined (n = 0, or
            the angles cancel exactly, e.g. 0° and 180°).
        circ_std: ``sqrt(-2 ln Rbar)`` in degrees, where Rbar in [0, 1] is the mean resultant length.
        circ_var: ``1 - Rbar`` in [0, 1]; 0 means all angles identical.
        n_g_plus, n_t, n_g_minus: rotamer bin counts (see ``rotamer_bin``).
        n_flip_pairs: unordered unit pairs whose χ1 differ by more than 60° (circularly) AND fall in different
            bins, i.e. a genuine rotamer change rather than jitter around a bin edge.

    ``resnames`` defaults to ``chi1_df.attrs["resnames"]`` as set by ``chi1``.
    """
    if resnames is None:
        resnames = chi1_df.attrs.get("resnames", {})
    rows = []
    for r in chi1_df.columns:
        a = chi1_df[r].to_numpy(float)
        a = a[np.isfinite(a)]
        name = resnames.get(r, "")
        row = {"unp_num": r, "resname": name, "is_pro": name == "PRO", "n": len(a)}
        if len(a):
            rbar = float(np.hypot(np.mean(np.cos(np.radians(a))), np.mean(np.sin(np.radians(a)))))
            mean = stats.circmean(a, high=180, low=-180, nan_policy="omit")
            row["circ_mean"] = float(_wrap_deg(mean)) if rbar > 1e-12 else np.nan
            row["circ_std"] = float(stats.circstd(a, high=180, low=-180, nan_policy="omit"))
            row["circ_var"] = float(stats.circvar(a, high=180, low=-180, nan_policy="omit"))
        else:
            row.update(circ_mean=np.nan, circ_std=np.nan, circ_var=np.nan)
        bins = rotamer_bin(a)
        for b in ROTAMER_BINS:
            row[f"n_{b}"] = int(np.sum(bins == b))
        diff = circular_difference(a[:, None], a[None, :])
        flips = (diff > FLIP_THRESHOLD_DEG) & (bins[:, None] != bins[None, :])
        row["n_flip_pairs"] = int(np.triu(flips, k=1).sum())
        rows.append(row)
    return pd.DataFrame(rows, columns=[
        "unp_num", "resname", "is_pro", "n", "circ_mean", "circ_std", "circ_var",
        "n_g_plus", "n_t", "n_g_minus", "n_flip_pairs",
    ])
