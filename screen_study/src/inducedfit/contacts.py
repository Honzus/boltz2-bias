"""Protein-ligand contacts per unit (PLIP) and how much the set of contacting residues switches between ligands.

What is measured
----------------
PLIP (Protein-Ligand Interaction Profiler) reads a complex, adds hydrogens and lists the non-covalent interactions
between ligand and protein: hydrogen bonds, hydrophobic contacts, salt bridges, pi-stacking, pi-cation and halogen
bonds (with PLIP's standard geometric criteria). We run it on the UniProt-numbered complex from
``unitpdb.complex_pdb``, so the residue numbers PLIP reports are UniProt numbers. No waters or metals are written, so
water bridges and metal complexes are not counted.

"Switching"
-----------
For each unit we take the set of residues it contacts (any interaction type). For two units the Jaccard distance
``1 - |A ∩ B| / |A ∪ B|`` is 0 when they use exactly the same residues and 1 when they share none. As for every other
metric, the distance between two copies of the same ligand (noise pairs) is the floor; the distance between
chemically different ligands (diff_scaffold pairs) is the signal. The same is done on (residue, interaction type)
pairs, which also counts a residue that changes from, say, an H-bond to only a hydrophobic contact.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from inducedfit import noise
from inducedfit.unitpdb import PROTEIN_CHAIN

INTERACTION_TYPES = ("hbond", "hydrophobic", "salt_bridge", "pi_stack", "pi_cation", "halogen")

# PLIP interaction-set attribute -> our interaction type.
_PLIP_ATTRS = {
    "hbonds_ldon": "hbond",
    "hbonds_pdon": "hbond",
    "hydrophobic_contacts": "hydrophobic",
    "saltbridge_lneg": "salt_bridge",
    "saltbridge_pneg": "salt_bridge",
    "pistacking": "pi_stack",
    "pication_laro": "pi_cation",
    "pication_paro": "pi_cation",
    "halogen_bonds": "halogen",
}

CONTACT_COLUMNS = ["unp_num", "resname", "interaction", "n"]


INTERACTION_COLUMNS = ["unp_num", "resname", "interaction", "px", "py", "pz", "lx", "ly", "lz", "distance"]


def _endpoints(kind: str, inter) -> tuple[tuple, tuple]:
    """(protein point, ligand point) of one PLIP interaction, in the coordinates of the input PDB.

    Atoms for H-bonds (donor/acceptor heavy atoms), hydrophobic contacts (the two carbons) and halogen bonds
    (acceptor O, halogen X); ring centres for pi-stacking; charge or ring centres for salt bridges and pi-cation.
    """
    if kind == "hbond":
        prot, lig = (inter.d, inter.a) if inter.protisdon else (inter.a, inter.d)
        return tuple(prot.coords), tuple(lig.coords)
    if kind == "hydrophobic":
        return tuple(inter.bsatom.coords), tuple(inter.ligatom.coords)
    if kind == "salt_bridge":
        prot, lig = (inter.positive, inter.negative) if inter.protispos else (inter.negative, inter.positive)
        return tuple(prot.center), tuple(lig.center)
    if kind == "pi_stack":
        return tuple(inter.proteinring.center), tuple(inter.ligandring.center)
    if kind == "pi_cation":
        prot, lig = (inter.charge, inter.ring) if inter.protcharged else (inter.ring, inter.charge)
        return tuple(prot.center), tuple(lig.center)
    if kind == "halogen":
        return tuple(inter.acc.o.coords), tuple(inter.don.x.coords)
    raise ValueError(kind)


def plip_interactions(pdb_path: str | Path, protein_chain: str = PROTEIN_CHAIN) -> pd.DataFrame:
    """Every PLIP interaction of the ligand(s) in ``pdb_path`` with ``protein_chain``, one row per interaction.

    Columns ``INTERACTION_COLUMNS``: residue (UniProt number for ``unitpdb.complex_pdb`` input), type, the protein
    and ligand end points (``px..pz``, ``lx..lz``, see ``_endpoints``) and their distance in Å. Used to draw the
    interactions; ``plip_contacts`` is its per-(residue, type) count.
    """
    from plip.structure.preparation import PDBComplex

    mol = PDBComplex()
    mol.load_pdb(str(pdb_path))
    mol.analyze()
    rows = []
    for iset in mol.interaction_sets.values():
        for attr, kind in _PLIP_ATTRS.items():
            for inter in getattr(iset, attr):
                if inter.reschain == protein_chain:
                    p, q = _endpoints(kind, inter)
                    rows.append((int(inter.resnr), inter.restype, kind, *p, *q,
                                 float(np.linalg.norm(np.subtract(p, q)))))
    return pd.DataFrame(rows, columns=INTERACTION_COLUMNS)


def plip_contacts(pdb_path: str | Path, protein_chain: str = PROTEIN_CHAIN) -> pd.DataFrame:
    """Interactions of the ligand(s) in ``pdb_path`` with ``protein_chain``, one row per (residue, type).

    Columns ``unp_num, resname, interaction, n`` (``n`` = number of individual interactions of that type).
    """
    df = plip_interactions(pdb_path, protein_chain)
    return aggregate(df[["unp_num", "resname", "interaction"]].itertuples(index=False, name=None))


def aggregate(rows: Iterable[tuple[int, str, str]]) -> pd.DataFrame:
    """Count raw ``(unp_num, resname, interaction)`` tuples into the ``CONTACT_COLUMNS`` table, sorted."""
    df = pd.DataFrame(list(rows), columns=["unp_num", "resname", "interaction"])
    if df.empty:
        return pd.DataFrame({c: pd.Series(dtype=t) for c, t in
                             zip(CONTACT_COLUMNS, ("int64", "object", "object", "int64"))})
    out = df.groupby(["unp_num", "resname", "interaction"], as_index=False).size().rename(columns={"size": "n"})
    return out.sort_values(["unp_num", "interaction"]).reset_index(drop=True)


def unit_sets(contacts: pd.DataFrame, keys: Sequence[str], analysed: set[str],
              with_type: bool = False) -> list[frozenset | None]:
    """Per unit (in ``keys`` order) its set of contacting residues, or of ``(residue, type)`` if ``with_type``.

    Units not in ``analysed`` (PLIP failed) get ``None``; an analysed unit without contacts gets an empty set.
    """
    groups: dict[str, set] = {}
    for key, unp, kind in contacts[["key", "unp_num", "interaction"]].itertuples(index=False):
        groups.setdefault(key, set()).add((int(unp), kind) if with_type else int(unp))
    return [frozenset(groups.get(k, set())) if k in analysed else None for k in keys]


def jaccard_distance(a: frozenset, b: frozenset) -> float:
    """``1 - |a ∩ b| / |a ∪ b|``; 0 for two empty sets (nothing differs)."""
    union = len(a | b)
    return 0.0 if union == 0 else 1.0 - len(a & b) / union


def jaccard_matrix(sets: Sequence[frozenset | None]) -> np.ndarray:
    """(N, N) Jaccard distances; NaN in rows/columns of units without a set."""
    n = len(sets)
    out = np.full((n, n), np.nan)
    for i in range(n):
        if sets[i] is None:
            continue
        for j in range(i, n):
            if sets[j] is not None:
                out[i, j] = out[j, i] = jaccard_distance(sets[i], sets[j])
    return out


def _signal_stats(mat: np.ndarray, pairs: pd.DataFrame) -> dict:
    floors = noise.floor_summary(mat, pairs)
    sig = noise._pair_values(mat, pairs, [noise.SIGNAL])
    sig = sig[np.isfinite(sig)]
    signal_p90 = float(np.quantile(sig, noise.SIGNAL_Q)) if len(sig) else np.nan
    noise_p95 = floors[noise.NOISE_POOLED]["p95"]
    return {"by_pair_type": floors, "signal_p90": signal_p90, "noise_p95": noise_p95,
            "noise_median": floors[noise.NOISE_POOLED]["median"], "signal_median": floors[noise.SIGNAL]["median"]}


def switching_summary(contacts: pd.DataFrame, keys: Sequence[str], analysed: set[str],
                      pairs: pd.DataFrame) -> dict:
    """Jaccard distance of contacting-residue sets, per pair type, for residues and for (residue, type)."""
    res_sets = unit_sets(contacts, keys, analysed)
    sizes = [len(s) for s in res_sets if s is not None]
    return {
        "n_units": len(keys),
        "n_analysed": len(sizes),
        "median_contact_residues_per_unit": float(np.median(sizes)) if sizes else np.nan,
        "jaccard_residue": _signal_stats(jaccard_matrix(res_sets), pairs),
        "jaccard_residue_type": _signal_stats(jaccard_matrix(unit_sets(contacts, keys, analysed, True)), pairs),
    }


def residue_summary(contacts: pd.DataFrame, analysed: Sequence[str], pocket: Iterable[int],
                    observed: dict[str, set[int]] | None = None) -> pd.DataFrame:
    """Per contacted residue: fraction of analysed units that use it, overall and per interaction type.

    Columns ``unp_num, resname, in_union_pocket, n_units, n_observed, frac_any, frac_any_of_observed`` and
    ``frac_<type>`` for every type in ``INTERACTION_TYPES``. ``n_units`` = analysed units (the denominator);
    ``n_observed`` = analysed units in which the residue is modelled (if ``observed`` is given), the denominator of
    ``frac_any_of_observed``. ``resname`` is the most common name (it can differ for mutants).
    """
    analysed = list(analysed)
    pocket = set(pocket)
    c = contacts[contacts["key"].isin(set(analysed))]
    rows = []
    for unp, grp in c.groupby("unp_num"):
        row = {"unp_num": int(unp), "resname": grp["resname"].mode().iloc[0],
               "in_union_pocket": int(unp) in pocket, "n_units": len(analysed)}
        n_any = grp["key"].nunique()
        if observed is not None:
            row["n_observed"] = sum(int(unp) in observed.get(k, set()) for k in analysed)
        else:
            row["n_observed"] = np.nan
        row["frac_any"] = n_any / len(analysed)
        row["frac_any_of_observed"] = n_any / row["n_observed"] if row["n_observed"] else np.nan
        for kind in INTERACTION_TYPES:
            row[f"frac_{kind}"] = grp.loc[grp["interaction"] == kind, "key"].nunique() / len(analysed)
        rows.append(row)
    cols = ["unp_num", "resname", "in_union_pocket", "n_units", "n_observed", "frac_any", "frac_any_of_observed"]
    cols += [f"frac_{k}" for k in INTERACTION_TYPES]
    return pd.DataFrame(rows, columns=cols)
