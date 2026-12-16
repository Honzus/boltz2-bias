"""Write one unit (protein chain + its site ligand) as a small PDB file numbered by UniProt.

Why this module exists
----------------------
External tools (PLIP for contacts, pyKVFinder for cavity volume) read PDB files and report residues by the residue
numbers in the file. If we hand them a file whose residue numbers ARE the UniProt numbers (``ChainAtoms.atoms``
``unp_num``), every number they report is directly comparable across PDB entries, with no re-mapping afterwards.

Layout of the file: the target chain as ``ATOM`` records in chain ``A`` (residue number = UniProt number), then the
site ligand as ``HETATM`` records in chain ``L``, residue name ``LIG``, number 1. Using a neutral name ``LIG``
means no tool treats the ligand as a known buffer or ion by its CCD code.

Coordinates are the deposited ones (no frame transform): protein and ligand come from the same entry, so they are
already in the same frame.
"""
from __future__ import annotations

from collections.abc import Sequence

import gemmi
import numpy as np
from scipy.spatial import cKDTree

from inducedfit.ligands import Ligand
from inducedfit.pdbio import MAX_RESSEQ, atom_line
from inducedfit.structure import ChainAtoms

PROTEIN_CHAIN = "A"
LIGAND_CHAIN = "L"
LIGAND_RESNAME = "LIG"


_TWO_CHAR_ELEMENTS = frozenset({"SE", "AS", "BR", "CL"})


def protein_element(atom_name: str) -> str:
    """Element of a protein heavy atom from its name (N, CA -> C, OG1 -> O, SD -> S, P -> P, SE -> SE)."""
    stripped = atom_name.lstrip("0123456789").upper()
    if stripped[:2] in _TWO_CHAR_ELEMENTS:
        return stripped[:2]
    return stripped[:1] or "C"


def find_site_ligand(ligands: Sequence[Ligand], chain: str, comp_id: str, auth_seq: int,
                     chain_xyz: np.ndarray | None = None) -> Ligand | None:
    """The ligand instance of a unit: same ``comp_id`` and author sequence number, touching the unit's chain.

    The pipeline only lets a chain pick ligands whose ``contact_chains`` contain it, so those are preferred. When two
    copies still qualify (same code and number in two chains, both touching this chain), the one with more heavy atoms
    within 4 Å of ``chain_xyz`` wins, then the one in the same author chain.
    """
    same = [lig for lig in ligands if lig.comp_id == comp_id and int(lig.auth_seq) == int(auth_seq)]
    touching = [lig for lig in same if chain in lig.contact_chains] or same
    if len(touching) <= 1:
        return touching[0] if touching else None
    tree = cKDTree(chain_xyz) if chain_xyz is not None and len(chain_xyz) else None

    def score(lig: Ligand):
        n_close = 0
        if tree is not None:
            n_close = int(sum(len(h) > 0 for h in tree.query_ball_point(lig.coords, 4.0)))
        return (n_close, lig.auth_chain == chain)

    return max(touching, key=score)


def ligand_elements(st: gemmi.Structure, lig: Ligand) -> list[str]:
    """Element symbols (upper case) of ``lig.atom_names``, read from the cleaned structure the ligand came from."""
    for res in st[0][lig.auth_chain]:
        if res.seqid.num == lig.auth_seq and res.name == lig.comp_id:
            by_name = {a.name: a.element.name.upper() for a in res}
            return [by_name.get(n, protein_element(n)) for n in lig.atom_names]
    return [protein_element(n) for n in lig.atom_names]


def complex_pdb(chain: ChainAtoms, lig: Ligand | None = None, lig_elements: Sequence[str] | None = None) -> str:
    """PDB text of the unit: protein chain ``A`` numbered by UniProt, then (if given) the ligand as ``LIG`` in ``L``.

    Lines are formatted by :func:`inducedfit.pdbio.atom_line` (occupancy 1.00, B 0.00, no altLoc or insertion
    code), so PLIP and pyKVFinder read the same columns as every other file the package writes.

    Raises ``ValueError`` if a UniProt number does not fit the 4-character PDB residue field.
    """
    atoms = chain.atoms
    if len(atoms) and int(atoms["unp_num"].max()) > MAX_RESSEQ:
        raise ValueError(f"UniProt number {int(atoms['unp_num'].max())} does not fit a PDB residue number")
    lines = []
    serial = 1
    for unp, resname, name, x, y, z in atoms[["unp_num", "resname", "atom_name", "x", "y", "z"]].itertuples(
            index=False):
        resname = resname if len(resname) <= 3 else "UNK"
        lines.append(atom_line(serial, name, resname, PROTEIN_CHAIN, int(unp), (x, y, z),
                               protein_element(name)))
        serial += 1
    lines.append("TER\n")
    if lig is not None:
        elements = list(lig_elements) if lig_elements is not None else [protein_element(n) for n in lig.atom_names]
        for name, xyz, el in zip(lig.atom_names, lig.coords, elements):
            lines.append(atom_line(serial, name[:4], LIGAND_RESNAME, LIGAND_CHAIN, 1, xyz, el, record="HETATM"))
            serial += 1
    lines.append("END\n")
    return "".join(lines)
