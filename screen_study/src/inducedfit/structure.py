"""Load crystal structures and express every protein atom in UniProt coordinates.

Why this module exists
----------------------
Each PDB entry numbers its residues in its own way: one EGFR structure calls the gatekeeper residue
"Thr766", another calls the same residue "Thr790", because the authors used different numbering
conventions or a construct with a different start. To compare a binding pocket across dozens of
structures we need one shared name for every residue. That name is the UniProt residue number
(``unp_num``) of the protein's reference sequence (``unp_acc``). SIFTS, a residue-level mapping
maintained by PDBe, provides it: PDBe's ``*_updated.cif.gz`` files carry per-atom columns
``_atom_site.pdbx_sifts_xref_db_acc/num/res``, and the ``_pdbx_sifts_xref_db`` category maps every
SEQRES position, including disordered residues that have no coordinates.

Cleaning applied by :func:`load_structure` (see ``docs/PIPELINE_SPEC.md``):

- **Model 1 only.** NMR and multi-model entries have several coordinate sets; the first one is used.
- **Selenomethionine.** Proteins are often expressed with selenium in place of methionine sulphur
  (residue ``MSE``) to help solve the phase problem. Chemically it is methionine, so ``MSE`` becomes
  ``MET`` and its ``SE`` atom becomes ``SD``. This happens first, before any filter could drop it as a
  "hetero" residue.
- **Heavy atoms only.** Hydrogen and deuterium positions are rarely modelled consistently in X-ray
  structures, so they are removed.
- **Alternative locations (altlocs).** When part of a residue is seen in two positions, the model
  holds both, labelled A, B, ... with partial occupancies. We keep one: the label with the highest
  mean occupancy within the residue, the first listed on a tie. The kept atoms keep their altloc
  letter, which is how :func:`extract_chains` reports ``had_altloc``. The same rule applies to
  ligands and to "microheterogeneity" (two different residue types modelled at one position).

:func:`extract_chains` then turns each protein chain of the target into a :class:`ChainAtoms` table
keyed by ``(unp_num, atom_name)``. Residues that SIFTS maps to another protein (for example the T4
lysozyme fused into many GPCR constructs) or to nothing (expression tags) drop out here.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from itertools import groupby
from pathlib import Path

import gemmi
import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# The 20 genetically encoded amino acids. Any other polymer residue that SIFTS maps to UniProt
# (phospho-Thr ``TPO``, oxidised Cys ``CSO``, ...) is a modified residue.
STANDARD_AA = frozenset(
    "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split()
)

# mmCIF placeholders for "unknown" (?) and "not applicable" (.).
_MISSING = ("?", ".")

# Occupancies are printed with two decimals; means that differ by less than this are a tie.
_OCC_TIE_TOL = 1e-6

# Atoms common to every amino acid; the only ones microheterogeneous residue types can share.
_MAIN_CHAIN = frozenset({"N", "CA", "C", "O", "OXT"})

ATOM_COLUMNS = ["unp_num", "resname", "atom_name", "x", "y", "z", "b", "occ", "had_altloc", "modified"]


@dataclass(frozen=True)
class SiftsResidue:
    """SIFTS mapping of one SEQRES position of one chain instance.

    ``unp_acc`` is always the canonical accession and ``unp_num`` is in canonical numbering. When SIFTS
    mapped the residue to an isoform (accession with a ``-n`` suffix), ``isoform`` holds that accession
    and the number has been translated to canonical numbering (see :func:`read_sifts`). ``unp_res`` is
    the one-letter UniProt residue SIFTS reports ('' if it reports none). ``seqres_mon`` is the residue
    name in the deposited SEQRES, which covers residues that have no coordinates.
    """

    unp_acc: str
    unp_num: int
    unp_res: str
    seqres_mon: str = ""
    isoform: str | None = None


# (label_asym_id, label_seq_id) -> SiftsResidue
SiftsMap = dict[tuple[str, int], SiftsResidue]


@dataclass
class ChainAtoms:
    """Heavy atoms of one target protein chain, identified by UniProt residue number.

    ``atoms`` has one row per heavy atom with columns ``unp_num, resname, atom_name, x, y, z, b, occ,
    had_altloc, modified``; ``(unp_num, atom_name)`` is unique. ``observed`` holds the residues with at
    least one modelled atom. ``seqres_range`` is the UniProt span of the crystallised construct (first
    and last SIFTS-mapped SEQRES residue, observed or not), which separates "disordered" from "not in
    the construct". ``mutations`` lists ``(unp_num, uniprot_res, model_res)`` one-letter codes for
    positions where the construct differs from UniProt. ``unp_isoform`` is set when SIFTS mapped the
    chain to an isoform accession (numbers are still canonical).
    """

    pdb_id: str
    auth_chain: str
    label_asym: str
    unp_acc: str
    atoms: pd.DataFrame
    observed: set[int]
    seqres_range: tuple[int, int]
    mutations: list[tuple[int, str, str]]
    unp_isoform: str | None = None
    seqres_unp: frozenset[int] = field(default_factory=frozenset)


# ----------------------------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------------------------

def load_structure(path: str | Path) -> tuple[gemmi.Structure, SiftsMap]:
    """Read a PDBe updated mmCIF, clean it, and return it with its SIFTS residue map.

    Cleaning, in order: keep model 1, convert MSE to MET, drop hydrogens, apply the altloc policy (see
    the module docstring). The SIFTS map is read with ``gemmi.cif`` because ``gemmi.Structure`` does
    not keep the per-atom SIFTS columns.
    """
    block = gemmi.cif.read(str(path)).sole_block()
    st = gemmi.make_structure_from_block(block)
    st.setup_entities()
    # PDBe lists ligands and waters after all polymer chains, so gemmi first sees chain "A" twice;
    # merge the parts (as gemmi.read_structure does) so model["A"] holds the whole chain.
    st.merge_chain_parts()
    while len(st) > 1:
        del st[1]
    _convert_mse(st[0])
    st.remove_hydrogens()
    _apply_altloc_policy(st[0])
    return st, read_sifts(block, model_num=st[0].num)


def _convert_mse(model: gemmi.Model) -> None:
    """Turn polymer selenomethionine (MSE) into methionine in place: rename the residue and SE -> SD.

    Non-polymer free MSE molecules (ligands/additives) are left untouched.
    """
    for chain in model:
        for res in chain.get_polymer():
            if res.name != "MSE":
                continue
            res.name = "MET"
            res.het_flag = "A"
            for atom in res:
                if atom.name == "SE":
                    atom.name = "SD"
                    atom.element = gemmi.Element("S")


def _apply_altloc_policy(model: gemmi.Model) -> None:
    """Keep one alternative location per residue position, in place.

    Residues are grouped by chain and author sequence id, so two residue types modelled at the same
    position (microheterogeneity) compete like ordinary altlocs. Within a group, atoms without an
    altloc are always kept; among altloc letters the highest mean occupancy wins, the first listed on a
    tie. Residues left without atoms are removed.

    In microheterogeneity the atoms shared by both residue types (typically the backbone N) are
    written once, without an altloc, under whichever residue is listed first. When the other residue
    type wins, those shared atoms are moved into the winner so that one position stays one residue
    with one name, instead of a leftover fragment of the losing residue type.
    """
    for chain in model:
        groups = groupby(range(len(chain)), key=lambda i: (chain[i].seqid.num, chain[i].seqid.icode))
        empty: list[int] = []
        for _, idx in groups:
            idx = list(idx)
            occ_by_alt: dict[str, list[float]] = {}
            for i in idx:
                for atom in chain[i]:
                    if atom.has_altloc():
                        occ_by_alt.setdefault(atom.altloc, []).append(atom.occ)
            if not occ_by_alt:
                continue
            best_alt, best_occ = None, -np.inf
            for alt, occs in occ_by_alt.items():  # insertion order = order listed in the file
                if np.mean(occs) > best_occ + _OCC_TIE_TOL:
                    best_alt, best_occ = alt, float(np.mean(occs))
            for i in idx:
                res = chain[i]
                for j in reversed(range(len(res))):
                    if res[j].has_altloc() and res[j].altloc != best_alt:
                        del res[j]
            empty += _merge_microheterogeneity(chain, idx, best_alt)
            empty += [i for i in idx if len(chain[i]) == 0 and i not in empty]
        for i in sorted(empty, reverse=True):
            del chain[i]


def _merge_microheterogeneity(chain: gemmi.Chain, idx: list[int], best_alt: str) -> list[int]:
    """Fold the shared atoms of losing residue types into the winning one; return the losers' indices.

    Only residues of the same polymer/ligand instance (subchain) are merged. Only main-chain atoms
    move, and only if the winner lacks them: any other atom left on a loser belongs to the losing
    residue type and is dropped with it.
    """
    winner = next((i for i in idx if any(a.altloc == best_alt for a in chain[i])), None)
    if winner is None:
        return []
    losers = [i for i in idx if i != winner and chain[i].subchain == chain[winner].subchain]
    shared = [a.clone() for i in losers for a in chain[i] if a.name in _MAIN_CHAIN]
    names = {a.name for a in chain[winner]}
    for pos, a in enumerate(a for a in shared if a.name not in names):
        chain[winner].add_atom(a, pos)  # shared atoms (the backbone N) are listed first
    return losers


# ----------------------------------------------------------------------------------------------
# SIFTS
# ----------------------------------------------------------------------------------------------

def read_sifts(block: gemmi.cif.Block, model_num: int | None = None) -> SiftsMap:
    """Map ``(label_asym_id, label_seq_id)`` to UniProt for every SIFTS-mapped polymer residue.

    Two sources are combined:

    - ``_pdbx_sifts_xref_db`` covers every SEQRES position, including disordered residues, which we
      need for the construct range and for mutations. It repeats a residue once per cross-referenced
      domain (``seq_id_ordinal``), so rows are deduplicated on ``(entity_id, asym_id, seq_id)``.
    - The per-atom ``_atom_site.pdbx_sifts_xref_db_*`` columns are the mapping of the modelled atoms and
      take precedence where both exist (only atoms of ``model_num`` are read, if given).

    Values '?' or '.' mean "not mapped" and the residue is left out. An isoform accession
    (``P01116-2``) is normalised to the canonical accession; because isoforms can number the same
    residue differently, the number is translated with the canonical segment listed in
    ``_pdbx_sifts_unp_segments``. A residue with no canonical segment covering it has no canonical
    number and is left out (with a warning).
    """
    mon: dict[tuple[str, int], str] = {}
    raw: dict[tuple[str, int], tuple[str, str, str]] = {}  # key -> (acc, num, res) as in the file

    xref = block.find("_pdbx_sifts_xref_db.", ["entity_id", "asym_id", "seq_id", "mon_id",
                                                "unp_acc", "unp_num", "unp_res"])
    for row in xref:
        key = (row[1], int(row[2]))
        if key in mon:  # repeated seq_id_ordinal row for the same residue
            continue
        mon[key] = row[3]
        raw[key] = (row[4], row[5], row[6])

    atoms = block.find("_atom_site.", ["label_asym_id", "label_seq_id", "pdbx_sifts_xref_db_acc",
                                       "pdbx_sifts_xref_db_num", "pdbx_sifts_xref_db_res",
                                       "?pdbx_PDB_model_num"])
    if not atoms:
        raise ValueError(f"{block.name}: no _atom_site SIFTS columns; is this a PDBe *_updated.cif file?")
    if not xref:
        log.info("%s: no _pdbx_sifts_xref_db; unobserved residues are unmapped", block.name)
    check_model = model_num is not None and atoms.has_column(5)
    for row in atoms:
        if row[1] in _MISSING or (check_model and int(row[5]) != model_num):
            continue
        raw[(row[0], int(row[1]))] = (row[2], row[3], row[4])

    segments = _canonical_segments(block)
    sifts: SiftsMap = {}
    dropped: set[str] = set()
    for key, (acc, num, res) in raw.items():
        if acc in _MISSING or num in _MISSING:
            continue
        canonical, isoform = _split_isoform(acc)
        unp_num = int(num)
        if isoform is not None:
            unp_num = _to_canonical(segments.get((key[0], canonical), []), key[1])
            if unp_num is None:
                dropped.add(f"{key[0]}:{acc}")
                continue
        sifts[key] = SiftsResidue(canonical, unp_num, "" if res in _MISSING else res,
                                  mon.get(key, ""), isoform)
    if dropped:
        log.warning("%s: residues mapped to isoforms without a canonical segment dropped (%s)",
                    block.name, ", ".join(sorted(dropped)))
    _fill_isoform_gaps(block, raw, mon, segments, sifts)
    return sifts


def _fill_isoform_gaps(block: gemmi.cif.Block, raw: dict, mon: dict, segments: dict, sifts: SiftsMap) -> None:
    """Map residues SIFTS left unmapped ('?') in a chain it mapped to an isoform, via the canonical segment.

    SIFTS maps a chain residue by residue to its *best* UniProt entry. When that is an isoform which covers only
    part of the construct, the rest of the chain gets '?' although ``_pdbx_sifts_unp_segments`` aligns the whole
    construct to the canonical sequence (3DT3, ESR1: seq 70-255 -> P03372-2, seq 3-69 '?', while the canonical
    segment maps seq 3-255 to 299-551). Such residues are translated with the canonical segment. Only chains with
    at least one isoform-mapped residue are touched, and a canonical number already in use is never reassigned.
    The UniProt residue type of a filled residue is unknown (''), so no mutation is claimed there. SEQRES positions
    come from ``_pdbx_poly_seq_scheme`` too, because ``_pdbx_sifts_xref_db`` omits disordered residues outside
    any annotated domain.
    """
    seqres = dict(raw)
    for asym, seq, mon_id in block.find("_pdbx_poly_seq_scheme.", ["asym_id", "seq_id", "mon_id"]):
        if seq not in _MISSING:
            seqres.setdefault((asym, int(seq)), ("?", "?", "?"))
            mon.setdefault((asym, int(seq)), mon_id)
    iso_chains = {(asym, sr.unp_acc) for (asym, _), sr in sifts.items() if sr.isoform}
    filled: dict[str, int] = {}
    for asym, acc in sorted(iso_chains):
        used = {sr.unp_num for (a, _), sr in sifts.items() if a == asym and sr.unp_acc == acc}
        isoform = next(sr.isoform for (a, _), sr in sifts.items() if a == asym and sr.unp_acc == acc and sr.isoform)
        for key, (racc, num, _res) in sorted(seqres.items()):
            if key[0] != asym or key in sifts or not (racc in _MISSING or num in _MISSING):
                continue
            unp_num = _to_canonical(segments.get((asym, acc), []), key[1])
            if unp_num is None or unp_num in used:
                continue
            sifts[key] = SiftsResidue(acc, unp_num, "", mon.get(key, ""), isoform)
            used.add(unp_num)
            filled[asym] = filled.get(asym, 0) + 1
    if filled:
        log.warning("%s: residues unmapped next to an isoform mapping filled from the canonical segment (%s)",
                    block.name, ", ".join(f"{a}: {n}" for a, n in sorted(filled.items())))


def _split_isoform(acc: str) -> tuple[str, str | None]:
    """'P00519-2' -> ('P00519', 'P00519-2'); 'P00519' -> ('P00519', None)."""
    canonical, sep, _ = acc.partition("-")
    return (canonical, acc) if sep else (acc, None)


def _canonical_segments(block: gemmi.cif.Block) -> dict[tuple[str, str], list[tuple[int, int, int]]]:
    """Ungapped SIFTS segments to canonical accessions: (asym, acc) -> [(seq_start, seq_end, unp_start)].

    Segments whose UniProt and SEQRES lengths differ are skipped: they cannot be translated linearly.
    """
    out: dict[tuple[str, str], list[tuple[int, int, int]]] = {}
    table = block.find("_pdbx_sifts_unp_segments.", ["asym_id", "unp_acc", "unp_start", "unp_end",
                                                     "seq_id_start", "seq_id_end"])
    for asym, acc, u0, u1, s0, s1 in (list(r) for r in table):
        if "-" in acc or any(v in _MISSING for v in (u0, u1, s0, s1)):
            continue
        if int(u1) - int(u0) != int(s1) - int(s0):
            continue
        out.setdefault((asym, acc), []).append((int(s0), int(s1), int(u0)))
    return out


def _to_canonical(segments: list[tuple[int, int, int]], seq_id: int) -> int | None:
    """Canonical UniProt number of SEQRES position `seq_id`, or None if no segment covers it."""
    for s0, s1, u0 in segments:
        if s0 <= seq_id <= s1:
            return u0 + seq_id - s0
    return None


# ----------------------------------------------------------------------------------------------
# Per-chain tables
# ----------------------------------------------------------------------------------------------

def extract_chains(st: gemmi.Structure, sifts: SiftsMap, unp_acc: str,
                   min_frac: float = 0.5) -> list[ChainAtoms]:
    """One :class:`ChainAtoms` per polymer chain of `st` that maps mostly to `unp_acc`.

    "Mostly" means at least `min_frac` of the chain's UniProt-mapped SEQRES residues map to `unp_acc`
    (an isoform suffix on `unp_acc` is ignored). This keeps a target chain that carries a fusion
    partner, and skips chains of other proteins that contain only a short stretch of the target. Only
    residues mapped to `unp_acc` enter the table. Use a structure and map from :func:`load_structure`.
    """
    unp_acc = _split_isoform(unp_acc)[0]
    by_asym: dict[str, list[tuple[int, SiftsResidue]]] = {}
    for (asym, seq), sr in sifts.items():
        by_asym.setdefault(asym, []).append((seq, sr))

    out = []
    for chain in st[0]:
        polymer = chain.get_polymer()
        if not polymer:
            continue
        asym = polymer.subchain_id()
        mapped = by_asym.get(asym, [])
        target = {seq: sr for seq, sr in mapped if sr.unp_acc == unp_acc}
        if not target or len(target) < min_frac * len(mapped):
            continue
        out.append(_chain_atoms(st.name, chain.name, asym, unp_acc, polymer, target))
    return out


def _chain_atoms(pdb_id: str, auth_chain: str, asym: str, unp_acc: str,
                 polymer: gemmi.ResidueSpan, target: dict[int, SiftsResidue]) -> ChainAtoms:
    """Build the atom table, observed set, construct range and mutation list of one chain."""
    rows = []
    model_res: dict[int, str] = {}  # label_seq -> residue name actually modelled
    seen_unp: dict[int, int] = {}
    for res in polymer:
        sr = target.get(res.label_seq) if res.label_seq is not None else None
        if sr is None:
            continue
        if seen_unp.setdefault(sr.unp_num, res.label_seq) != res.label_seq:
            log.warning("%s %s: UniProt %d mapped twice; keeping the first", pdb_id, auth_chain, sr.unp_num)
            continue
        model_res[res.label_seq] = res.name
        had_altloc = any(a.has_altloc() for a in res)
        modified = res.name not in STANDARD_AA
        for a in res:
            rows.append((sr.unp_num, res.name, a.name, a.pos.x, a.pos.y, a.pos.z, a.b_iso, a.occ,
                         had_altloc, modified))

    atoms = pd.DataFrame(rows, columns=ATOM_COLUMNS).astype(
        {"unp_num": int, "x": float, "y": float, "z": float, "b": float, "occ": float,
         "had_altloc": bool, "modified": bool})

    mutations = []
    for seq, sr in sorted(target.items(), key=lambda kv: kv[1].unp_num):
        name = model_res.get(seq, sr.seqres_mon)
        model_aa = _one_letter(name)
        if sr.unp_res and model_aa and model_aa != sr.unp_res:
            mutations.append((sr.unp_num, sr.unp_res, model_aa))

    nums = [sr.unp_num for sr in target.values()]
    isoforms = sorted({sr.isoform for sr in target.values() if sr.isoform})
    return ChainAtoms(
        pdb_id=pdb_id, auth_chain=auth_chain, label_asym=asym, unp_acc=unp_acc, atoms=atoms,
        observed=set(atoms["unp_num"].unique().tolist()),
        seqres_range=(min(nums), max(nums)), mutations=mutations,
        unp_isoform=",".join(isoforms) or None,
        seqres_unp=frozenset(nums),
    )


def _one_letter(resname: str) -> str:
    """Parent amino acid one-letter code ('TPO' -> 'T'); '' if unknown, so no mutation is claimed."""
    info = gemmi.find_tabulated_residue(resname) if resname else None
    if info is None or not info.is_amino_acid():
        return ""
    code = info.one_letter_code.upper()
    return "" if code in (" ", "X") else code
