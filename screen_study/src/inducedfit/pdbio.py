"""PDB ATOM/HETATM formatting, three-letter residue codes and FASTA reading: the file formats we write by hand.

Why this module exists
----------------------
Three modules grew a near-identical ATOM-line writer (``unitpdb`` for PLIP and pyKVFinder, ``render`` for PyMOL,
``stage2_inputs`` for the official Flexpert ``parse_PDB``) and four modules a three-letter-to-one-letter table.
Everything those writers produce is read back by column index: ``parse_PDB`` of Flexpert v1, pyKVFinder's export
(:func:`inducedfit.volume.cavity` slices ``[30:38] [38:46] [46:54]``), ``scripts/stage2_predictions.ca_less``
(``[12:16]``, ``[22:26]``) and ``scripts/stage2_sec_baselines`` (``[12:16]``, ``[17:20]``). A one-column shift would
silently change Stage 1 contacts and cavity volumes and Stage 2 predictions, so this module is formatting only:
:func:`atom_line` is byte-identical to each of the three writers it replaces for the same inputs, and the ways they
differed are keyword arguments (``record``, ``occ``, ``b``, ``truncate_resname``, ``newline``), never columns.

Columns written (PDB v3.3). The charge field (79-80) is never written, as in all three predecessors, so a line is
78 characters wide plus its newline::

    record  1-6    serial  7-11   name    13-16   altLoc 17      resName 18-20   chainID 22
    resSeq  23-26   iCode  27     x       31-38   y      39-46   z       47-54   occupancy 55-60
    B       61-66   element 77-78

The atom name follows the usual convention: a name of fewer than four characters starts in column 14 when its
element symbol is one letter (``CA`` -> ``" CA "``) and in column 13 otherwise (``CL1`` of a chlorinated ligand,
four-character names such as ``HD11``). Fields wider than their column (a five-digit residue number, a four-letter
residue name, a five-character atom name) shift the rest of the line, which is why :func:`pdb_text` checks every
residue number against :data:`MAX_RESSEQ` before formatting anything; the serial number wraps at 100000 instead.

What stays with the caller: the element symbol (``unitpdb.protein_element`` and ``render._element_from_name`` derive
it from the atom name, ``stage2_inputs`` takes gemmi's), the residue name actually written (parent amino acid,
``UNK``, ``LIG``) and the residue numbering (UniProt number, ``label_seq_id``).

:data:`THREE_TO_ONE` is the union of the four tables, and agrees with ``gemmi.find_tabulated_residue`` on every key
it has; :data:`ONE_TO_THREE` inverts the standard 20 only, because a modified residue shares its letter with the
parent it was built from (``MSE`` and ``MET`` are both 'M').
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Literal

MAX_RESSEQ = 9999       # residue number field, columns 23-26
_SERIAL_WRAP = 100000   # serial field, columns 7-11: it wraps rather than widening the line

STANDARD_THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H",
    "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V",
}

# Non-standard polymer residues, mapped to the one-letter code of the parent amino acid they are built from
# (``CME`` is a modified cysteine, so 'C'), except selenocysteine and pyrrolysine, which have codes of their own
# and no standard parent. Every value is what ``gemmi.find_tabulated_residue(name).one_letter_code`` gives upper
# case, i.e. what ``structure._one_letter`` returns for the same name.
MODIFIED_THREE_TO_ONE = {
    "MSE": "M", "SEP": "S", "TPO": "T", "PTR": "Y", "CSO": "C", "CME": "C", "OCS": "C", "SEC": "U", "PYL": "O",
}

THREE_TO_ONE = STANDARD_THREE_TO_ONE | MODIFIED_THREE_TO_ONE
ONE_TO_THREE = {one: three for three, one in STANDARD_THREE_TO_ONE.items()}


def one_letter(resname: str, unknown: str = "X") -> str:
    """One-letter code of a residue name (``TPO`` -> 'T'), case-insensitively.

    A name that is not in :data:`THREE_TO_ONE` gives ``unknown`` ('X' by default; pass ``""`` to claim nothing for
    an unrecognised residue). A blank name gives ``""`` whatever ``unknown`` is: there is no residue to code.
    """
    name = resname.strip().upper()
    if not name:
        return ""
    return THREE_TO_ONE.get(name, unknown)


# ----------------------------------------------------------------------------------------------
# ATOM/HETATM records
# ----------------------------------------------------------------------------------------------

def atom_line(serial: int, name: str, resname: str, chain: str, resseq: int, xyz: Sequence[float], element: str,
              *, record: str = "ATOM", occ: float = 1.0, b: float = 0.0, altloc: str = " ", icode: str = " ",
              truncate_resname: bool = False, newline: bool = True) -> str:
    """One ATOM (or ``record="HETATM"``) record in the column layout of the module docstring.

    ``occ`` and ``b`` default to the 1.00/0.00 that a file written from derived coordinates carries; pass the
    deposited values to keep them. ``altloc`` and ``icode`` are single characters, blank for none. With
    ``truncate_resname`` a longer residue name is cut to three characters instead of shifting the line, and with
    ``newline=False`` the line is returned bare, for a caller that joins lines itself.
    """
    aname = f" {name:<3}" if len(name) < 4 and len(element) == 1 else f"{name:<4}"
    resname = resname[:3] if truncate_resname else resname
    x, y, z = xyz
    return (f"{record:<6}{serial % _SERIAL_WRAP:>5} {aname}{altloc:1}{resname:>3} {chain:1}{resseq:>4}{icode:1}   "
            f"{x:8.3f}{y:8.3f}{z:8.3f}{occ:6.2f}{b:6.2f}          {element:>2}" + ("\n" if newline else ""))


@dataclass(frozen=True)
class Atom:
    """One record for :func:`pdb_text`, without its serial number (the writer numbers the atoms it writes)."""

    name: str
    resname: str
    chain: str
    resseq: int
    xyz: Sequence[float]
    element: str
    record: str = "ATOM"
    occ: float = 1.0
    b: float = 0.0
    altloc: str = " "
    icode: str = " "


def pdb_text(atoms: Iterable[Atom], *, start_serial: int = 1, ter: bool = True, end: bool = True,
             max_resseq: int | None = MAX_RESSEQ, truncate_resname: bool = False) -> str:
    """PDB text of ``atoms``, numbered from ``start_serial`` and closed by ``END`` unless ``end`` is false.

    With ``ter`` a bare ``TER`` line (no serial, as all three predecessors wrote it) ends every run of ``ATOM``
    records: before a ``HETATM`` record, before an ``ATOM`` record of another chain, and after the last atom.
    Serial numbers run on across the ``TER``, so a protein chain and its ligand numbered in one call match
    ``unitpdb.complex_pdb``.

    Raises ``ValueError`` when a residue number exceeds ``max_resseq``; every atom is checked before the first line
    is formatted, so nothing is written. ``max_resseq=None`` writes a wider residue field and shifts the line.
    """
    atoms = list(atoms)
    if max_resseq is not None:
        over = [int(a.resseq) for a in atoms if int(a.resseq) > max_resseq]
        if over:
            raise ValueError(f"residue number {max(over)} does not fit the PDB residue number field "
                             f"(columns 23-26, at most {max_resseq})")
    lines: list[str] = []
    for i, atom in enumerate(atoms):
        lines.append(atom_line(start_serial + i, atom.name, atom.resname, atom.chain, atom.resseq, atom.xyz,
                               atom.element, record=atom.record, occ=atom.occ, b=atom.b, altloc=atom.altloc,
                               icode=atom.icode, truncate_resname=truncate_resname))
        nxt = atoms[i + 1] if i + 1 < len(atoms) else None
        if ter and atom.record == "ATOM" and (nxt is None or nxt.record != "ATOM" or nxt.chain != atom.chain):
            lines.append("TER\n")
    if end:
        lines.append("END\n")
    return "".join(lines)


def write_pdb(dest: str | Path | IO[str], atoms: Iterable[Atom], *, start_serial: int = 1, ter: bool = True,
              end: bool = True, max_resseq: int | None = MAX_RESSEQ, truncate_resname: bool = False) -> None:
    """Write :func:`pdb_text` of ``atoms`` to a path or to an open text handle."""
    text = pdb_text(atoms, start_serial=start_serial, ter=ter, end=end, max_resseq=max_resseq,
                    truncate_resname=truncate_resname)
    if hasattr(dest, "write"):
        dest.write(text)
    else:
        Path(dest).write_text(text)


# ----------------------------------------------------------------------------------------------
# FASTA
# ----------------------------------------------------------------------------------------------

def first_word(header: str) -> str:
    """Record name of a header without its '>': the first whitespace-separated word (``1ABC_A x`` -> ``1ABC_A``)."""
    return header.split()[0]


def uniprot_accession(header: str) -> str:
    """Accession of a UniProt header: its second '|' field (``sp|P1|N_HUMAN x`` -> ``P1``), else its first word."""
    return header.split("|")[1] if "|" in header else header.split()[0]


def _fasta_text(source: str | Path | IO[str]) -> str:
    """Text of a FASTA source: a handle is read, a ``Path`` is read, and a ``str`` is text when it is empty, starts
    with '>' or contains a newline (none of which a path is), a path otherwise."""
    if hasattr(source, "read"):
        return source.read()
    if isinstance(source, Path):
        return source.read_text()
    return source if not source or source.startswith(">") or "\n" in source else Path(source).read_text()


def read_fasta(source: str | Path | IO[str], *, key: Callable[[str], str] = first_word,
               on_duplicate: Literal["raise", "replace"] = "raise") -> dict[str, str]:
    """``{key(header): sequence}`` in file order, from a path, an open handle or FASTA text (see :func:`_fasta_text`).

    ``key`` names the record from its header line without the '>' (:func:`first_word`, or
    :func:`uniprot_accession` for a UniProt download). Sequence lines are stripped and joined, so a wrapped record
    reads like an unwrapped one, blank lines are ignored and a final newline is not needed; so is anything before
    the first header. A repeated key raises ``ValueError``, or with ``on_duplicate="replace"`` keeps the last
    sequence at the position of the first occurrence.
    """
    out: dict[str, str] = {}
    name: str | None = None
    for line in _fasta_text(source).splitlines():
        if line.startswith(">"):
            name = key(line[1:])
            if name in out and on_duplicate == "raise":
                raise ValueError(f"duplicate FASTA record {name!r}")
            out[name] = ""
        elif name is not None:
            out[name] += line.strip()
    return out
