"""Small helpers for checking literature-mined induced-fit targets (Stage 1, Phase 2b).

The network checks live in `scripts/verify_literature_targets.py`; this module holds the pure parts so they can be
tested without the internet:

- comparing a claimed paper title with the title Crossref returns;
- translating residue numbers from a paper's numbering to UniProt numbering through a per-residue SIFTS map;
- picking targets in rank order with at most N per family group.

Residue numbering for later stages
----------------------------------
:func:`author_to_unp` (author residue number -> UniProt number for one chain, from a PDBe SIFTS map) and
:func:`map_number` (one number through that map, with a flag for an inexact, offset-based answer) are the
numbering helpers a co-folding stage needs: a predictor reports residues in the numbering of the structure it
was given, and every number in this benchmark is a UniProt number. They are public here and stay here; a
numbering module of their own is Stage 3's call to make, not this one's.
"""

from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher

import gemmi

from inducedfit.structure import SiftsMap

#: Two titles count as the same paper at or above this similarity (difflib ratio on normalised text).
TITLE_MATCH_MIN = 0.85

_GREEK = {"α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "κ": "kappa", "π": "pi", "Å": "a", "å": "a"}
_YEAR_PAREN = re.compile(r"\s*\([^()]*\b(19|20)\d\d\)\s*$")
_TAG = re.compile(r"<[^>]+>")


# ----------------------------------------------------------------------------- titles
def strip_citation_suffix(title: str) -> str:
    """Drop a trailing "(Author et al., Journal 2004)" note that the miners appended to the title."""
    return _YEAR_PAREN.sub("", title).strip()


def normalize_title(title: str) -> str:
    """Lower-case, spell out Greek letters, drop HTML/MathML tags and punctuation, collapse spaces."""
    text = _TAG.sub(" ", title)
    for char, word in _GREEK.items():
        text = text.replace(char, f" {word} ")
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    text = re.sub(r"[^a-z0-9]+", " ", text.lower())
    return " ".join(text.split())


def title_similarity(claimed: str, actual: str) -> float:
    """Similarity (0-1) of a claimed title (citation suffix removed) and the real one, after normalising both.

    The miners sometimes shorten a word ("RORgt" for "RORγt"); a ratio, not equality, absorbs that.
    """
    a = normalize_title(strip_citation_suffix(claimed))
    b = normalize_title(actual)
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b).ratio()


def title_matches(claimed: str, actual: str) -> tuple[bool, str]:
    """Decide whether a claimed title names the same paper as the Crossref title; returns (match, how).

    A match is either a similarity >= `TITLE_MATCH_MIN`, or the claimed title starting with the whole Crossref title
    (Crossref sometimes stores only the main title and drops the subtitle) when that title has >= 6 words.
    """
    sim = title_similarity(claimed, actual)
    if sim >= TITLE_MATCH_MIN:
        return True, f"similarity {sim:.2f}"
    a, b = normalize_title(strip_citation_suffix(claimed)), normalize_title(actual)
    if len(b.split()) >= 6 and a.startswith(b + " "):
        return True, f"similarity {sim:.2f}; claimed title = Crossref title + subtitle"
    return False, f"similarity {sim:.2f}"


# ----------------------------------------------------------------------------- numbering
def author_to_unp(st: gemmi.Structure, sifts: SiftsMap, unp_acc: str, auth_chain: str | None = None
                  ) -> dict[int, int]:
    """Map author residue number -> UniProt number for the modelled residues of one chain of `unp_acc`.

    Uses the per-residue SIFTS map of a PDBe updated mmCIF (`structure.load_structure`). With `auth_chain` None, the
    first chain that maps to `unp_acc` is used. Residues with insertion codes are skipped (they have no unique
    author number).
    """
    for chain in st[0]:
        if auth_chain is not None and chain.name != auth_chain:
            continue
        mapping: dict[int, int] = {}
        for res in chain:
            sr = sifts.get((res.subchain, res.label_seq)) if res.label_seq is not None else None
            if sr is None or sr.unp_acc != unp_acc or res.seqid.icode.strip():
                continue
            mapping.setdefault(res.seqid.num, sr.unp_num)
        if mapping:
            return mapping
    return {}


def map_number(num: int, mapping: dict[int, int]) -> tuple[int, bool]:
    """Translate one author number to UniProt; returns (unp_number, exact).

    A number not modelled in the entry (disordered or outside the construct) gets the offset of the nearest
    modelled residue, and `exact` is False so the caller can say so.
    """
    if num in mapping:
        return mapping[num], True
    if not mapping:
        raise ValueError("empty author->UniProt mapping")
    nearest = min(mapping, key=lambda k: (abs(k - num), k))
    return num + (mapping[nearest] - nearest), False


_TOKEN = re.compile(r"(?<![A-Za-z0-9])([A-Z]?)(\d+)(?:-(\d+))?(?![A-Za-z0-9])")


def translate_spec(spec: str, mapping: dict[int, int], extra_offset: int = 0
                   ) -> tuple[str, list[tuple[str, int, int, bool]]]:
    """Translate every residue token in `spec` to UniProt numbering.

    `spec` is free text in which residues are written as one-letter code + number ("L107") and spans as
    "100-124". Each number is first shifted by `extra_offset` (paper numbering -> author numbering of the reference
    entry; 0 when they are the same) and then mapped with `map_number`. Returns the rewritten text and, for every
    single residue with a one-letter code, (code, paper_number, unp_number, exact) so identities can be checked.
    """
    singles: list[tuple[str, int, int, bool]] = []

    def repl(m: re.Match) -> str:
        code, start, end = m.group(1), int(m.group(2)), m.group(3)
        u_start, exact = map_number(start + extra_offset, mapping)
        if end is None:
            if code:
                singles.append((code, start, u_start, exact))
            return f"{code}{u_start}"
        u_end, _ = map_number(int(end) + extra_offset, mapping)
        return f"{code}{u_start}-{u_end}"

    return _TOKEN.sub(repl, spec), singles


# ----------------------------------------------------------------------------- selection
def cap_per_group(ranked: list[tuple[str, str]], cap: int, n_max: int) -> tuple[list[str], dict[str, str]]:
    """Walk `ranked` (name, group) best first; keep a name unless its group already has `cap` names or `n_max`
    names are kept. Returns (kept names, {dropped name: reason})."""
    kept: list[str] = []
    dropped: dict[str, str] = {}
    per_group: dict[str, int] = {}
    for name, group in ranked:
        if len(kept) >= n_max:
            dropped[name] = f"set already has {n_max} targets"
        elif per_group.get(group, 0) >= cap:
            dropped[name] = f"family group '{group}' already has {cap} targets"
        else:
            kept.append(name)
            per_group[group] = per_group.get(group, 0) + 1
    return kept, dropped
