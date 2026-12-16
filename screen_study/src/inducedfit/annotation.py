"""Compare the residues a paper says move with the residues the pipeline flags (Stage 1, Phase 4 annotation check).

Pure helpers, so they can be tested without result folders:

- ``parse_spec``: a short text spec of literature residues (UniProt numbering) into a list of ``LitResidue``;
- ``check_numbering``: residue letters named in the paper vs the UniProt sequence and the pipeline's residue names;
- ``compare``: recall of the literature residues among the pipeline flags (moved at a margin, or ligand-linked
  disorder), the literature residues outside the union pocket, and the pipeline flags the paper does not name;
- ``compress``: ``[1, 2, 3, 7]`` -> ``"1-3,7"`` for readable tables.

Spec grammar (items separated by ``;``)::

    <motif>:<start>-<end>     a range, e.g. "flap:128-138"
    <motif>:<X><num>          a named residue with its one-letter type, e.g. "flap:Y132"
    anchor:<X><num>           a named residue used ONLY for the numbering check (not claimed to move)

A motif or residue whose label contains ``[memory]`` or ``[approx]`` keeps the label, so tables can show it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from inducedfit import pdbio

ANCHOR = "anchor"

#: Three-letter to one-letter residue codes, now :data:`inducedfit.pdbio.THREE_TO_ONE`; kept under the old name.
THREE_TO_ONE = pdbio.THREE_TO_ONE

_RANGE = re.compile(r"^(\d+)\s*-\s*(\d+)$")
_NAMED = re.compile(r"^([A-Z])(\d+)$")
_MUT = re.compile(r"([A-Z])(\d+)([A-Z])")


@dataclass(frozen=True)
class LitResidue:
    unp: int
    motif: str
    expected: str | None = None  # one-letter type named by the paper, if any

    @property
    def is_anchor(self) -> bool:
        return self.motif == ANCHOR


def parse_spec(spec: str) -> list[LitResidue]:
    """Parse a spec (see module docstring). Raises ``ValueError`` on an item it cannot read."""
    out: list[LitResidue] = []
    for item in (s.strip() for s in spec.split(";")):
        if not item:
            continue
        if ":" not in item:
            raise ValueError(f"spec item without a motif label: {item!r}")
        motif, body = (s.strip() for s in item.rsplit(":", 1))
        if m := _RANGE.match(body):
            lo, hi = int(m.group(1)), int(m.group(2))
            if hi < lo:
                raise ValueError(f"empty range: {item!r}")
            out.extend(LitResidue(r, motif) for r in range(lo, hi + 1))
        elif m := _NAMED.match(body):
            out.append(LitResidue(int(m.group(2)), motif, m.group(1)))
        else:
            raise ValueError(f"cannot read spec item: {item!r}")
    return out


def moving_residues(lit: list[LitResidue]) -> list[int]:
    """Sorted distinct residue numbers claimed to move (anchors left out)."""
    return sorted({r.unp for r in lit if not r.is_anchor})


def check_numbering(lit: list[LitResidue], unp_seq: str, resnames: dict[int, str],
                    mutations: dict[int, set[tuple[str, str]]] | None = None) -> pd.DataFrame:
    """One row per named residue: does the paper's letter match UniProt and the pipeline's consensus residue name?

    ``resnames`` maps union-pocket residue numbers to three-letter names (``per_residue_*.csv``); residues outside
    the pocket get ``pipeline_res`` = "" and ``match_pipeline`` = NA. ``mutations`` maps a residue number to the
    (wild type, mutant) letters seen in the ensemble's constructs (``units.csv`` pocket_mutations). A pipeline
    mismatch is ``explained_by_mutation`` when the paper letter is the wild type and the pipeline letter a mutant
    there: the consensus residue name is then the construct mutant, not a numbering offset.
    """
    mutations = mutations or {}
    rows, seen = [], set()
    for r in lit:
        if r.expected is None or (r.unp, r.expected) in seen:
            continue
        seen.add((r.unp, r.expected))
        unp_res = unp_seq[r.unp - 1] if 1 <= r.unp <= len(unp_seq) else ""
        three = resnames.get(r.unp, "")
        pipe = pdbio.one_letter(three, "X" if three else "")
        rows.append({"unp_num": r.unp, "motif": r.motif, "paper_res": r.expected, "unp_res": unp_res,
                     "pipeline_res": pipe, "match_unp": unp_res == r.expected,
                     "match_pipeline": (pipe == r.expected) if pipe else pd.NA,
                     "explained_by_mutation": bool(pipe) and pipe != r.expected
                     and (r.expected, pipe) in mutations.get(r.unp, set())})
    return pd.DataFrame(rows, columns=["unp_num", "motif", "paper_res", "unp_res", "pipeline_res", "match_unp",
                                       "match_pipeline", "explained_by_mutation"])


def numbering_verdict(check: pd.DataFrame) -> str:
    """Short text for the summary table, e.g. "ok: 5/5 UniProt, 3/3 pipeline"."""
    if check.empty:
        return "no named residue types"
    n_unp, k_unp = len(check), int(check["match_unp"].sum())
    pipe = check["match_pipeline"].dropna()
    n_pipe, k_pipe = len(pipe), int(pipe.astype(bool).sum())
    pipe_bad = check["match_pipeline"].isin([False])
    explained = pipe_bad & check["explained_by_mutation"].astype(bool)
    bad = check[~check["match_unp"].astype(bool) | (pipe_bad & ~explained)]
    head = f"{k_unp}/{n_unp} UniProt, {k_pipe}/{n_pipe} pipeline"
    if not bad.empty:
        return "MISMATCH: " + head + "; mismatches " + ",".join(
            f"{r.paper_res}{r.unp_num}(unp {r.unp_res or '-'}, pipe {r.pipeline_res or '-'})" for r in bad.itertuples())
    if explained.any():
        return "ok: " + head + "; consensus resname is the construct mutant at " + ",".join(
            f"{r.paper_res}{r.unp_num}{r.pipeline_res}" for r in check[explained].itertuples())
    return "ok: " + head


def mutation_map(pocket_mutations) -> dict[int, set[tuple[str, str]]]:
    """``units.csv`` pocket_mutations strings ("G12C;C80L") -> {12: {("G", "C")}, 80: {("C", "L")}}."""
    out: dict[int, set[tuple[str, str]]] = {}
    for s in pocket_mutations:
        if not isinstance(s, str):
            continue
        for m in _MUT.finditer(s):
            out.setdefault(int(m.group(2)), set()).add((m.group(1), m.group(3)))
    return out


def flags(per_residue: pd.DataFrame, disorder: pd.DataFrame, margin: float = 1.0) -> pd.DataFrame:
    """Per union-pocket residue: moved at ``margin`` (excess >= margin), the pipeline's ``moved`` column (0.5 Å),
    ``disorder_switch``, ``ligand_linked`` and ``flagged`` = moved at ``margin`` or ligand-linked."""
    d = disorder.set_index("unp_num")
    out = per_residue[["unp_num", "resname", "excess", "moved"]].copy()
    out["moved_margin"] = out["excess"].ge(margin).fillna(False).astype(bool)
    out["moved_col"] = out["moved"].fillna(False).astype(bool)
    for c in ("disorder_switch", "ligand_linked"):
        out[c] = out["unp_num"].map(d[c]).fillna(False).astype(bool)
    for c in ("frac_missing", "n_outside_construct"):
        out[c] = out["unp_num"].map(d[c])
    out["flagged"] = out["moved_margin"] | out["ligand_linked"]
    return out.drop(columns=["moved"]).reset_index(drop=True)


def compare(lit_moving: list[int], fl: pd.DataFrame) -> dict:
    """Recall of the literature's moving residues among pipeline flags (output of ``flags``).

    recall = literature residues flagged (moved at the margin OR ligand-linked) / literature residues in the pocket.
    ``recall`` is NaN when no literature residue is in the pocket.
    """
    pocket = set(fl["unp_num"].astype(int))
    lit = sorted(set(lit_moving))
    in_pocket = [r for r in lit if r in pocket]
    outside = [r for r in lit if r not in pocket]
    f = fl.set_index("unp_num")

    def pick(col: str, among: list[int]) -> list[int]:
        return [r for r in among if bool(f.at[r, col])]

    flagged = pick("flagged", in_pocket)
    all_flagged = sorted(int(r) for r in fl.loc[fl["flagged"], "unp_num"])
    return {
        "n_lit": len(lit), "in_pocket": in_pocket, "outside_pocket": outside,
        "flagged_moved": pick("moved_margin", in_pocket), "flagged_moved_0p5": pick("moved_col", in_pocket),
        "flagged_disorder": pick("ligand_linked", in_pocket), "disorder_switch": pick("disorder_switch", in_pocket),
        "flagged": flagged,
        "recall": len(flagged) / len(in_pocket) if in_pocket else float("nan"),
        "recall_0p5": (len(set(pick("moved_col", in_pocket)) | set(pick("ligand_linked", in_pocket)))
                       / len(in_pocket)) if in_pocket else float("nan"),
        "extra_flagged": [r for r in all_flagged if r not in set(lit)],
        "n_pocket": len(pocket), "n_flagged_pocket": len(all_flagged),
    }


def motif_hits(lit: list[LitResidue], flagged: list[int], pocket: list[int]) -> dict[str, str]:
    """Per motif (anchors left out): "k/n flagged" over its in-pocket residues, or "outside pocket"."""
    fl, pk = set(flagged), set(pocket)
    out: dict[str, str] = {}
    for motif in dict.fromkeys(r.motif for r in lit if not r.is_anchor):
        res = {r.unp for r in lit if r.motif == motif}
        inp = res & pk
        out[motif] = f"{len(inp & fl)}/{len(inp)} flagged" if inp else "outside pocket"
    return out


def compress(nums) -> str:
    """Sorted integers as compact ranges: [1, 2, 3, 7] -> "1-3,7"; empty -> ""."""
    nums = sorted({int(n) for n in nums})
    parts, i = [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        parts.append(str(nums[i]) if i == j else f"{nums[i]}-{nums[j]}")
        i = j + 1
    return ",".join(parts)


def read_fasta(text: str) -> dict[str, str]:
    """UniProt FASTA text -> {accession: sequence} (accession = second ``|`` field of the header).

    :func:`inducedfit.pdbio.read_fasta` keyed by accession; a repeated accession keeps the last sequence at the
    position of the first record, as this reader always has.
    """
    return pdbio.read_fasta(text, key=pdbio.uniprot_accession, on_duplicate="replace")


def restricted_pairs(pairs: pd.DataFrame, keep_signal: np.ndarray) -> pd.DataFrame:
    """``pairs`` with the diff_scaffold (signal) rows limited to ``keep_signal`` (bool, aligned to ``pairs``);
    noise rows are kept, so ``noise.moved_residues`` with a ``fixed_floor`` measures the restricted signal."""
    keep_signal = np.asarray(keep_signal, dtype=bool)
    is_signal = (pairs["pair_type"] == "diff_scaffold").to_numpy()
    return pairs[~is_signal | keep_signal].reset_index(drop=True)
