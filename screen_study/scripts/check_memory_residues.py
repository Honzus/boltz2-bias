"""Check, on the papers' own structures, the literature residues that were recalled from memory, not taken from the text.

Five literature targets had residues that were recalled rather than read from the paper. They were tagged
[memory] in data/ref/literature_targets.csv until this check replaced the surviving ones with
[structure-checked], which is what that file carries today. The paper text could not be
checked (BACE1, AKR1B1, INHA and PTP1B papers are not open access; the AChE paper's full text is not
retrievable). Instead
each claim is tested on the paper's own PDB entries, with two questions:

* **site:** does the residue touch the paper's ligand? Any heavy atom within ``CONTACT`` Å of a heavy atom of the
  site ligand (the unit the pipeline used, located with ``unitpdb.find_site_ligand``).
* **moves:** does the residue move between the paper's two structures? Both chains are superposed on their common
  Cα by an iterative core fit (``align.kabsch``; residues within 2 Å or the median deviation kept, 4 rounds). The
  per-residue all-atom RMSD is compared with the protein-wide distribution of the same pair (median, p90).

A residue claimed to *move* is supported if its displacement is above the pair's protein-wide p90. A residue claimed
to be a *site* residue is supported if it touches the ligand in at least one of the paper's structures.

Writes reports/tables/literature_memory_check.csv (one row per claimed residue).
Run: uv run python scripts/check_memory_residues.py [--cache-dir $IFIT/raw]
     (--cache-dir defaults to inducedfit.config.PATHS.raw, i.e. $IFIT/raw when IFIT is set)
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from inducedfit import align, fetch, pipeline, unitpdb
from inducedfit.config import PATHS

ROOT = PATHS.root
CONTACT = 4.5


@dataclass(frozen=True)
class Claim:
    target: str
    uniprot: str
    motif: str
    residues: tuple[int, ...]
    kind: str                                   # "moves" or "site"
    ligand_units: tuple[tuple[str, str, str, int], ...]   # (pdb, chain, comp, auth_seq) of the paper's site ligands
    pair: tuple[tuple[str, str], tuple[str, str]] | None  # (pdb, chain) x 2: the paper's structures to compare


# The claims themselves are curated literature, not logic: they live in data/ref/curation/memory_claims.json
# (provenance there and in data/ref/SOURCES.md), in the row order of the written table.
CLAIMS_JSON = ROOT / "data" / "ref" / "curation" / "memory_claims.json"


def load_claims(path: Path = CLAIMS_JSON) -> list[Claim]:
    """The claims of the curation file, in its order (the ``note`` field is background only and is not read)."""
    return [Claim(target=c["target"], uniprot=c["uniprot"], motif=c["motif"], residues=tuple(c["residues"]),
                  kind=c["kind"], ligand_units=tuple(tuple(u) for u in c["ligand_units"]),
                  pair=tuple(tuple(p) for p in c["pair"]) if c["pair"] else None)
            for c in json.loads(Path(path).read_text())["claims"]]


CLAIMS = load_claims()


def contact_residues(atoms: pd.DataFrame, ligand_xyz: np.ndarray, cutoff: float = CONTACT) -> set[int]:
    """UniProt numbers of residues with any heavy atom within ``cutoff`` Å of a ligand heavy atom.

    Inclusive (``<= cutoff``), unlike ``pocket.contact_residues``, which is strict (``< cutoff``); the published
    table is the same either way (no atom of the ten structures sits within 0.001 Å of the cutoff), so the rule
    this script was published with is kept rather than swapped for the pocket one.
    """
    xyz = atoms[["x", "y", "z"]].to_numpy(float)
    d = np.linalg.norm(xyz[:, None] - np.asarray(ligand_xyz, float)[None], axis=2).min(axis=1)
    return {int(r) for r in atoms.loc[d <= cutoff, "unp_num"]}


def residue_displacement(a: pd.DataFrame, b: pd.DataFrame, rounds: int = 4) -> pd.Series:
    """Per-residue all-atom RMSD (Å) of ``b`` onto ``a`` after an iterative Cα core fit; indexed by UniProt number.

    This is its own fit, not ``align.iterative_core``: 4 fixed rounds keeping the residues whose deviation *from
    the reference* is below ``max(2.0, median)``, where the library fit drops on the scatter about the ensemble
    mean (``mean + 2 sd``, capped at 2 Å) until nothing drops. On these pairs the two differ by up to 0.15 Å and
    would flip one published verdict (AKR1B1 126), so the published fit stays.
    """
    ca_a = a[a["atom_name"] == "CA"].set_index("unp_num")[["x", "y", "z"]]
    ca_b = b[b["atom_name"] == "CA"].set_index("unp_num")[["x", "y", "z"]]
    common = ca_a.index.intersection(ca_b.index)
    keep = common
    for _ in range(rounds):
        R, t, _ = align.kabsch(ca_b.loc[keep].to_numpy(float), ca_a.loc[keep].to_numpy(float))
        dev = np.linalg.norm(ca_b.loc[common].to_numpy(float) @ R.T + t - ca_a.loc[common].to_numpy(float), axis=1)
        keep = common[dev < max(2.0, float(np.median(dev)))]
    out = {}
    for r in common:
        A = a[a["unp_num"] == r].set_index("atom_name")[["x", "y", "z"]]
        B = b[b["unp_num"] == r].set_index("atom_name")[["x", "y", "z"]]
        names = A.index.intersection(B.index)
        if len(names):
            diff = A.loc[names].to_numpy(float) - (B.loc[names].to_numpy(float) @ R.T + t)
            out[int(r)] = float(np.sqrt((diff ** 2).sum(axis=1).mean()))
    return pd.Series(out, dtype=float).sort_index()


def verdict(kind: str, touches: bool, disp: float, p90: float) -> str:
    if kind == "site":
        return "supported" if touches else "not supported"
    if not np.isfinite(disp):
        return "not measurable"
    return "supported" if disp > p90 else "not supported"


def _chain(pdb: str, chain: str, unp: str, cache: str):
    entry = pipeline.load_entry(fetch.download_updated_cif(pdb, cache), pdb, unp)
    return entry, next(c for c in entry.chains if c.auth_chain == chain)


def check(claim: Claim, cache: str) -> pd.DataFrame:
    touched: dict[str, set[int]] = {}
    for pdb, chain, comp, seq in claim.ligand_units:
        entry, ch = _chain(pdb, chain, claim.uniprot, cache)
        lig = unitpdb.find_site_ligand(entry.ligands, chain, comp, seq, ch.atoms[["x", "y", "z"]].to_numpy())
        if lig is None:
            raise RuntimeError(f"{claim.target}: {pdb} {comp} {seq} not found")
        touched[f"{pdb}:{comp}"] = contact_residues(ch.atoms, lig.coords)
    disp, med, p90, pair = pd.Series(dtype=float), np.nan, np.nan, ""
    if claim.pair:
        (p1, c1), (p2, c2) = claim.pair
        a, b = _chain(p1, c1, claim.uniprot, cache)[1], _chain(p2, c2, claim.uniprot, cache)[1]
        disp = residue_displacement(a.atoms, b.atoms)
        med, p90, pair = float(disp.median()), float(disp.quantile(0.9)), f"{p1}{c1} vs {p2}{c2}"
    rows = []
    for r in claim.residues:
        hits = [k for k, s in touched.items() if r in s]
        d = float(disp.get(r, np.nan))
        rows.append({"target": claim.target, "motif": claim.motif, "unp_num": r, "claim": claim.kind,
                     "touches_ligand_in": ";".join(hits), "pair": pair, "displacement_A": d,
                     "pair_median_A": med, "pair_p90_A": p90,
                     "verdict": verdict(claim.kind, bool(hits), d, p90)})
    return pd.DataFrame(rows)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cache-dir", default=str(PATHS.raw), help=f"mmCIF cache; default: {PATHS.raw}")
    ap.add_argument("--claims", type=Path, default=CLAIMS_JSON)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "tables" / "literature_memory_check.csv")
    a = ap.parse_args(argv)
    out = pd.concat([check(c, a.cache_dir) for c in load_claims(a.claims)], ignore_index=True)
    path = a.out
    out.to_csv(path, index=False, float_format="%.3f")
    print(out.groupby(["target", "motif", "verdict"]).size().to_string())
    print(path)


if __name__ == "__main__":
    main()
