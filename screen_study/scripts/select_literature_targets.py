"""Select up to 12 literature targets from the verified candidates and translate their moving residues to UniProt.

Inputs:  data/ref/literature_candidates.json, data/ref/curation/literature_curation.json (the per-candidate
         curation: tier, family group, moving residues in the paper's numbering and the reference entry),
         results/tables/literature_verification.csv (run scripts/verify_literature_targets.py first).
Outputs: data/ref/literature_targets.csv        the selected set (columns fixed by the Phase 2b task);
         results/tables/literature_selection.csv one row per candidate: decision and reason;
         results/tables/literature_numbering.csv one row per named residue: paper number -> UniProt number,
                                                 and whether the UniProt residue type matches the paper's.

Selection rules, applied in this order (all in code below):
  1. every hard check in the verification table passes;
  2. not a kinase and not an excluded target (already in the PoC/expansion sets);
  3. one candidate per protein (duplicates: keep the one whose residues come from the paper text);
  4. at least MIN_ENTRIES X-ray entries with a non-polymer entity;
  5. rank by evidence tier (written down per candidate in the curation file, with its reason), then by the number of
     distinct pipeline-usable ligands; walk the ranking keeping at most 2 per family group, up to 12 targets.

Numbering: residue tokens in each `spec` are written in the paper's numbering ("L107", spans "104-111"; helix names
are written without a standalone number, e.g. "helix3", so they are not read as residues). They are mapped to UniProt through the
per-residue SIFTS columns of one of the paper's own PDB entries (`ref_pdb`), assuming the paper uses that entry's
author numbering plus `extra_offset` (0 unless stated). The UniProt residue type is then checked against the
UniProt sequence, so a wrong offset shows up as mismatches.

Usage: uv run python scripts/select_literature_targets.py [--cache-dir DIR]
       (--cache-dir defaults to inducedfit.config.PATHS.raw, i.e. $IFIT/raw, or data/raw in the checkout.)
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path

import pandas as pd

from inducedfit import fetch
from inducedfit.config import PATHS
from inducedfit.literature import author_to_unp, cap_per_group, translate_spec
from inducedfit.structure import load_structure

ROOT = Path(__file__).resolve().parents[1]
CANDIDATES = ROOT / "data" / "ref" / "literature_candidates.json"
CURATION_FILE = ROOT / "data" / "ref" / "curation" / "literature_curation.json"
VERIFY = ROOT / "results" / "tables" / "literature_verification.csv"
OUT_TARGETS = ROOT / "data" / "ref" / "literature_targets.csv"
OUT_SELECTION = ROOT / "results" / "tables" / "literature_selection.csv"
OUT_NUMBERING = ROOT / "results" / "tables" / "literature_numbering.csv"
UNIPROT_FASTA = "https://rest.uniprot.org/uniprotkb/{acc}.fasta"

N_TARGETS = 12
CAP_PER_GROUP = 2
MIN_ENTRIES = 20
EXCLUDED = {"ADRB2", "ALDH1A1", "ESR1", "FEN1", "GBA1", "IDH1", "KAT2A", "MAPK1", "MTOR", "FKBP1A", "FKBP12",
            "OPRK1", "PKM", "PPARG", "TP53", "VDR"}

#: Evidence tiers. 1 = backbone (loop/helix/domain) motion named in a source the miner checked (abstract or full
#: text), at the reference ligand's own site, with nothing known that stops the pipeline measuring it.
#: 2 = backbone motion, but with a measurability caveat (motion partly disorder, residues not named, reference
#: site rarely occupied, pocket across two chains, amino-acid ligands). 3 = side-chain-only gating (one or two
#: residues), the weakest test of induced fit for a pocket-level metric.
TIER_TEXT = {1: "backbone motion named in checked text; measurable", 2: "backbone motion with a caveat",
             3: "side-chain gating only"}

#: Per-candidate curation, read from :data:`CURATION_FILE` (keys = candidate index C01..C29 from the candidate JSON
#: order). `group` is the family group used for the cap. Selected-candidate fields: name, spec (paper numbering),
#: ref_pdb (paper entry for SIFTS), extra_offset. The file holds exactly what used to be this dict.
CURATION: dict[str, dict] = json.loads(CURATION_FILE.read_text())

log = logging.getLogger("select_literature")


def uniprot_sequence(acc: str) -> str:
    # Same download as the cached ``scripts/stage2_inputs.uniprot_sequence``; neither can move into the package
    # until ``inducedfit.fetch`` exposes its HTTP helper (``_request``) and a UniProt sequence reader publicly.
    text = fetch._request("GET", UNIPROT_FASTA.format(acc=acc)).text
    return "".join(line.strip() for line in text.splitlines() if not line.startswith(">"))


def offset_note(rows: list[dict], ref_pdb: str, extra: int) -> str:
    offsets = sorted({r["unp_num"] - r["paper_num"] for r in rows})
    n_ok = sum(r["match"] for r in rows)
    not_modelled = [f"{r['paper_res']}{r['paper_num']}" for r in rows if not r["mapped_exactly"]]
    shift = ", ".join(f"{o:+d}" for o in offsets) if offsets else "n/a"
    how = f"author numbering of {ref_pdb}" + (f" {extra:+d}" if extra else "")
    return (f"paper numbering taken as {how}; SIFTS of {ref_pdb} gives UniProt = paper {shift}; "
            f"{n_ok}/{len(rows)} named residues match the UniProt residue type"
            + (f"; not modelled in {ref_pdb} (offset of the nearest modelled residue used): {', '.join(not_modelled)}"
               if not_modelled else ""))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cache-dir", type=Path, default=PATHS.raw, help=f"mmCIF cache (default: {PATHS.raw})")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    cands = {f"C{i:02d}": c for i, c in enumerate(json.loads(CANDIDATES.read_text()), start=1)}
    ver = pd.read_csv(VERIFY)
    assert set(CURATION) == set(cands), "every candidate needs a curation entry"

    sel_rows: list[dict] = []
    eligible: list[tuple[str, int, int]] = []
    for cid, c in cands.items():
        cur = CURATION[cid]
        v = ver[ver.candidate_id == cid]
        n_entries = int(v.loc[v.check == "n_xray_entries_with_ligand", "value"].iloc[0])
        n_ligs = int(v.loc[v.check == "n_distinct_ligands", "value"].iloc[0])
        fails = v[v.status == "FAIL"]
        if not fails.empty:
            reason = "failed checks: " + "; ".join(f"{r.check} {r.item} ({r.value})" for r in fails.itertuples())
        elif re.search(r"\bkinase\b", c["family"], re.I):
            reason = "kinase"
        elif c["gene"].upper() in EXCLUDED:
            reason = "already in the PoC/expansion target set"
        elif "duplicate_of" in cur:
            reason = f"duplicate of {cur['duplicate_of']}: {cur['note']}"
        elif n_entries < MIN_ENTRIES:
            reason = f"only {n_entries} X-ray entries with a non-polymer entity (< {MIN_ENTRIES})"
        else:
            reason = ""
            eligible.append((cid, cur["tier"], n_ligs))
        sel_rows.append({"candidate_id": cid, "gene": c["gene"], "uniprot": c["uniprot"], "doi": c["doi"],
                         "family_group": cur["group"], "tier": cur["tier"], "tier_meaning": TIER_TEXT[cur["tier"]],
                         "n_xray_entries_with_ligand": n_entries, "n_distinct_ligands": n_ligs,
                         "curation_note": cur["note"], "decision": "rejected" if reason else "", "reason": reason})

    ranked = sorted(eligible, key=lambda t: (t[1], -t[2], t[0]))
    kept, dropped = cap_per_group([(cid, CURATION[cid]["group"]) for cid, _, _ in ranked], CAP_PER_GROUP, N_TARGETS)
    sel = pd.DataFrame(sel_rows).set_index("candidate_id")
    for rank, (cid, _, _) in enumerate(ranked, start=1):
        sel.loc[cid, "rank"] = rank
        if cid in kept:
            sel.loc[cid, "decision"] = "selected"
            sel.loc[cid, "reason"] = f"rank {rank} (tier, then ligand diversity)"
        else:
            sel.loc[cid, "decision"] = "rejected"
            sel.loc[cid, "reason"] = f"rank {rank}: {dropped[cid]}"
    if len(kept) < N_TARGETS:
        log.warning("only %d candidates pass; selecting all of them", len(kept))

    # numbering translation for the selected targets
    num_rows: list[dict] = []
    targets: list[dict] = []
    for cid in kept:
        c, cur = cands[cid], CURATION[cid]
        acc, ref_pdb, extra = c["uniprot"], cur["ref_pdb"], cur.get("extra_offset", 0)
        st, sifts = load_structure(fetch.download_updated_cif(ref_pdb, args.cache_dir))
        mapping = author_to_unp(st, sifts, acc)
        if not mapping:
            raise RuntimeError(f"{cid}: {ref_pdb} has no residues mapped to {acc}")
        unp_text, singles = translate_spec(cur["spec"], mapping, extra)
        seq = uniprot_sequence(acc)
        rows = []
        for code, paper_num, unp_num, exact in singles:
            actual = seq[unp_num - 1] if 0 < unp_num <= len(seq) else "?"
            rows.append({"name": cur["name"], "uniprot": acc, "ref_pdb": ref_pdb, "paper_res": code,
                         "paper_num": paper_num, "unp_num": unp_num, "unp_res": actual, "match": actual == code,
                         "mapped_exactly": exact})
        num_rows += rows
        v = ver[ver.candidate_id == cid]
        crossref_title = v.loc[v.check == "doi_title_match", "detail"].iloc[0].removeprefix("Crossref title: ")
        targets.append({
            "name": cur["name"], "protein": c["protein"], "gene": c["gene"], "uniprot": acc, "family": c["family"],
            "family_group": cur["group"], "doi": c["doi"], "paper_title": " ".join(crossref_title.split()),
            "ref_ligand": c["ref_ligand"], "pdb_ids_paper": ";".join(c["pdb_ids"]),
            "n_xray_entries_with_ligand": int(sel.loc[cid, "n_xray_entries_with_ligand"]),
            "moving_residues_paper": (f"({cur['paper_label']}) " if "paper_label" in cur else "") + cur["spec"],
            "moving_residues_unp": unp_text,
            "numbering_offset_note": offset_note(rows, ref_pdb, extra) + (f"; {cur['fix']}" if "fix" in cur else ""),
            "trigger": c["trigger"],
            "why_selected": f"tier {cur['tier']} ({TIER_TEXT[cur['tier']]}): {cur['note']}; "
                            f"{int(sel.loc[cid, 'n_distinct_ligands'])} distinct usable ligands in "
                            f"{int(sel.loc[cid, 'n_xray_entries_with_ligand'])} X-ray entries",
        })
        log.info("%s %s: %s", cid, cur["name"], targets[-1]["numbering_offset_note"])

    OUT_TARGETS.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(targets).to_csv(OUT_TARGETS, index=False)
    sel.reset_index().to_csv(OUT_SELECTION, index=False)
    pd.DataFrame(num_rows).drop_duplicates().to_csv(OUT_NUMBERING, index=False)
    log.info("selected %d: %s", len(kept), ", ".join(CURATION[c]["name"] for c in kept))
    return 0


if __name__ == "__main__":
    sys.exit(main())
