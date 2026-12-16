"""Verify literature-mined induced-fit candidates with code, not memory (Stage 1, Phase 2b).

Input: `data/ref/literature_candidates.json` (the miners' candidates, saved verbatim).
Output: `reports/tables/literature_verification.csv`, one row per candidate x check x item.

Checks (status PASS / FAIL; INFO rows are context and never decide anything):
  doi_resolves            Crossref knows the DOI.
  doi_title_match         Crossref title matches the claimed title (literature.title_matches: difflib ratio >= 0.85
                          after removing the citation note, or claimed = Crossref title + subtitle).
  pdb_exists              every claimed PDB ID exists on RCSB.
  pdb_xray                ... and is an X-ray structure.
  pdb_maps_uniprot        ... and PDBe SIFTS maps it to the candidate's UniProt accession.
  pdb_cites_doi (INFO)    RCSB primary citation of that entry is the candidate DOI (comparator entries may not be).
  ref_ligand_present      the reference ligand's CCD code is a non-polymer entity of its entry.
  ref_ligand_usable       the pipeline can use it: not on the artifact list, >= 5 heavy atoms (ligands.find_ligands).
  n_xray_entries_with_ligand   RCSB X-ray entries with >= 1 non-polymer entity for the UniProt
                               (fetch.search_pdb_by_uniprot). PASS if >= 1; the >= 20 preference is applied later.
  n_distinct_ligands (INFO)    distinct pipeline-usable CCD codes over those entries (artifact list removed,
                               >= 5 heavy atoms): a simple measure of ligand diversity.

Usage: uv run python scripts/verify_literature_targets.py [--candidates JSON] [--out CSV]
       Every check is a live API call (Crossref, RCSB, PDBe), and the `date` column records the day of the run, so
       a re-run reproduces the stored table except for that column.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import sys
from pathlib import Path

import pandas as pd
import requests

from inducedfit import fetch
from inducedfit.ligands import load_artifact_set
from inducedfit.literature import title_matches

ROOT = Path(__file__).resolve().parents[1]
CANDIDATES = ROOT / "data" / "ref" / "literature_candidates.json"
OUT = ROOT / "results" / "tables" / "literature_verification.csv"

CROSSREF = "https://api.crossref.org/works/{doi}"
RCSB_ENTRY = "https://data.rcsb.org/rest/v1/core/entry/{pdb}"
SIFTS = "https://www.ebi.ac.uk/pdbe/api/mappings/uniprot/{pdb}"
HEADERS = {"User-Agent": "inducedfit-literature-check/1.0"}

MIN_HEAVY = 5

_LIGAND_QUERY = """
query($ids: [String!]!) {
  entries(entry_ids: $ids) {
    rcsb_id
    nonpolymer_entities { pdbx_entity_nonpoly { comp_id } }
  }
}"""

_HEAVY_QUERY = """
query($ids: [String!]!) {
  chem_comps(comp_ids: $ids) { chem_comp { id } rcsb_chem_comp_info { atom_count_heavy } }
}"""

log = logging.getLogger("verify_literature")


def get_json(url: str) -> dict | None:
    """GET JSON with the shared retry logic; None on 404 (the thing does not exist).

    ``fetch._request`` and ``fetch._batches`` below are private: the package has no public HTTP helper or GraphQL
    batcher yet, and re-implementing the retry policy here would be a second one.
    """
    try:
        return fetch._request("GET", url, headers=HEADERS).json()
    except requests.HTTPError as exc:
        if exc.response is not None and exc.response.status_code == 404:
            return None
        raise


def entry_ligands(pdb_ids: list[str]) -> dict[str, set[str]]:
    """PDB ID -> set of non-polymer CCD codes (RCSB GraphQL, batched)."""
    out: dict[str, set[str]] = {}
    for batch in fetch._batches(sorted(set(pdb_ids))):
        for e in fetch._graphql(_LIGAND_QUERY, batch)["entries"] or []:
            if e is None:
                continue
            comps = {n["pdbx_entity_nonpoly"]["comp_id"] for n in (e.get("nonpolymer_entities") or [])}
            out[e["rcsb_id"].upper()] = comps
    return out


def heavy_atoms(comps: set[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for batch in fetch._batches(sorted(comps)):
        for c in fetch._graphql(_HEAVY_QUERY, batch)["chem_comps"] or []:
            if c and c.get("rcsb_chem_comp_info"):
                out[c["chem_comp"]["id"]] = c["rcsb_chem_comp_info"]["atom_count_heavy"] or 0
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidates", type=Path, default=CANDIDATES, help=f"default: {CANDIDATES}")
    ap.add_argument("--out", type=Path, default=OUT, help=f"default: {OUT}")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cands = json.loads(args.candidates.read_text())
    artifacts = load_artifact_set()
    today = dt.date.today().isoformat()
    rows: list[dict] = []
    crossref_cache: dict[str, dict | None] = {}
    count_cache: dict[str, list[str]] = {}

    for i, c in enumerate(cands, start=1):
        cid = f"C{i:02d}"
        acc = c["uniprot"]

        def add(check, item, status, value="", detail=""):
            rows.append({"candidate_id": cid, "gene": c["gene"], "uniprot": acc, "doi": c["doi"], "check": check,
                         "item": item, "status": status, "value": value, "detail": detail, "date": today})

        # 1. DOI and title
        doi = c["doi"].strip()
        if doi not in crossref_cache:
            crossref_cache[doi] = get_json(CROSSREF.format(doi=doi))
        cr = crossref_cache[doi]
        if cr is None:
            add("doi_resolves", doi, "FAIL", detail="Crossref 404")
            add("doi_title_match", doi, "FAIL", detail="no Crossref record")
        else:
            msg = cr["message"]
            title = " ".join(msg.get("title") or [""])
            subtitle = " ".join(msg.get("subtitle") or [])
            if subtitle:  # Crossref stores "Title: Subtitle" in two fields
                title = f"{title}: {subtitle}"
            journal = " ".join(msg.get("container-title") or [""])
            year = (msg.get("issued", {}).get("date-parts") or [[None]])[0][0]
            add("doi_resolves", doi, "PASS", value=f"{journal} {year}")
            ok, how = title_matches(c["paper_title"], title)
            add("doi_title_match", doi, "PASS" if ok else "FAIL", value=how, detail=f"Crossref title: {title}")

        # 2. PDB IDs
        pdbs = [p.upper() for p in c["pdb_ids"]]
        ref_pdb, ref_comp = (s.strip().upper() for s in c["ref_ligand"].split(":"))
        if ref_pdb not in pdbs:
            pdbs.append(ref_pdb)
        for pdb in pdbs:
            entry = get_json(RCSB_ENTRY.format(pdb=pdb))
            if entry is None:
                add("pdb_exists", pdb, "FAIL", detail="RCSB 404")
                continue
            add("pdb_exists", pdb, "PASS")
            methods = [m.get("method", "") for m in entry.get("exptl", [])]
            add("pdb_xray", pdb, "PASS" if "X-RAY DIFFRACTION" in methods else "FAIL", value=";".join(methods))
            cit_doi = (entry.get("rcsb_primary_citation") or {}).get("pdbx_database_id_DOI") or ""
            add("pdb_cites_doi", pdb, "INFO", value=str(cit_doi.lower() == doi.lower()), detail=cit_doi)
            sifts = get_json(SIFTS.format(pdb=pdb.lower())) or {}
            accs = sorted((sifts.get(pdb.lower(), {}).get("UniProt") or {}).keys())
            add("pdb_maps_uniprot", pdb, "PASS" if acc in accs else "FAIL", value=";".join(accs))

        # 3. reference ligand
        ligs = entry_ligands([ref_pdb]).get(ref_pdb, set())
        present = ref_comp in ligs
        add("ref_ligand_present", f"{ref_pdb}:{ref_comp}", "PASS" if present else "FAIL",
            value=";".join(sorted(ligs)))
        n_heavy = heavy_atoms({ref_comp}).get(ref_comp, 0)
        usable = present and ref_comp not in artifacts and n_heavy >= MIN_HEAVY
        add("ref_ligand_usable", f"{ref_pdb}:{ref_comp}", "PASS" if usable else "FAIL", value=str(n_heavy),
            detail=f"heavy atoms {n_heavy}; on artifact list: {ref_comp in artifacts}")

        # 4. entry count and ligand diversity
        if acc not in count_cache:
            count_cache[acc] = fetch.search_pdb_by_uniprot(acc, xray_only=True)
        ids = count_cache[acc]
        add("n_xray_entries_with_ligand", acc, "PASS" if ids else "FAIL", value=str(len(ids)))
        all_ligs = entry_ligands(ids)
        comps = set().union(*all_ligs.values()) - artifacts if all_ligs else set()
        heavy = heavy_atoms(comps)
        distinct = sorted(k for k in comps if heavy.get(k, 0) >= MIN_HEAVY)
        add("n_distinct_ligands", acc, "INFO", value=str(len(distinct)),
            detail=f"usable CCD codes over {len(all_ligs)} entries")
        log.info("%s %s done", cid, c["gene"])

    df = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    hard = df[df.status.isin(["PASS", "FAIL"])]
    summary = hard.groupby("candidate_id").status.apply(lambda s: (s == "FAIL").sum())
    log.info("wrote %s (%d rows); candidates with any FAIL: %s", args.out, len(df),
             ", ".join(summary[summary > 0].index) or "none")
    return 0


if __name__ == "__main__":
    sys.exit(main())
