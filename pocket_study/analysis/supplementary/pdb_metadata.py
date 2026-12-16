"""(j) PDB entry metadata for the 45 reference crystals.

Dates come from the RCSB Data API (https://data.rcsb.org/rest/v1/core/entry/{id}). The raw
responses are committed under results/supplementary/pdb_raw/ and are read first, so the
analysis reruns offline; the network is used only for a file that is missing from the cache.
Local mmCIF fields (resolution, collection date, deposition date where present) are kept as
a cross-check. Only public PDB identifiers are sent.

Section j of ``make supplementary``. Reads data/structures/ and the cached RCSB responses in results/supplementary/pdb_raw/. Writes j_pdb_entry_metadata.csv to results/supplementary/.
Run one section alone: ``PYTHONPATH=. python -m analysis.supplementary.run_all --only j``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import gemmi
import pandas as pd

from .common import ROOT, STATES, load_cases_csv, r4, write_csv

RCSB = "https://data.rcsb.org/rest/v1/core/entry/{}"
BOLTZ2_CUTOFF = "2023-06-01"


def fetch_entry(pdb_id: str, cache_dir: Path, offline: bool) -> Dict | None:
    """Metadata of one PDB entry (the public archive of experimental structures) from the cached JSON in ``cache_dir``;
    if absent and not ``offline``, download it from RCSB. Returns None if unavailable.
    """
    cache = cache_dir / f"{pdb_id}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    if offline:
        print(f"[j] {cache.name} is missing and --offline was given; RCSB columns for {pdb_id} will be empty.")
        return None
    import requests  # noqa: WPS433
    try:
        resp = requests.get(RCSB.format(pdb_id), timeout=30, headers={"User-Agent": "pocket-benchmark-audit/1.0"})
    except requests.RequestException as exc:
        print(f"[j] {cache.name} is not cached and the RCSB API is unreachable ({type(exc).__name__}); "
              f"RCSB columns for {pdb_id} will be empty. Restore results/supplementary/pdb_raw/ from git to run offline.")
        return None
    if resp.status_code != 200:
        print(f"[j] RCSB returned HTTP {resp.status_code} for {pdb_id}; RCSB columns for it will be empty.")
        return None
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache.write_text(resp.text)
    return resp.json()


def local_cif_metadata(path: Path) -> Dict:
    """Read experiment method, resolution (angstrom) and dates from the header of a local structure file, for cross-checking RCSB."""
    block = gemmi.cif.read(str(path)).sole_block()
    def fv(tag):
        v = block.find_value(tag)
        return None if v in (None, "?", ".") else v.strip("'\"")
    return {"local_entry_id": fv("_entry.id"), "local_method": fv("_exptl.method"),
            "local_resolution_A": fv("_refine.ls_d_res_high") or fv("_reflns.d_resolution_high"),
            "local_collection_date": fv("_diffrn_detector.pdbx_collection_date"),
            "local_deposition_date": fv("_pdbx_database_status.recvd_initial_deposition_date")}


def run(out_dir: Path, offline: bool = False, cutoff: str = BOLTZ2_CUTOFF) -> Dict:
    """Section j. Tabulate deposition and release dates and resolution of the 45 reference structures, and whether each
    predates ``cutoff`` (the Boltz-2 training-data cutoff date; entries after it cannot be in its training data).
    Writes j_pdb_entry_metadata.csv to ``out_dir``; returns summary counts.
    """
    cache_dir = ROOT / "results" / "supplementary" / "pdb_raw"  # committed cache, independent of --out
    rows = []
    for case in load_cases_csv():
        for state in STATES:
            pdb_id = case[state].upper()
            entry = fetch_entry(pdb_id, cache_dir, offline)
            local = local_cif_metadata(ROOT / "data" / "structures" / f"{pdb_id}.cif.gz")
            row = {"protein": case["gene"], "state": state, "pdb_id": pdb_id, **local}
            if entry:
                acc = entry.get("rcsb_accession_info", {})
                row.update({"rcsb_deposit_date": (acc.get("deposit_date") or "")[:10],
                            "rcsb_initial_release_date": (acc.get("initial_release_date") or "")[:10],
                            "rcsb_revision_date": (acc.get("revision_date") or "")[:10],
                            "rcsb_method": (entry.get("exptl") or [{}])[0].get("method"),
                            "rcsb_resolution_A": (entry.get("rcsb_entry_info", {}).get("resolution_combined") or [None])[0],
                            "rcsb_title": entry.get("struct", {}).get("title")})
            else:
                row.update({"rcsb_deposit_date": None, "rcsb_initial_release_date": None, "rcsb_revision_date": None,
                            "rcsb_method": None, "rcsb_resolution_A": None, "rcsb_title": None})
            rows.append(row)
    df = pd.DataFrame(rows)
    df["released_before_cutoff"] = df["rcsb_initial_release_date"].map(lambda d: (d < cutoff) if d else None)
    df["deposited_before_cutoff"] = df["rcsb_deposit_date"].map(lambda d: (d < cutoff) if d else None)
    write_csv(df, out_dir, "j_pdb_entry_metadata.csv")
    have = df[df.rcsb_initial_release_date.notna()]
    res = pd.to_numeric(df["rcsb_resolution_A"].fillna(df["local_resolution_A"]), errors="coerce")
    return {"cutoff_date": cutoff, "cutoff_note": "Boltz-2 training-set PDB release cutoff as stated in the Boltz-2 preprint; verify against the Boltz-2 preprint before reuse.",
            "n_entries": int(len(df)), "n_with_rcsb_metadata": int(len(have)),
            "n_released_before_cutoff": int(have.released_before_cutoff.sum()),
            "n_deposited_before_cutoff": int(have.deposited_before_cutoff.sum()),
            "post_cutoff_entries": have.loc[~have.released_before_cutoff.astype(bool), ["protein", "state", "pdb_id", "rcsb_deposit_date", "rcsb_initial_release_date", "local_collection_date"]].to_dict(orient="records"),
            "methods": df["rcsb_method"].fillna(df["local_method"]).value_counts().to_dict(),
            "resolution_A": {"min": r4(res.min()), "median": r4(res.median()), "max": r4(res.max())},
            "release_year_range": [have.rcsb_initial_release_date.min()[:4], have.rcsb_initial_release_date.max()[:4]] if len(have) else None,
            "local_vs_rcsb_resolution_max_abs_diff": r4((pd.to_numeric(df.local_resolution_A, errors="coerce") - pd.to_numeric(df.rcsb_resolution_A, errors="coerce")).abs().max())}
