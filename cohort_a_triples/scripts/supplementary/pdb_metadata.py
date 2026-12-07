"""(j) PDB entry metadata for the 45 reference crystals.

Dates come from the RCSB Data API (https://data.rcsb.org/rest/v1/core/entry/{id}); raw
responses are cached under results/supplementary/pdb_raw/ so the analysis reruns offline.
Local mmCIF fields (resolution, collection date, deposition date where present) are kept as
a cross-check. Only public PDB identifiers are sent.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Dict

import gemmi
import pandas as pd

from .common import ROOT, load_cases_csv, r4, write_csv

RCSB = "https://data.rcsb.org/rest/v1/core/entry/{}"
BOLTZ2_CUTOFF = "2023-06-01"


def fetch_entry(pdb_id: str, cache_dir: Path, offline: bool) -> Dict | None:
    cache = cache_dir / f"{pdb_id}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    if offline:
        return None
    import requests  # noqa: WPS433
    resp = requests.get(RCSB.format(pdb_id), timeout=30, headers={"User-Agent": "pocket-benchmark-audit/1.0"})
    if resp.status_code != 200:
        return None
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache.write_text(resp.text)
    return resp.json()


def local_cif_metadata(path: Path) -> Dict:
    block = gemmi.cif.read(str(path)).sole_block()
    def fv(tag):
        v = block.find_value(tag)
        return None if v in (None, "?", ".") else v.strip("'\"")
    return {"local_entry_id": fv("_entry.id"), "local_method": fv("_exptl.method"),
            "local_resolution_A": fv("_refine.ls_d_res_high") or fv("_reflns.d_resolution_high"),
            "local_collection_date": fv("_diffrn_detector.pdbx_collection_date"),
            "local_deposition_date": fv("_pdbx_database_status.recvd_initial_deposition_date")}


def run(out_dir: Path, offline: bool = False, cutoff: str = BOLTZ2_CUTOFF) -> Dict:
    cache_dir = out_dir / "pdb_raw"
    rows = []
    for case in load_cases_csv():
        for state in ("apo", "A", "B"):
            pdb_id = case[state].upper()
            entry = fetch_entry(pdb_id, cache_dir, offline)
            local = local_cif_metadata(ROOT / "structures" / f"{pdb_id}.cif.gz")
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
    return {"cutoff_date": cutoff, "cutoff_note": "Boltz-2 training-set PDB release cutoff as stated in the Boltz-2 preprint; see AUDIT.md for the citation check.",
            "n_entries": int(len(df)), "n_with_rcsb_metadata": int(len(have)),
            "n_released_before_cutoff": int(have.released_before_cutoff.sum()),
            "n_deposited_before_cutoff": int(have.deposited_before_cutoff.sum()),
            "post_cutoff_entries": have.loc[~have.released_before_cutoff.astype(bool), ["protein", "state", "pdb_id", "rcsb_deposit_date", "rcsb_initial_release_date", "local_collection_date"]].to_dict(orient="records"),
            "methods": df["rcsb_method"].fillna(df["local_method"]).value_counts().to_dict(),
            "resolution_A": {"min": r4(res.min()), "median": r4(res.median()), "max": r4(res.max())},
            "release_year_range": [have.rcsb_initial_release_date.min()[:4], have.rcsb_initial_release_date.max()[:4]] if len(have) else None,
            "local_vs_rcsb_resolution_max_abs_diff": r4((pd.to_numeric(df.local_resolution_A, errors="coerce") - pd.to_numeric(df.rcsb_resolution_A, errors="coerce")).abs().max())}
