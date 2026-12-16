"""Find and download PDB structures of one protein, plus the metadata we filter and stratify on.

Three public services are used (see `docs/PIPELINE_SPEC.md`, "Data sources"):

- **RCSB Search v2** answers "which PDB entries contain this UniProt protein?". We ask for X-ray
  entries only (cryo-EM/NMR models have very different coordinate error) that have at least one
  non-polymer entity, since an entry without any small molecule cannot hold a ligand.
- **RCSB GraphQL** returns per-entry metadata (resolution, space group, unit cell, deposition
  date, title) and the SMILES of chemical components from the Chemical Component Dictionary (CCD).
  Space group and cell matter because two entries in the same crystal form share lattice contacts,
  which makes them look more similar than truly independent structures.
- **PDBe** serves the "updated" mmCIF files. Only these carry the per-atom SIFTS columns that map
  every residue to its UniProt number, which is how residues are compared across entries.

All HTTP goes through `_request`, which retries with exponential backoff on rate limiting (429),
server errors (5xx) and dropped connections.
"""

from __future__ import annotations

import datetime as dt
import gzip
import logging
import os
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import requests

log = logging.getLogger(__name__)

SEARCH_URL = "https://search.rcsb.org/rcsbsearch/v2/query"
GRAPHQL_URL = "https://data.rcsb.org/graphql"
PDBE_CIF_URL = "https://www.ebi.ac.uk/pdbe/entry-files/download/{pdb_lower}_updated.cif.gz"

GRAPHQL_BATCH = 50
TIMEOUT_S = 60
MAX_RETRIES = 6
BACKOFF_BASE_S = 1.0
RETRY_STATUS = {429, 500, 502, 503, 504}
#: Transient network failures. ChunkedEncodingError is a connection dropped mid-body (common on
#: multi-MB downloads); requests does not count it as a ConnectionError, so it is listed separately.
RETRY_EXCEPTIONS = (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError)

METADATA_COLUMNS = [
    "pdb_id", "method", "resolution", "space_group",
    "cell_a", "cell_b", "cell_c", "cell_alpha", "cell_beta", "cell_gamma",
    "deposit_date", "title",
]

_ENTRY_QUERY = """
query($ids: [String!]!) {
  entries(entry_ids: $ids) {
    rcsb_id
    exptl { method }
    rcsb_entry_info { resolution_combined }
    symmetry { space_group_name_H_M }
    cell { length_a length_b length_c angle_alpha angle_beta angle_gamma }
    rcsb_accession_info { deposit_date }
    struct { title }
  }
}"""

_CHEM_COMP_QUERY = """
query($ids: [String!]!) {
  chem_comps(comp_ids: $ids) {
    chem_comp { id }
    rcsb_chem_comp_descriptor { SMILES_stereo SMILES }
  }
}"""


# ----------------------------------------------------------------------------- HTTP
def _request(method: str, url: str, **kwargs) -> requests.Response:
    """Send an HTTP request, retrying transient failures with exponential backoff.

    Retries on 429/5xx and on connection errors, timeouts or bodies cut off mid-transfer, waiting 1, 2, 4, ... s (or the
    server's `Retry-After` when it gives one). Any other HTTP error is raised immediately.
    """
    kwargs.setdefault("timeout", TIMEOUT_S)
    for attempt in range(MAX_RETRIES + 1):
        delay = BACKOFF_BASE_S * 2**attempt
        try:
            resp = requests.request(method, url, **kwargs)
        except RETRY_EXCEPTIONS as exc:
            if attempt == MAX_RETRIES:
                raise
            log.warning("%s %s failed (%s); retrying in %.0f s", method, url, exc, delay)
        else:
            if resp.status_code not in RETRY_STATUS or attempt == MAX_RETRIES:
                resp.raise_for_status()
                return resp
            retry_after = resp.headers.get("Retry-After", "")
            if retry_after.isdigit():
                delay = float(retry_after)
            log.warning("%s %s returned %d; retrying in %.0f s", method, url, resp.status_code, delay)
        time.sleep(delay)
    raise AssertionError("unreachable")


def _graphql(query: str, ids: list[str]) -> dict:
    """Run one GraphQL query with variable `ids` and return its `data` object.

    GraphQL can answer with partial data plus an `errors` list; then the data is used and the
    errors are logged. Errors without any data raise.
    """
    payload = _request("POST", GRAPHQL_URL, json={"query": query, "variables": {"ids": ids}}).json()
    if payload.get("errors"):
        if not payload.get("data"):
            raise RuntimeError(f"RCSB GraphQL error: {payload['errors']}")
        log.warning("RCSB GraphQL returned partial data with errors: %s", payload["errors"])
    return payload["data"]


def _batches(items: list[str], size: int = GRAPHQL_BATCH) -> Iterator[list[str]]:
    for start in range(0, len(items), size):
        yield items[start:start + size]


def _unique_upper(ids: list[str]) -> list[str]:
    """Upper-case and de-duplicate identifiers, keeping their first-seen order."""
    return list(dict.fromkeys(i.strip().upper() for i in ids))


# ----------------------------------------------------------------------------- search
def search_pdb_by_uniprot(acc: str, xray_only: bool = True) -> list[str]:
    """Return the sorted, upper-case IDs of PDB entries containing UniProt `acc`.

    Only entries with at least one non-polymer entity are returned, and with `xray_only` only
    entries whose experimental methods include X-ray diffraction. The query date is logged,
    because the PDB grows weekly and the answer changes over time.
    """
    nodes = [
        _terminal("rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers"
                  ".database_accession", "exact_match", acc),
        _terminal("rcsb_entry_info.nonpolymer_entity_count", "greater", 0),
    ]
    if xray_only:
        nodes.append(_terminal("exptl.method", "exact_match", "X-RAY DIFFRACTION"))
    query = {
        "query": {"type": "group", "logical_operator": "and", "nodes": nodes},
        "return_type": "entry",
        "request_options": {"return_all_hits": True},
    }
    resp = _request("POST", SEARCH_URL, json=query)
    # 204 No Content is how Search v2 says "zero hits".
    ids = [] if resp.status_code == 204 else [hit["identifier"] for hit in resp.json()["result_set"]]
    log.info("RCSB search %s (xray_only=%s) on %s: %d entries", acc, xray_only,
             dt.date.today().isoformat(), len(ids))
    return sorted({i.upper() for i in ids})


def _terminal(attribute: str, operator: str, value) -> dict:
    return {"type": "terminal", "service": "text",
            "parameters": {"attribute": attribute, "operator": operator, "value": value}}


# ----------------------------------------------------------------------------- metadata
def fetch_entry_metadata(pdb_ids: list[str]) -> pd.DataFrame:
    """Fetch per-entry metadata from RCSB GraphQL, 50 entries per request.

    Returns one row per requested ID (upper-cased, de-duplicated, input order) with the columns in
    `METADATA_COLUMNS`. `method` joins multiple experimental methods with "; ". `resolution` is the
    best (smallest) value RCSB reports, in Å. `deposit_date` is a pandas datetime. An entry RCSB
    does not return (e.g. obsoleted) keeps its row with NaN everywhere and a logged warning.
    """
    ids = _unique_upper(pdb_ids)
    found: dict[str, dict] = {}
    for batch in _batches(ids):
        for entry in _graphql(_ENTRY_QUERY, batch)["entries"] or []:
            if entry:
                found[entry["rcsb_id"].upper()] = _metadata_row(entry)
    missing = [i for i in ids if i not in found]
    if missing:
        log.warning("RCSB returned no metadata for %s", ", ".join(missing))
    df = pd.DataFrame([found.get(i, {"pdb_id": i}) for i in ids], columns=METADATA_COLUMNS)
    df["resolution"] = df["resolution"].astype(float)
    df["deposit_date"] = pd.to_datetime(df["deposit_date"])
    return df


def _metadata_row(entry: dict) -> dict:
    """Flatten one GraphQL `entries` record into a metadata row (NaN for absent fields)."""
    cell = entry.get("cell") or {}
    resolutions = (entry.get("rcsb_entry_info") or {}).get("resolution_combined") or []
    deposit = (entry.get("rcsb_accession_info") or {}).get("deposit_date")
    return {
        "pdb_id": entry["rcsb_id"].upper(),
        "method": "; ".join(e["method"] for e in entry.get("exptl") or []) or np.nan,
        "resolution": min(resolutions) if resolutions else np.nan,
        "space_group": (entry.get("symmetry") or {}).get("space_group_name_H_M") or np.nan,
        "cell_a": _num(cell.get("length_a")),
        "cell_b": _num(cell.get("length_b")),
        "cell_c": _num(cell.get("length_c")),
        "cell_alpha": _num(cell.get("angle_alpha")),
        "cell_beta": _num(cell.get("angle_beta")),
        "cell_gamma": _num(cell.get("angle_gamma")),
        "deposit_date": deposit[:10] if deposit else np.nan,
        "title": (entry.get("struct") or {}).get("title") or np.nan,
    }


def _num(value) -> float:
    return np.nan if value is None else float(value)


# ----------------------------------------------------------------------------- coordinates
def download_updated_cif(pdb_id: str, cache_dir: Path | str = "data/raw") -> Path:
    """Return the path of the PDBe updated mmCIF (`{id}_updated.cif.gz`), downloading it if needed.

    An existing cached file is reused without any network access, so re-runs are cheap. The
    download is written to a temporary file in the cache directory, checked to be gzip, and only
    then renamed into place (an atomic operation): an interrupted run never leaves a truncated
    file that a later run would mistake for a valid cache entry.
    """
    pdb_lower = pdb_id.strip().lower()
    cache = Path(cache_dir)
    path = cache / f"{pdb_lower}_updated.cif.gz"
    if path.is_file() and path.stat().st_size > 0:
        return path

    cache.mkdir(parents=True, exist_ok=True)
    resp = _request("GET", PDBE_CIF_URL.format(pdb_lower=pdb_lower))
    if not resp.content.startswith(b"\x1f\x8b"):
        raise ValueError(f"PDBe response for {pdb_id} is not gzip")
    fd, tmp = tempfile.mkstemp(dir=cache, prefix=f".{pdb_lower}_", suffix=".part")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(resp.content)
        with gzip.open(tmp, "rb") as gz:  # fails on a truncated archive
            while gz.read(1 << 20):
                pass
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    log.info("downloaded %s (%d bytes)", path, path.stat().st_size)
    return path


# ----------------------------------------------------------------------------- chemistry
def fetch_ccd_smiles(comp_ids: list[str]) -> dict[str, str]:
    """Map CCD component IDs to SMILES, preferring the stereo-aware SMILES when RCSB has one.

    Components without any SMILES (or unknown to RCSB) are left out of the result and logged.
    """
    ids = _unique_upper(comp_ids)
    smiles: dict[str, str] = {}
    for batch in _batches(ids):
        for comp in _graphql(_CHEM_COMP_QUERY, batch)["chem_comps"] or []:
            if not comp:
                continue
            desc = comp.get("rcsb_chem_comp_descriptor") or {}
            smi = desc.get("SMILES_stereo") or desc.get("SMILES")
            if smi:
                smiles[comp["chem_comp"]["id"].upper()] = smi
    missing = [i for i in ids if i not in smiles]
    if missing:
        log.warning("no CCD SMILES for %s", ", ".join(missing))
    return smiles
