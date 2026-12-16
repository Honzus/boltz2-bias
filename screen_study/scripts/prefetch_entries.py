"""Pre-download every PDBe updated mmCIF that `run_target.py --all` would analyse for one target.

Run on a node with internet before the analysis run, so the run itself only reads the cache. Uses the pipeline's own
`fetch.search_pdb_by_uniprot` (X-ray, >= 1 non-polymer entity) and `fetch.download_updated_cif` (atomic, cached).
Writes a JSON log with the query date and the counts.

    uv run python scripts/prefetch_entries.py --name EXP_MAPK1 --uniprot P28482 \
        --ref-mol2 data/ref/litpcba_ligands/MAPK1/4qte_ligand.mol2 --cache-dir $IFIT/raw --log-dir $IFIT/logs
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from inducedfit import fetch
from inducedfit.config import PATHS
from inducedfit.pipeline import read_mol2_heavy


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--uniprot", required=True)
    ref = ap.add_mutually_exclusive_group()
    ref.add_argument("--ref-ligand", metavar="PDB:COMP")
    ref.add_argument("--ref-mol2", type=Path)
    ap.add_argument("--extra-ids", nargs="*", default=[], help="additional PDB IDs to cache (e.g. apo entries)")
    ap.add_argument("--cache-dir", type=Path, default=PATHS.raw, help=f"mmCIF cache (default: {PATHS.raw})")
    ap.add_argument("--log-dir", type=Path, default=PATHS.logs, help=f"prefetch log (default: {PATHS.logs})")
    ap.add_argument("--workers", type=int, default=8, help="parallel downloads")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    ids = fetch.search_pdb_by_uniprot(args.uniprot)
    n_search = len(ids)
    ref_id = (args.ref_ligand.split(":")[0].upper() if args.ref_ligand
              else read_mol2_heavy(args.ref_mol2)[0] if args.ref_mol2 else None)
    extra = sorted({i.upper() for i in args.extra_ids} | ({ref_id} if ref_id else set()))
    ids = sorted(set(ids) | set(extra))
    todo = [pid for pid in ids if not ((p := args.cache_dir / f"{pid.lower()}_updated.cif.gz").is_file()
                                       and p.stat().st_size > 0)]
    cached = len(ids) - len(todo)

    def get(pid: str) -> tuple[str, str | None]:
        try:
            fetch.download_updated_cif(pid, args.cache_dir)
            return pid, None
        except (requests.RequestException, ValueError) as exc:
            return pid, str(exc)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(get, todo))
    failed = {pid: err for pid, err in results if err}
    downloaded = len(todo) - len(failed)
    rec = {"name": args.name, "uniprot": args.uniprot, "query_date": dt.date.today().isoformat(),
           "n_search": n_search, "extra_ids": extra, "n_total": len(ids), "n_cached_before": cached,
           "n_downloaded": downloaded, "n_failed": len(failed), "failed": failed}
    args.log_dir.mkdir(parents=True, exist_ok=True)
    (args.log_dir / f"prefetch_{args.name}.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: v for k, v in rec.items() if k != "failed"}))


if __name__ == "__main__":
    main()
