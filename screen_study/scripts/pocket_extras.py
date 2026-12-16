"""Post-hoc pocket measurements on a finished pipeline result: volume, contacts and disorder.

Usage::

    uv run python scripts/pocket_extras.py --result-dir $IFIT/results/EXP_MAPK1 --cache-dir $IFIT/raw [--cutoff 5]
        [--workers 4] [--keep-pdb DIR]

For every unit in ``units.csv`` it reloads the chain and its site ligand from the cached mmCIF, writes a temporary PDB
numbered by UniProt (``inducedfit.unitpdb``) and runs:

* pyKVFinder on the protein alone -> ``volume.csv``, ``volume_summary.json`` (``inducedfit.volume``);
* PLIP on the complex -> ``contacts.csv``, ``contacts_summary.csv``, ``contacts_summary.json`` (``inducedfit.contacts``);
* the observed/missing state of every union-pocket residue -> ``disorder_<cut>.csv`` (``inducedfit.disorder``).

Nothing written by the pipeline is changed. Pair types come from ``pairs.csv``, so every change is shown next to its
noise floor (same-ligand pairs) in the same way as the RMSD metrics.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from inducedfit import contacts, disorder, fetch, noise, pipeline, rules, runs, unitpdb, volume
from inducedfit.config import PATHS

log = logging.getLogger("pocket_extras")


def process_entry(pdb_id: str, rows: list[dict], cache_dir: str | Path, unp_acc: str, residues: list[int],
                  nthreads: int = 1, keep_pdb: str | None = None) -> list[dict]:
    """Measure every unit of one PDB entry. Returns one dict per unit (never raises).

    Deliberately not ``runs.load_unit``: that one raises when the chain or the site ligand is missing, while this
    loop records the miss as a per-unit ``status`` string and still writes the residue states of a unit whose chain
    is present but whose ligand is not (those rows are in ``disorder_<cut>.csv``). It also loads the entry once per
    PDB entry and shares it between that entry's units.
    """
    out = [{"key": r["key"], "status": "ok", "volume": None, "contacts": None, "states": None, "observed": None}
           for r in rows]
    try:
        entry = pipeline.load_entry(fetch.download_updated_cif(pdb_id, cache_dir), pdb_id, unp_acc)
        if entry is None:
            raise ValueError("no target chain")
    except Exception as exc:  # noqa: BLE001 - recorded per unit, the run goes on
        for o in out:
            o["status"] = f"entry load failed: {exc}"
        return out
    chains = {c.auth_chain: c for c in entry.chains}
    for r, o in zip(rows, out):
        chain = chains.get(r["chain"])
        if chain is None:
            o["status"] = "chain not found"
            continue
        o["observed"] = set(chain.observed)
        o["states"] = disorder.residue_states(chain.observed, chain.seqres_range, residues, seqres_unp=chain.seqres_unp)
        lig = unitpdb.find_site_ligand(entry.ligands, r["chain"], r["comp_id"], int(r["lig_auth_seq"]),
                                       chain.atoms[["x", "y", "z"]].to_numpy())
        if lig is None:
            o["status"] = "site ligand not found"
            continue
        elements = unitpdb.ligand_elements(entry.st, lig)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(keep_pdb) if keep_pdb else Path(tmp)
            folder.mkdir(parents=True, exist_ok=True)
            prot, cplx = folder / f"{r['key']}_protein.pdb", folder / f"{r['key']}_complex.pdb"
            try:
                prot.write_text(unitpdb.complex_pdb(chain))
                cplx.write_text(unitpdb.complex_pdb(chain, lig, elements))
            except ValueError as exc:
                o["status"] = str(exc)
                continue
            problems = []
            try:
                o["volume"] = volume.pocket_volume(prot, lig.coords, nthreads=nthreads)
            except Exception as exc:  # noqa: BLE001
                problems.append(f"volume failed: {exc}")
            try:
                o["contacts"] = contacts.plip_contacts(cplx)
            except Exception as exc:  # noqa: BLE001
                problems.append(f"plip failed: {exc}")
            if problems:
                o["status"] = "; ".join(problems)
    return out


def _json(path: Path, obj) -> None:
    # pipeline._jsonable is private and has no public equivalent yet; it is what wrote summary.json, so the
    # numbers in these files are formatted the same way.
    path.write_text(json.dumps(pipeline._jsonable(obj), indent=1) + "\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--result-dir", required=True, type=Path, help=f"one finished run folder, e.g. {PATHS.results}/EXP_MAPK1")
    ap.add_argument("--cache-dir", type=Path, default=PATHS.raw, help=f"mmCIF cache (default: {PATHS.raw})")
    ap.add_argument("--cutoff", type=float, default=5.0, help="union pocket used for disorder (default 5)")
    ap.add_argument("--workers", type=int, default=1, help="processes, one PDB entry per task (max 6)")
    ap.add_argument("--nthreads", type=int, default=1, help="pyKVFinder threads per process")
    ap.add_argument("--keep-pdb", default=None, help="keep the UniProt-numbered PDB files in this folder")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        stream=sys.stdout)
    for noisy in ("inducedfit", "plip"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    d = args.result_dir
    tag = rules.cutoff_tag(args.cutoff)
    units = runs.read_units(d)
    pairs = pd.read_csv(d / "pairs.csv")
    unp_acc = json.loads((d / "summary.json").read_text())["unp_acc"]
    pocket = json.loads((d / f"pocket_union_{tag}.json").read_text())["residues"]
    keys = units["key"].tolist()
    classes = {k: noise.scaffold_class(s, c) for k, s, c in zip(units["key"], units["scaffold"], units["comp_id"])}

    tasks = [(pid, grp.to_dict("records")) for pid, grp in units.groupby("pdb_id", sort=False)]
    workers = max(1, min(args.workers, 6))
    log.info("%s: %d units in %d entries, %d workers", d.name, len(units), len(tasks), workers)
    t0 = time.time()
    results: dict[str, dict] = {}
    common = (args.cache_dir, unp_acc, pocket, args.nthreads, args.keep_pdb)
    if workers == 1:
        done = (process_entry(pid, rows, *common) for pid, rows in tasks)
    else:
        pool = ProcessPoolExecutor(max_workers=workers)
        done = pool.map(process_entry, [p for p, _ in tasks], [r for _, r in tasks],
                        *[[c] * len(tasks) for c in common])
    for n, res in enumerate(done, 1):
        for o in res:
            results[o["key"]] = o
        if n % 20 == 0 or n == len(tasks):
            log.info("entries %d/%d (%.0f s)", n, len(tasks), time.time() - t0)
    if workers > 1:
        pool.shutdown()

    # volume
    vrows = []
    for k in keys:
        o = results[k]
        v = o["volume"] or {"volume_A3": float("nan"), "n_cavity_points": pd.NA, "n_cavities": pd.NA}
        vrows.append({"key": k, **v, "status": o["status"]})
    vol = pd.DataFrame(vrows)
    vol.to_csv(d / "volume.csv", index=False)
    vsum = volume.volume_summary(vol["volume_A3"], pairs)
    vsum["settings"] = {"tool": "pyKVFinder (ligand mode)", "step": volume.STEP, "probe_in": volume.PROBE_IN,
                        "probe_out": volume.PROBE_OUT, "removal_distance": volume.REMOVAL_DISTANCE,
                        "volume_cutoff": volume.VOLUME_CUTOFF, "ligand_cutoff": volume.LIGAND_CUTOFF,
                        "structure": "protein chain without ligand; points within ligand_cutoff of ligand heavy atoms"}
    _json(d / "volume_summary.json", vsum)

    # contacts
    analysed = [k for k in keys if results[k]["contacts"] is not None]
    parts = [results[k]["contacts"].assign(key=k) for k in analysed if len(results[k]["contacts"])]
    con = (pd.concat(parts, ignore_index=True) if parts
           else pd.DataFrame(columns=contacts.CONTACT_COLUMNS + ["key"]))
    con = con[["key"] + contacts.CONTACT_COLUMNS]
    con.to_csv(d / "contacts.csv", index=False)
    observed = {k: results[k]["observed"] for k in keys if results[k]["observed"] is not None}
    contacts.residue_summary(con, analysed, pocket, observed).to_csv(d / "contacts_summary.csv", index=False)
    csum = contacts.switching_summary(con, keys, set(analysed), pairs)
    csum["failed_units"] = [k for k in keys if k not in set(analysed)]
    csum["settings"] = {"tool": "PLIP", "plip_used": True, "union_pocket_cutoff": args.cutoff,
                        "interaction_types": list(contacts.INTERACTION_TYPES)}
    _json(d / "contacts_summary.json", csum)

    # disorder
    states = {k: results[k]["states"] for k in keys if results[k]["states"] is not None}
    comp = dict(zip(units["key"], units["comp_id"]))
    dis = disorder.disorder_table(states, classes, pocket, comp)
    dis.to_csv(d / f"disorder_{tag}.csv", index=False)

    bad = {k: results[k]["status"] for k in keys if results[k]["status"] != "ok"}
    for k, s in bad.items():
        log.warning("%s: %s", k, s)
    log.info("done in %.0f s: %d units, %d with problems", time.time() - t0, len(keys), len(bad))
    log.info("volume median %.0f A^3 (IQR %.0f); |dV| noise p95 %.0f vs diff_scaffold p90 %.0f",
             vsum["median_A3"], vsum["iqr_A3"], vsum["noise_p95"], vsum["signal_p90"])
    jr = csum["jaccard_residue"]
    log.info("contact-set Jaccard: noise median %.2f (p95 %.2f) vs diff_scaffold median %.2f (p90 %.2f)",
             jr["noise_median"], jr["noise_p95"], jr["signal_median"], jr["signal_p90"])
    log.info("disorder: %d/%d pocket residues switch, %d ligand-linked", int(dis["disorder_switch"].sum()),
             len(dis), int(dis["ligand_linked"].sum()))
    return 0


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    sys.exit(main())
