"""Run the induced-fit pipeline (Steps A–E) for one target and write <out-dir>/<NAME>/.

Examples (from the repository root):

    uv run python scripts/run_target.py --name ABL1_demo --uniprot P00519 --pdb-ids 2HZ4 2HIW 2HYY 3PYY
    uv run python scripts/run_target.py --name EGFR --uniprot P00533 --all --ref-ligand 1M17:AQ4
    uv run python scripts/run_target.py --name ADRB2 --uniprot P07550 --pdb-ids 3P0G 3PDS \\
        --ref-mol2 data/ref/litpcba_ligands/ADRB2/3p0g_ligand.mol2
    uv run python scripts/run_target.py --name VDR --uniprot P11473 --pdb-ids 3A2I 3A2J \
        --global-floor-from results/EXP_*      # targets with < 3 noise pairs borrow a floor pooled over these finished runs

The outputs are listed in docs/PIPELINE_SPEC.md ("Scripts and outputs"); results/<NAME>/run.log records
everything that was dropped and why.

--out-dir and --cache-dir default to inducedfit.config.PATHS, i.e. to $IFIT/results and $IFIT/raw when IFIT names
the data tree and to results/ and data/raw/ inside the checkout when it does not. With IFIT set, that puts a run
beside the published ones, so an existing non-empty <out-dir>/<NAME> stops the run unless --force is passed: the
pipeline writes its outputs in place and would otherwise overwrite them.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from inducedfit.config import PATHS
from inducedfit.pipeline import run_target


def _ref_ligand(value: str) -> tuple[str, str]:
    pdb_id, sep, comp = value.partition(":")
    if not sep or len(pdb_id) != 4 or not comp:
        raise argparse.ArgumentTypeError(f"expected PDB:COMP (e.g. 1M17:AQ4), got {value!r}")
    return pdb_id.upper(), comp.upper()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="output folder name under --out-dir")
    ap.add_argument("--uniprot", required=True, help="UniProt accession of the target, e.g. P00519")
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--pdb-ids", nargs="+", metavar="ID", help="PDB entries to analyse")
    which.add_argument("--all", action="store_true", help="every X-ray entry of the target with a ligand (RCSB search)")
    ref = ap.add_mutually_exclusive_group()
    ref.add_argument("--ref-ligand", type=_ref_ligand, metavar="PDB:COMP",
                     help="ligand defining the site (default: the most common ligand site)")
    ref.add_argument("--ref-mol2", type=Path, metavar="PATH",
                     help="ligand pose (mol2, in its entry's frame; file name starts with the PDB ID) defining the site")
    ap.add_argument("--cutoffs", nargs="+", type=float, default=[4.0, 5.0, 6.0], help="pocket contact cutoffs (Å)")
    ap.add_argument("--site-overlap", type=float, default=2.0,
                    help="a ligand is in the site if it has an atom within this distance (Å) of the reference ligand")
    ap.add_argument("--n-sub", type=int, default=10, help="rarefaction ensemble size")
    ap.add_argument("--n-draws", type=int, default=200, help="rarefaction draws")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--global-floor-from", nargs="+", type=Path, metavar="DIR", default=None,
                    help="finished result folders pooled into the global (cross-target) noise floor, used where "
                         "this target has < 3 noise values (one folder per protein counts; this run's own is "
                         "excluded; e.g. results/EXP_*)")
    ap.add_argument("--apo-pdb-ids", nargs="+", metavar="PDB[:CHAIN]", default=None,
                    help="opt-in: ligand-free chains measured against the holo ensemble on the holo union pocket "
                         "(writes apo_* files; holo outputs unchanged)")
    ap.add_argument("--out-dir", type=Path, default=PATHS.results, help=f"default: {PATHS.results}")
    ap.add_argument("--cache-dir", type=Path, default=PATHS.raw, help=f"default: {PATHS.raw}")
    ap.add_argument("-v", "--verbose", action="store_true", help="also print DEBUG messages (always in run.log)")
    ap.add_argument("--force", action="store_true",
                    help="overwrite an existing non-empty <out-dir>/<NAME> instead of stopping")
    args = ap.parse_args(argv)

    out = args.out_dir / args.name
    if not args.force and out.is_dir() and any(out.iterdir()):
        raise SystemExit(f"{out} exists and is not empty; the pipeline writes its outputs in place. Pass --force "
                         "to overwrite it, or --out-dir / --name to write somewhere else.")

    # The console handler gets its own level: run_target lowers the package logger to DEBUG for run.log.
    console = logging.StreamHandler()
    console.setLevel(logging.DEBUG if args.verbose else logging.INFO)
    logging.basicConfig(level=logging.INFO, handlers=[console], format="%(levelname)s %(name)s: %(message)s")
    summary = run_target(
        args.name, args.uniprot, None if args.all else args.pdb_ids,
        ref_ligand=args.ref_ligand, ref_mol2=args.ref_mol2, cutoffs=args.cutoffs, site_overlap=args.site_overlap,
        n_sub=args.n_sub, n_draws=args.n_draws, seed=args.seed, out_root=args.out_dir, cache_dir=args.cache_dir,
        global_floor_dirs=args.global_floor_from, apo_pdb_ids=args.apo_pdb_ids,
    )
    logging.getLogger("run_target").info("%d units, %d scaffolds; reference unit %s; outputs in %s",
                                         summary["n_units"], summary["n_scaffolds"], summary["reference_unit"],
                                         args.out_dir / args.name)


if __name__ == "__main__":
    main()
