"""Check that files are byte-identical to a committed checksum manifest.

    python -m combined_study.check_reproducible            results: every results/tables/*.csv and
                                                           results/figures/*.svg against results/MANIFEST.sha256
    python -m combined_study.check_reproducible --results-dir DIR
                                                           the same check for the tables and figures in DIR
                                                           (written by `run_all --out-dir DIR`) instead of results/
    python -m combined_study.check_reproducible --inputs   inputs: every file under data/ against data/MANIFEST.sha256
    python -m combined_study.check_reproducible --write    (re)write results/MANIFEST.sha256

Run the first form after `make all` to confirm that the pipeline reproduces the published tables
and figures (`make check-reproducible`). Run the `--inputs` form to confirm that the input data
are intact (`make check-inputs`). Exit status is 1 on any difference.

Reads   the files to check and the manifest (a text file with one checksum per file, see checksums.py).
Writes  nothing, except results/MANIFEST.sha256 with `--write`.

PNG figures are not checked: their bytes depend on the local rsvg-convert version. Only the SVG
files, which are the deterministic source of the PNGs, are hashed. The data manifest is written
by `python -m combined_study.sync_inputs`, not by this script.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from combined_study.checksums import (
    DATA_MANIFEST,
    RESULTS_MANIFEST,
    compare_with_manifest,
    input_files,
    result_files,
    write_manifest,
)
from combined_study.config import StudyPaths

ROOT = StudyPaths.resolve().combined_root


def main() -> None:
    """Compare results (or, with --inputs, the input data) with the manifest; --write rewrites the results manifest."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--inputs", action="store_true", help="check data/ against data/MANIFEST.sha256 instead of the results")
    group.add_argument("--write", action="store_true", help="write results/MANIFEST.sha256 instead of checking it")
    parser.add_argument("--results-dir", type=Path, default=None, metavar="DIR",
                        help="check the tables/ and figures/ in DIR (the --out-dir of run_all) instead of results/")
    args = parser.parse_args()
    if args.results_dir is not None and (args.inputs or args.write):
        parser.error("--results-dir cannot be combined with --inputs or --write")
    results_dir = args.results_dir.resolve() if args.results_dir is not None else None

    manifest_rel = DATA_MANIFEST if args.inputs else RESULTS_MANIFEST
    manifest = ROOT / manifest_rel
    files = input_files(ROOT) if args.inputs else result_files(ROOT, results_dir)

    if args.write:
        n_written = write_manifest(manifest, ROOT, files)
        print(f"wrote {n_written} checksums to {manifest_rel}")
        return
    if not manifest.is_file():
        sys.exit(f"{manifest_rel} not found.")

    differs, missing, unlisted = compare_with_manifest(manifest, ROOT, files, results_dir)
    for label, names in (("DIFFERS", differs), ("MISSING", missing), ("NOT IN MANIFEST", unlisted)):
        for name in names:
            print(f"{label}: {name}")
    n_listed = len(files) - len(unlisted) + len(missing)
    n_same = n_listed - len(differs) - len(missing)
    where = f" (files read from {results_dir})" if results_dir is not None else ""
    print(f"{n_same} of {n_listed} files identical to {manifest_rel}{where}")
    if differs or missing or unlisted:
        sys.exit(1)
    print("all files match")


if __name__ == "__main__":
    main()
