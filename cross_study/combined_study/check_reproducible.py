"""Check that files are byte-identical to a committed checksum manifest.

    python -m combined_study.check_reproducible            results: every results/tables/*.csv and
                                                           results/figures/*.svg against results/MANIFEST.sha256
    python -m combined_study.check_reproducible --results-dir DIR
                                                           the same check for the tables and figures in DIR
                                                           (written by `run_all --out-dir DIR`) instead of results/
    python -m combined_study.check_reproducible --rebuild  run the whole pipeline into a new temporary directory,
                                                           check the files written there, then delete the directory
    python -m combined_study.check_reproducible --inputs   inputs: every file under data/ against data/MANIFEST.sha256
    python -m combined_study.check_reproducible --write    (re)write results/MANIFEST.sha256

Run the first form after `make all` to confirm that the pipeline reproduces the published tables
and figures (`make check-reproducible`). The first form only hashes the files that are in
results/; on a fresh clone it passes without anything having been rebuilt. The `--rebuild` form
(`make reproduce`) is the check that the pipeline really regenerates every file: it starts from
an empty directory and does not touch results/. Run the `--inputs` form to confirm that the
input data are intact (`make check-inputs`). Exit status is 1 on any difference.

One exception to "byte-identical". Two tables are written at full floating-point precision
(FULL_PRECISION_TABLES below). Their last digits depend on the linear-algebra kernel that numpy
picks for the CPU (OpenBLAS), so on another machine they can differ from the manifest by about
1e-14. If one of these two files differs in bytes, it is compared with the committed copy number
by number. If every text and integer cell is equal and every decimal number agrees to within
FLOAT_RELATIVE_TOLERANCE, the file is reported as "NUMERICALLY EQUAL, bytes differ" and does
not count as a failure. Every other file must match byte for byte.

Reads   the files to check and the manifest (a text file with one checksum per file, see checksums.py).
Writes  nothing, except results/MANIFEST.sha256 with `--write`, and with `--rebuild` a temporary
        directory that is deleted again.

PNG figures are not checked: their bytes depend on the local rsvg-convert version. Only the SVG
files, which are the deterministic source of the PNGs, are hashed. The data manifest is written
by `python -m combined_study.sync_inputs`, not by this script.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from combined_study.checksums import (
    DATA_MANIFEST,
    RESULTS_MANIFEST,
    compare_with_manifest,
    file_on_disk,
    input_files,
    read_manifest,
    result_files,
    write_manifest,
)
from combined_study.config import StudyPaths

ROOT = StudyPaths.resolve().combined_root

# The two tables that are written with every digit of their floating-point numbers (the other
# tables are rounded to 3 or 4 decimals when they are built). The names are those of
# run_all.FEATURES_CSV and warning_evaluation.OOF_PREDICTIONS_CSV.
FULL_PRECISION_TABLES = (
    "results/tables/t6_bound300_physics_features.csv",
    "results/tables/bound300_oof_predictions.csv",
)
# Two decimal numbers count as equal if they differ by less than this fraction of their size
# (or by less than FLOAT_ABSOLUTE_TOLERANCE, for numbers near zero). The differences seen
# between OpenBLAS kernels are about 1e-14.
FLOAT_RELATIVE_TOLERANCE = 1e-9
FLOAT_ABSOLUTE_TOLERANCE = 1e-12


def committed_copy(rel: str, expected_digest: str, results_dir: Optional[Path]) -> Optional[bytes]:
    """The bytes of the file `rel` as the manifest describes it, or None if no such copy can be found.

    Looked for in two places: results/ in the repository (only when another directory is being
    checked), and the last git commit. A copy is used only if its checksum is the one in the manifest.
    """
    candidates: List[bytes] = []
    if results_dir is not None and (ROOT / rel).is_file():
        candidates.append((ROOT / rel).read_bytes())
    try:
        shown = subprocess.run(["git", "-C", str(ROOT), "show", f"HEAD:{rel}"], capture_output=True, check=True)
        candidates.append(shown.stdout)
    except (OSError, subprocess.CalledProcessError):
        pass  # no git, or not a git checkout, or the file is not committed
    for content in candidates:
        if hashlib.sha256(content).hexdigest() == expected_digest:
            return content
    return None


def numerically_equal(new_csv: bytes, committed_csv: bytes) -> bool:
    """True if two CSV tables hold the same values, allowing only tiny differences in decimal numbers.

    Same columns in the same order and the same number of rows. Columns of decimal numbers must
    agree to within the two tolerances above, with empty cells in the same places. Every other
    column (text, integers) must be exactly equal.
    """
    new = pd.read_csv(io.BytesIO(new_csv), float_precision="round_trip")
    committed = pd.read_csv(io.BytesIO(committed_csv), float_precision="round_trip")
    if list(new.columns) != list(committed.columns) or len(new) != len(committed):
        return False
    for column in committed.columns:
        if pd.api.types.is_float_dtype(committed[column]) and pd.api.types.is_float_dtype(new[column]):
            same = np.allclose(new[column], committed[column], rtol=FLOAT_RELATIVE_TOLERANCE,
                               atol=FLOAT_ABSOLUTE_TOLERANCE, equal_nan=True)
        else:
            same = new[column].equals(committed[column])
        if not same:
            return False
    return True


def split_off_float_noise(differs: List[str], manifest: Path, results_dir: Optional[Path]) -> Tuple[List[str], List[str]]:
    """Split the files that differ in bytes into (really different, numerically equal).

    Only the FULL_PRECISION_TABLES can be numerically equal, and only if their committed copy is at hand.
    """
    expected = read_manifest(manifest)
    really_different: List[str] = []
    only_float_noise: List[str] = []
    for rel in differs:
        committed = committed_copy(rel, expected[rel], results_dir) if rel in FULL_PRECISION_TABLES else None
        if committed is not None and numerically_equal(file_on_disk(ROOT, rel, results_dir).read_bytes(), committed):
            only_float_noise.append(rel)
        else:
            really_different.append(rel)
    return really_different, only_float_noise


def check_against_manifest(check_inputs: bool, results_dir: Optional[Path]) -> bool:
    """Compare the inputs or the results with their manifest, print what differs, and return True if all is well."""
    manifest_rel = DATA_MANIFEST if check_inputs else RESULTS_MANIFEST
    manifest = ROOT / manifest_rel
    if not manifest.is_file():
        sys.exit(f"{manifest_rel} not found.")
    files = input_files(ROOT) if check_inputs else result_files(ROOT, results_dir)

    differs, missing, unlisted = compare_with_manifest(manifest, ROOT, files, results_dir)
    n_listed = len(files) - len(unlisted) + len(missing)
    n_same = n_listed - len(differs) - len(missing)
    float_noise: List[str] = []
    if not check_inputs:
        differs, float_noise = split_off_float_noise(differs, manifest, results_dir)
    for label, names in (
        ("DIFFERS", differs),
        ("MISSING", missing),
        ("NOT IN MANIFEST", unlisted),
        ("NUMERICALLY EQUAL, bytes differ (floating-point noise, e.g. another BLAS kernel)", float_noise),
    ):
        for name in names:
            print(f"{label}: {name}")
    where = f" (files read from {results_dir})" if results_dir is not None else ""
    print(f"{n_same} of {n_listed} files identical to {manifest_rel}{where}")
    if differs or missing or unlisted:
        return False
    if float_noise:
        print(f"the other {len(float_noise)} are numerically equal to the committed files (see README.md section 8)")
    else:
        print("all files match")
    return True


def main() -> None:
    """Compare results (or, with --inputs, the input data) with the manifest; --write rewrites the results manifest."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--inputs", action="store_true", help="check data/ against data/MANIFEST.sha256 instead of the results")
    group.add_argument("--write", action="store_true", help="write results/MANIFEST.sha256 instead of checking it")
    group.add_argument("--rebuild", action="store_true",
                       help="run the whole pipeline into a new temporary directory and check the files written there")
    parser.add_argument("--results-dir", type=Path, default=None, metavar="DIR",
                        help="check the tables/ and figures/ in DIR (the --out-dir of run_all) instead of results/")
    args = parser.parse_args()
    if args.results_dir is not None and (args.inputs or args.write or args.rebuild):
        parser.error("--results-dir cannot be combined with --inputs, --write or --rebuild")

    if args.write:
        n_written = write_manifest(ROOT / RESULTS_MANIFEST, ROOT, result_files(ROOT))
        print(f"wrote {n_written} checksums to {RESULTS_MANIFEST}")
        return
    if args.rebuild:
        # The directory and everything in it is deleted when the `with` block ends.
        with tempfile.TemporaryDirectory(prefix="combined_study_rebuild_") as rebuilt:
            pipeline = subprocess.run([sys.executable, "-m", "combined_study.run_all", "--out-dir", rebuilt], cwd=ROOT)
            if pipeline.returncode != 0:
                sys.exit("the pipeline failed, so there is nothing to compare")
            all_well = check_against_manifest(check_inputs=False, results_dir=Path(rebuilt).resolve())
    else:
        results_dir = args.results_dir.resolve() if args.results_dir is not None else None
        all_well = check_against_manifest(args.inputs, results_dir)
    if not all_well:
        sys.exit(1)


if __name__ == "__main__":
    main()
