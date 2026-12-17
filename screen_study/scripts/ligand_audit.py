"""Which non-artifact molecules did the ligand size rule throw away?

The positive ligand selection (``inducedfit.ligands.find_ligands``) drops a molecule with fewer than 5 heavy atoms or
fewer than 2 carbons, after the artifact list has already removed buffers and cryo-protectants. Each drop is logged at
DEBUG level as ``<PDB>: <COMP> <chain><seq> too small (<n> heavy, <n> C)`` in the run's ``run.log``. This script tallies
those lines over every ``run.log`` under the given result roots, so we can check that only ions were lost and no
organic fragment (>= 2 carbons) that could be a real fragment hit.

Usage::

    uv run python scripts/ligand_audit.py [--results-root $IFIT/results [results ...]] [--out results/tables/ligand_audit.csv]

Both paths default to inducedfit.config.PATHS, i.e. to $IFIT/results when IFIT is set.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

from inducedfit.config import PATHS, require

TOO_SMALL = re.compile(r"inducedfit\.ligands: (?P<pdb>\w+): (?P<comp>\S+) (?P<res>\S+) too small "
                       r"\((?P<heavy>\d+) heavy, (?P<carbons>\d+) C\)")
ORGANIC_MIN_C = 2
COLUMNS = ["comp_id", "n_instances", "n_entries", "n_runs", "heavy_atoms", "carbons", "organic", "runs", "example_entries"]


def parse_log(path: Path) -> tuple[list[dict], bool]:
    """``(drops, has_debug)``: one dict per "too small" line, and whether the log holds DEBUG lines at all (a log
    without them cannot show drops, so a zero count there means "not recorded", not "none dropped")."""
    drops, has_debug = [], False
    with open(path, errors="replace") as fh:
        for line in fh:
            if " DEBUG " in line:
                has_debug = True
            m = TOO_SMALL.search(line)
            if m:
                drops.append({"run": path.parent.name, "pdb_id": m["pdb"], "comp_id": m["comp"],
                              "heavy": int(m["heavy"]), "carbons": int(m["carbons"])})
    return drops, has_debug


def tally(drops: list[dict]) -> pd.DataFrame:
    """One row per comp_id (``COLUMNS``), most frequent first. Size columns show the range seen, e.g. ``"1"``/``"3-4"``."""
    if not drops:
        return pd.DataFrame(columns=COLUMNS)
    df = pd.DataFrame(drops)

    def rng(s: pd.Series) -> str:
        return f"{s.min()}" if s.min() == s.max() else f"{s.min()}-{s.max()}"

    rows = []
    for comp, g in df.groupby("comp_id"):
        rows.append({"comp_id": comp, "n_instances": len(g), "n_entries": g["pdb_id"].nunique(),
                     "n_runs": g["run"].nunique(), "heavy_atoms": rng(g["heavy"]), "carbons": rng(g["carbons"]),
                     "organic": bool((g["carbons"] >= ORGANIC_MIN_C).any()),
                     "runs": ";".join(sorted(g["run"].unique())),
                     "example_entries": ";".join(sorted(g["pdb_id"].unique())[:5])})
    return pd.DataFrame(rows, columns=COLUMNS).sort_values(["n_instances", "comp_id"], ascending=[False, True])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-root", nargs="+", type=Path, default=[PATHS.results],
                    help=f"default: {PATHS.results}")
    ap.add_argument("--out", type=Path, default=PATHS.root / "results" / "tables" / "ligand_audit.csv")
    args = ap.parse_args(argv)
    # Without the run folders every tally would be empty, and --out is a committed table.
    for root in args.results_root:
        require(root, "results-root")

    drops, no_debug, logs = [], [], []
    for root in args.results_root:
        for log in sorted(root.glob("*/run.log")):
            d, has_debug = parse_log(log)
            logs.append(log)
            drops += d
            if not has_debug:
                no_debug.append(str(log))
    table = tally(drops)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)

    print(f"scanned {len(logs)} run.log files; {len(drops)} molecules dropped as too small; wrote {args.out}")
    if no_debug:
        print("WARNING: no DEBUG lines (drops not recorded) in: " + ", ".join(no_debug))
    print(table[["comp_id", "n_instances", "n_entries", "heavy_atoms", "carbons", "organic"]].to_string(index=False))
    organic = table.loc[table["organic"], "comp_id"].tolist()
    if organic:
        print(f"organic fragments (>= {ORGANIC_MIN_C} C) dropped by the size rule: {', '.join(organic)}")
    else:
        print(f"no organic fragment (>= {ORGANIC_MIN_C} C) was dropped by the size rule")
    return 0


if __name__ == "__main__":
    sys.exit(main())
