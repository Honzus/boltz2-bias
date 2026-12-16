"""Set 2 (Part 3 of the plan): one row per literature-mined target and kinase-reference run.

Reads finished result folders only (made by scripts/run_expansion.sh, the same unchanged pipeline as the LIT-PCBA
set) plus the run's logs ($IFIT/logs/<NAME>.out / .time, prefetch_<NAME>.json, pocket_extras_<NAME>.log).
Default setting for every number: core frame, 5 A union pocket, all-atom pocket RMSD.

Columns (same as reports/tables/set1_litpcba_runs.csv, then set-2 extras):
  target, folder, uniprot, status (ok | failed | skipped), error, n_search_hits, n_units, n_entries, n_scaffolds
  (scaffold classes), n_noise_pairs (same entry + same ligand, finite), core_converged, n_core, wall_time,
  peak_rss_gb, sf_all (median signal / median noise), n_moved (residues with excess >= 1.0 A), analysable, reason,
  family, set_role (literature | kinase_reference),
  noise_median_all, signal_median_all, sf_boot_p025, sf_boot_p975 (entry bootstrap), n_drop (DROP lines in run.log), drop_tally (by reason),
  extras_status, ref_ligand, go (rule a and rule b).

Diversity filter (identical for both sets): analysable = >= 5 scaffold classes AND >= 3 own noise pairs.
Go/no-go rule (post hoc): (a) entry-bootstrap 2.5th pct of S/F > 1 and (b) >= 3 residues with excess >= 1.0 A.

Run: uv run python scripts/set2_literature_table.py [--results $IFIT/results] [--logs $IFIT/logs]
     (every path defaults to inducedfit.config.PATHS, i.e. $IFIT when it is set)
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from inducedfit import floors, noise, rules
from inducedfit.config import PATHS, require

ROOT = PATHS.root
CUT = rules.cutoff_tag()
# Diversity filter and go/no-go rule: the one definition in inducedfit.rules (the names stay, so that the columns
# and the reason texts below read as before).
MIN_SCAFFOLDS, MIN_NOISE_PAIRS = rules.MIN_SCAFFOLDS, rules.MIN_NOISE_PAIRS
MOVED_MARGIN = rules.MARGIN                    # margin of the n_moved column; the rule itself is rules.go_rule
N_BOOT, SEED = rules.N_BOOT, rules.STAGE1_SEED

COLUMNS = ["target", "folder", "uniprot", "status", "error", "n_search_hits", "n_units", "n_entries", "n_scaffolds",
           "n_noise_pairs", "core_converged", "n_core", "wall_time", "peak_rss_gb", "sf_all", "n_moved", "analysable",
           "reason", "family", "set_role", "noise_median_all", "signal_median_all", "sf_boot_p025", "sf_boot_p975",
           "n_drop", "drop_tally", "extras_status", "ref_ligand", "go"]

# kinase reference runs: target, folder, uniprot, reference ligand (curated, see the file's row in
# data/ref/SOURCES.md). They are not read from inducedfit.targets, because that registry's own accession table
# (reports/tables/cmp_targets.csv) is written downstream of this run table.
KINASE_REFS_CSV = PATHS.root / "data" / "ref" / "curation" / "kinase_references.csv"


def load_kinase_refs(path: Path = KINASE_REFS_CSV) -> list[tuple[str, str, str, str]]:
    """(target, folder, uniprot, reference ligand) per kinase reference run, in file order."""
    with open(path, newline="") as fh:
        return [(r["target"], r["folder"], r["uniprot"], r["ref_ligand"]) for r in csv.DictReader(fh)]


def analysable(n_scaffolds: int | None, n_noise_pairs: int | None) -> tuple[bool, str]:
    """The diversity filter (``rules.diversity_ok``). Returns (passes, reason text, empty when it passes)."""
    why = []
    if not (n_scaffolds is not None and n_scaffolds >= MIN_SCAFFOLDS):
        why.append(f"{n_scaffolds} scaffold classes < {MIN_SCAFFOLDS}")
    if not (n_noise_pairs is not None and n_noise_pairs >= MIN_NOISE_PAIRS):
        why.append(f"{n_noise_pairs} noise pairs < {MIN_NOISE_PAIRS}")
    return rules.diversity_ok(n_scaffolds, n_noise_pairs), "; ".join(why)


# The go/no-go rule of reports/stage1_report.md, as the one boolean primitive of inducedfit.rules.
go_rule = rules.go_rule


def parse_time(path: Path) -> tuple[str | None, float | None]:
    """(wall clock h:mm:ss, peak RSS in GB) from a /usr/bin/time -v file."""
    if not path.is_file():
        return None, None
    txt = path.read_text(errors="replace")
    wall = re.search(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): (\S+)", txt)
    rss = re.search(r"Maximum resident set size \(kbytes\): (\d+)", txt)
    return (wall.group(1) if wall else None), (round(int(rss.group(1)) / 1024 ** 2, 3) if rss else None)


def last_error(path: Path) -> str:
    """The last '...Error: ...' line of a run's stdout/stderr log ('' if none)."""
    if not path.is_file():
        return "no log"
    lines = [ln.strip() for ln in path.read_text(errors="replace").splitlines()
             if re.match(r"^\w*(Error|Exception)\b", ln.strip())]
    return lines[-1][:300] if lines else ""


def drop_tally(path: Path) -> tuple[int | None, str]:
    """(number of DROP lines, 'reason:count; ...' with distances in brackets removed) from a run.log."""
    if not path.is_file():
        return None, ""
    reasons: dict[str, int] = {}
    for ln in open(path, errors="replace"):
        m = re.search(r" DROP (.*)$", ln)
        if m:
            why = re.sub(r"\s*\(.*?\)", "", m.group(1).split(": ", 1)[-1]).strip()
            reasons[why] = reasons.get(why, 0) + 1
    return sum(reasons.values()), "; ".join(f"{k}:{v}" for k, v in sorted(reasons.items(), key=lambda kv: -kv[1]))


def extras_status(path: Path) -> str:
    if not path.is_file():
        return "not run"
    m = re.search(r"done in \d+ s: (\d+) units, (\d+) with problems", path.read_text(errors="replace"))
    return f"ok ({m.group(1)} units, {m.group(2)} with problems)" if m else "failed or unfinished"


def result_row(folder: Path) -> dict:
    """Counts and default-setting statistics of one finished result folder."""
    units = pd.read_csv(folder / "units.csv")
    pairs = pd.read_csv(folder / "pairs.csv")
    M = np.load(folder / f"pairwise_rmsd_core_all_{CUT}.npy")
    per = pd.read_csv(folder / f"per_residue_core_{CUT}.csv")
    core = json.loads((folder / "core.json").read_text())
    v = M[pairs["i"].to_numpy(int), pairs["j"].to_numpy(int)]
    t = pairs["pair_type"].to_numpy(object)
    nm, sm = np.isin(t, noise.NOISE_TYPES), t == noise.SIGNAL
    bs = floors.entry_bootstrap_sf(units["pdb_id"].to_numpy(object), pairs["i"].to_numpy(int),
                                   pairs["j"].to_numpy(int), v, nm, sm, n_boot=N_BOOT, seed=SEED)
    ex = per["excess"].to_numpy(float)
    sc = {noise.scaffold_class(s, c) for s, c in zip(units["scaffold"], units["comp_id"])}
    n_drop, tally = drop_tally(folder / "run.log")
    return {"n_units": len(units), "n_entries": units["pdb_id"].nunique(), "n_scaffolds": len(sc),
            "n_noise_pairs": int((nm & np.isfinite(v)).sum()), "core_converged": bool(core.get("converged")),
            "n_core": int(core.get("n_core", len(core.get("core_unp", [])))),
            "sf_all": bs["sf"], "noise_median_all": bs["floor"], "signal_median_all": bs["signal_median"],
            "sf_boot_p025": bs["sf_boot_p025"], "sf_boot_p975": bs["sf_boot_p975"],
            "n_moved": int((ex[np.isfinite(ex)] >= MOVED_MARGIN).sum()), "n_drop": n_drop, "drop_tally": tally}


def build_row(target: str, folder: str, uniprot: str, ref: str, family: str, role: str, results: Path,
              logs: Path) -> dict:
    d = results / folder
    row = {c: None for c in COLUMNS}
    row.update({"target": target, "folder": folder, "uniprot": uniprot, "family": family, "set_role": role,
                "ref_ligand": ref, "error": ""})
    pf = logs / f"prefetch_{folder}.json"
    if pf.is_file():
        row["n_search_hits"] = json.loads(pf.read_text())["n_search"]
    row["wall_time"], row["peak_rss_gb"] = parse_time(logs / f"{folder}.time")
    row["extras_status"] = extras_status(logs / f"pocket_extras_{folder}.log")
    if (d / "summary.json").is_file():
        row["status"] = "ok"
        row.update(result_row(d))
        ok, why = analysable(row["n_scaffolds"], row["n_noise_pairs"])
        row["analysable"], row["reason"] = ok, why
        row["go"] = go_rule(row["sf_boot_p025"], row["n_moved"]) if ok else None
    elif (logs / f"{folder}.time").is_file():   # the run ended (time -v wrote its file) but left no summary
        row.update({"status": "failed", "error": last_error(logs / f"{folder}.out"), "analysable": False,
                    "reason": "pipeline failed"})
    elif (logs / f"{folder}.out").is_file():
        row.update({"status": "skipped", "analysable": False, "reason": "run unfinished"})
    else:
        row.update({"status": "skipped", "analysable": False, "reason": "not run"})
    return row


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=PATHS.results, help=f"default: {PATHS.results}")
    ap.add_argument("--logs", type=Path, default=PATHS.logs, help=f"default: {PATHS.logs}")
    ap.add_argument("--targets", type=Path, default=ROOT / "data" / "ref" / "literature_targets.csv")
    ap.add_argument("--kinase-refs", type=Path, default=KINASE_REFS_CSV)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "tables" / "set2_literature_runs.csv")
    args = ap.parse_args(argv)
    # The run folders and logs are the whole input. Without them every row would come out "skipped" with every
    # number empty, and --out is a committed table: stop with one actionable message instead of overwriting it.
    require(args.results, "results")
    require(args.logs, "logs")
    lit = pd.read_csv(args.targets)
    rows = [build_row(r["name"], f"LIT_{r['name']}", r["uniprot"], r["ref_ligand"], r["family"], "literature",
                      args.results, args.logs) for _, r in lit.iterrows()]
    rows += [build_row(t, f, acc, ref, "protein kinase", "kinase_reference", args.results, args.logs)
             for t, f, acc, ref in load_kinase_refs(args.kinase_refs)]
    df = pd.DataFrame(rows, columns=COLUMNS)
    if not df.empty and (df["status"] == "skipped").all():
        raise SystemExit(f"every run under {args.results} is missing, so every row would be 'skipped' with no "
                         f"numbers; refusing to overwrite {args.out} (point --results/--logs at the run tree)")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(df[["target", "status", "n_units", "n_scaffolds", "n_noise_pairs", "noise_median_all",
                  "signal_median_all", "sf_all", "sf_boot_p025", "n_moved", "analysable", "go"]].to_string())


if __name__ == "__main__":
    main()
