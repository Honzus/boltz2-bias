"""Set 1 run table: one row per expanded LIT-PCBA target (EXP_<name> folders made by scripts/run_set1_litpcba.sh).

Usage (from the repository root)::

    uv run python scripts/set1_litpcba_table.py [--results $IFIT/results] [--logs $IFIT/logs]
                                               [--out-dir reports/tables]

Every path defaults to inducedfit.config.PATHS, i.e. to $IFIT when that is set.

Reads, per target, only files the runs wrote:
  results/EXP_<T>/summary.json, core.json, per_residue_core_5.csv, run.log   (the pipeline)
  logs/prefetch_EXP_<T>.json (search hits), logs/EXP_<T>.time (/usr/bin/time -v), logs/EXP_<T>.out (errors)
  logs/SET1_status.tsv (exit codes), logs/pocket_extras_EXP_<T>.log (extras problems)

Writes
  reports/tables/set1_litpcba_runs.csv   target, folder, uniprot, status, error, n_search_hits, n_units, n_entries,
      n_scaffolds, n_noise_pairs, core_converged, n_core, wall_time, peak_rss_gb, sf_all, n_moved, analysable, reason,
      then floor_median_all, signal_median_all, sf_source, n_pocket, extras_status (extra context columns).
  reports/tables/set1_litpcba_drops.csv  target, reason, n: DROP lines of run.log grouped by reason (numbers masked).

Setting for every number: core frame, 5 A union pocket, all-atom. sf_all = summary.json signal_to_floor["all"];
n_moved = residues with excess (signal_p90 - floor_p95) >= 1.0 A in per_residue_core_5.csv.
Diversity filter (same for both sets): analysable = >= 5 scaffold classes AND >= 3 own noise pairs.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from inducedfit import rules
from inducedfit.config import PATHS, require

ROOT = PATHS.root


class Target(NamedTuple):
    name: str
    uniprot: str


# The 18 LIT-PCBA target sites of set 1, in table row order, read from data/ref/curation/litpcba_targets.csv
# (provenance in data/ref/SOURCES.md). ALDH1_5L2OSITE, IDH1_site2, KAT2A_BRD and the two MTORC1 sites are second
# sites of one protein, each defined by its own LIT-PCBA template ligand (reference mol2s in
# scripts/run_set1_litpcba.sh). Originally the TARGETS list of the PoC script litpcba_shipped.py (commit bf20d54).
# Eight of the 18 fail the diversity filter below and so never reach inducedfit.targets, whose own accession table
# (reports/tables/cmp_targets.csv) is in any case written downstream of this run table.
TARGETS_CSV = ROOT / "data" / "ref" / "curation" / "litpcba_targets.csv"


def load_targets(path: Path = TARGETS_CSV) -> list[Target]:
    """The target sites of set 1, in the file's row order."""
    with open(path, newline="") as fh:
        return [Target(r["name"], r["uniprot"]) for r in csv.DictReader(fh)]


MIN_SCAFFOLDS = rules.MIN_SCAFFOLDS
MIN_NOISE_PAIRS = rules.MIN_NOISE_PAIRS
MOVED_MARGIN = rules.MARGIN
NOISE_TYPES = ("same_entry_diff_chain", "same_ligand_diff_entry")
PREVIOUS = {"MAPK1", "ESR1"}   # expanded earlier, in the pre-meeting extras (slurm/expansion_targets.tsv, commit b790736); not re-run here
COLUMNS = ["target", "folder", "uniprot", "status", "error", "n_search_hits", "n_units", "n_entries", "n_scaffolds",
           "n_noise_pairs", "core_converged", "n_core", "wall_time", "peak_rss_gb", "sf_all", "n_moved", "analysable",
           "reason", "floor_median_all", "signal_median_all", "sf_source", "n_pocket", "extras_status"]

_DROP = re.compile(r"\bDROP (?:(?:chain|entry|apo entry|apo) )?(?P<key>\S+?):? (?P<reason>.*)$")


def drop_reason(line: str) -> str | None:
    """The reason of one ``DROP ...`` log line with IDs and numbers masked, or None for other lines."""
    m = _DROP.search(line.rstrip("\n"))
    if not m:
        return None
    reason = re.sub(r"\s*\([^)]*\)", "", m["reason"])        # "(closest atom pair 5.9 Å)" etc.
    reason = re.sub(r"\[[^\]]*\]", "[...]", reason)
    reason = re.sub(r"\b[0-9A-Z]{4}_\S+", "<unit>", reason)
    reason = re.sub(r"\b\d[0-9A-Z]{3}\b", "<pdb>", reason)
    reason = re.sub(r"\d+(\.\d+)?", "N", reason)
    return reason.strip()


def tally_drops(log_path: Path) -> dict[str, int]:
    out: dict[str, int] = {}
    if not log_path.is_file():
        return out
    with open(log_path, errors="replace") as fh:
        for line in fh:
            r = drop_reason(line)
            if r is not None:
                out[r] = out.get(r, 0) + 1
    return out


def diversity(n_scaffolds, n_noise_pairs) -> tuple[bool, str]:
    """The diversity filter, identical for both sets (``rules.diversity_ok``, with this set's reason text)."""
    why = []
    if not (n_scaffolds is not None and n_scaffolds >= MIN_SCAFFOLDS):
        why.append(f"{n_scaffolds} scaffold classes < {MIN_SCAFFOLDS}")
    if not (n_noise_pairs is not None and n_noise_pairs >= MIN_NOISE_PAIRS):
        why.append(f"{n_noise_pairs} own noise pairs < {MIN_NOISE_PAIRS}")
    return rules.diversity_ok(n_scaffolds, n_noise_pairs), "; ".join(why)


def parse_time(path: Path) -> tuple[float | None, float | None]:
    """(wall seconds, peak RSS in GB) from a /usr/bin/time -v file."""
    if not path.is_file():
        return None, None
    wall = rss = None
    for line in path.read_text(errors="replace").splitlines():
        if "Elapsed (wall clock)" in line:
            parts = [float(p) for p in line.rsplit(": ", 1)[1].strip().split(":")]
            wall = sum(p * 60 ** k for k, p in enumerate(reversed(parts)))
        elif "Maximum resident set size" in line:
            rss = int(line.rsplit(":", 1)[1]) / 1024 ** 2
    return wall, rss


def last_error(out_path: Path) -> str:
    if not out_path.is_file():
        return "no pipeline log"
    lines = [ln.strip() for ln in out_path.read_text(errors="replace").splitlines() if ln.strip()]
    errs = [ln for ln in lines if re.search(r"(Error|Exception)\b", ln) and not ln.startswith("File ")]
    return (errs[-1] if errs else (lines[-1] if lines else "empty log"))[:300]


def status_codes(path: Path) -> dict[tuple[str, str], int]:
    out = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            parts = line.split("\t")
            if len(parts) == 4:
                out[(parts[1], parts[2])] = int(parts[3])     # last record wins
    return out


def extras_status(log_path: Path, rc: int | None) -> str:
    if not log_path.is_file():
        return "not run"
    m = None
    for line in log_path.read_text(errors="replace").splitlines():
        m = re.search(r"done in \d+ s: (\d+) units, (\d+) with problems", line) or m
    if m:
        return f"ok: {m[1]} units, {m[2]} with problems"
    return f"failed (exit {rc}): {last_error(log_path)}"


def row_for(t, results: Path, logs: Path, codes: dict) -> tuple[dict, dict[str, int]]:
    folder = f"EXP_{t.name}"
    res = results / folder
    row = {c: None for c in COLUMNS}
    row.update(target=t.name, folder=folder, uniprot=t.uniprot, error="")
    pf = logs / f"prefetch_{folder}.json"
    if pf.is_file():
        row["n_search_hits"] = json.loads(pf.read_text())["n_search"]
    row["wall_time"], row["peak_rss_gb"] = parse_time(logs / f"{folder}.time")
    rc = codes.get((folder, "pipeline"))
    summ = res / "summary.json"
    if t.name not in PREVIOUS and rc is None:
        row.update(status="skipped", analysable=False, reason="not run yet")
        return row, {}
    if (rc not in (None, 0)) or not summ.is_file():
        err = last_error(logs / f"{folder}.out")
        row.update(status="failed", error=err, analysable=False, reason=f"run failed: {err}")
        return row, tally_drops(res / "run.log")
    s = json.loads(summ.read_text())
    core = json.loads((res / "core.json").read_text())
    m5 = s["metrics"]["core"]["5"]
    pc = s["pair_counts"]
    n_noise = int(sum(pc.get(k, 0) for k in NOISE_TYPES))
    per = pd.read_csv(res / "per_residue_core_5.csv")
    ex = per["excess"].to_numpy(float)
    sf = m5["signal_to_floor"]["all"]
    row.update(status="ok", n_units=s["n_units"], n_entries=s["n_entries"], n_scaffolds=s["n_scaffolds"],
               n_noise_pairs=n_noise, core_converged=bool(core["converged"]), n_core=s["n_core"],
               sf_all=(float(sf) if sf is not None else np.nan),
               n_moved=int((ex[np.isfinite(ex)] >= MOVED_MARGIN).sum()),
               floor_median_all=m5["floors"]["all"]["noise_pooled"]["median"],
               signal_median_all=m5["signal"]["all"]["median"],
               sf_source=m5["signal_to_floor_source"]["all"], n_pocket=m5["n_residues"],
               extras_status=extras_status(logs / f"pocket_extras_{folder}.log", codes.get((folder, "extras"))))
    ok, why = diversity(row["n_scaffolds"], n_noise)
    row["analysable"] = ok
    row["reason"] = why if not ok else "passes the diversity filter"
    if t.name in PREVIOUS:
        row["reason"] += " (expanded earlier, not re-run)"
    return row, tally_drops(res / "run.log")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=PATHS.results, help=f"default: {PATHS.results}")
    ap.add_argument("--logs", type=Path, default=PATHS.logs, help=f"default: {PATHS.logs}")
    ap.add_argument("--targets", type=Path, default=TARGETS_CSV)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results" / "tables")
    args = ap.parse_args(argv)
    # The run folders and logs are the whole input. Without them every row would come out "skipped" with every
    # number empty, and --out-dir holds committed tables: stop with one actionable message instead of
    # overwriting them.
    require(args.results, "results")
    require(args.logs, "logs")
    codes = status_codes(args.logs / "SET1_status.tsv")
    rows, drops = [], []
    for t in load_targets(args.targets):
        row, d = row_for(t, args.results, args.logs, codes)
        rows.append(row)
        drops += [{"target": t.name, "reason": r, "n": n} for r, n in sorted(d.items(), key=lambda kv: -kv[1])]
    df = pd.DataFrame(rows, columns=COLUMNS)
    if not df.empty and (df["status"] == "skipped").all():
        raise SystemExit(f"every run under {args.results} is missing, so every row would be 'skipped' with no "
                         f"numbers; refusing to overwrite the tables in {args.out_dir} "
                         "(point --results/--logs at the run tree)")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_dir / "set1_litpcba_runs.csv", index=False)
    pd.DataFrame(drops, columns=["target", "reason", "n"]).to_csv(args.out_dir / "set1_litpcba_drops.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(df[["target", "status", "n_units", "n_entries", "n_scaffolds", "n_noise_pairs", "core_converged",
                  "floor_median_all", "signal_median_all", "sf_all", "n_moved", "analysable"]].to_string(index=False))


if __name__ == "__main__":
    main()
