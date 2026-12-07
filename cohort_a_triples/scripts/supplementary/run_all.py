"""Run every supplementary analysis and write results/supplementary/supplementary_summary.{json,md}.

Sections (letters match REPORT.md and AUDIT.md):
  a bootstrap       protein-clustered bootstrap CIs
  b paired_tests    Wilcoxon / exact McNemar / sign tests + Holm adjustment
  c discrimination  between-protein, within-protein and within-input decomposition
  d calibration     Brier, climatology, skill score, ECE, calibration slope
  e ablations       univariate, arm-specific and leave-one-superfamily-out LOPO
  f collinearity    feature correlations and VIF
  g geometry        frame check, cutoff sweep, tie-band sensitivity, core-frame diversity
  h pathology       pocket Jaccard, clashes, ligand displacement, SMILES heavy-atom check
  i sequence        pairwise sequence identity
  j pdb_metadata    PDB deposition/release dates and resolution (RCSB REST, cached)
  k attribution     reference_origins.csv tabulation

Usage: PYTHONPATH=. python -m scripts.supplementary.run_all [--only a,b] [--offline] [--bootstrap 5000]
"""
from __future__ import annotations

import argparse
import datetime as dt
import importlib
import json
import time
from pathlib import Path

from .common import ROOT, SEED, load_oof, load_scores, write_json

SECTIONS = {
    "a": "bootstrap", "b": "paired_tests", "c": "discrimination", "d": "calibration",
    "e": "ablations", "f": "collinearity", "g": "geometry", "h": "pathology",
    "i": "sequence_identity", "j": "pdb_metadata", "k": "attribution",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "supplementary")
    parser.add_argument("--only", default=",".join(SECTIONS), help="Comma-separated section letters")
    parser.add_argument("--offline", action="store_true", help="Section j: use cached RCSB responses only")
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    summary_path = args.out / "supplementary_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    summary["_meta"] = {"generated": dt.datetime.now().isoformat(timespec="seconds"), "seed": args.seed,
                        "bootstrap_replicates": args.bootstrap, "sections_run": sorted(args.only.split(","))}
    scores = load_scores()
    oof = load_oof()
    for letter in args.only.split(","):
        name = SECTIONS[letter]
        mod = importlib.import_module(f"scripts.supplementary.{name}")
        t0 = time.time()
        if letter == "a":
            result = mod.run(oof, args.out, n_boot=args.bootstrap, seed=args.seed)
        elif letter == "b":
            result = mod.run(scores, oof, args.out)
        elif letter in ("c", "d", "e", "f"):
            result = mod.run(oof, args.out)
        elif letter == "g":
            result = mod.run(scores, oof, args.out)
        elif letter == "h":
            result = mod.run(oof, args.out)
        elif letter == "j":
            result = mod.run(args.out, offline=args.offline)
        else:
            result = mod.run(args.out)
        summary[f"{letter}_{name}"] = result
        print(f"[{letter}] {name}: done in {time.time() - t0:.1f} s")
        write_json(summary, summary_path)
    from .summary_md import write_markdown
    write_markdown(summary, args.out / "supplementary_summary.md")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
