"""Run every supplementary analysis and write results/supplementary/supplementary_summary.{json,md}.

Sections (letters match REPORT.md):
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

Reads: data/scores/*.csv, results/pocket_warning/heldout_risk_scores.csv (so run ``make train`` first), data/,
sampling/msa_manifest.csv, runs/ and the cached RCSB responses in results/supplementary/pdb_raw/.
Writes: one CSV per section (letter prefix, e.g. b_paired_tests.csv) plus the summary, in --out.

Run::

    make supplementary      # = PYTHONPATH=. python -m analysis.supplementary.run_all $(SUPP_FLAGS)
    PYTHONPATH=. python -m analysis.supplementary.run_all [--only a,b] [--offline] [--bootstrap 5000] [--out DIR] [--seed N]
"""
from __future__ import annotations

import argparse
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
    """Run the selected sections in order and merge their results into supplementary_summary.json (and .md)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "supplementary")
    parser.add_argument("--only", default=",".join(SECTIONS), help="Comma-separated section letters")
    parser.add_argument("--offline", action="store_true", help="Section j: use cached RCSB responses only")
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    summary_path = args.out / "supplementary_summary.json"
    # A partial run (--only) updates the existing summary; a full run starts from scratch.
    partial = set(args.only.split(",")) != set(SECTIONS)
    summary = json.loads(summary_path.read_text()) if partial and summary_path.exists() else {}
    summary["_meta"] = {"seed": args.seed, "bootstrap_replicates": args.bootstrap,
                        "sections_run": sorted(args.only.split(","))}
    scores = load_scores()
    oof = load_oof()
    for letter in args.only.split(","):
        name = SECTIONS[letter]
        mod = importlib.import_module(f"analysis.supplementary.{name}")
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
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
