"""Copy the input data of this study from the two upstream repositories into data/.

You do not need to run this to reproduce the study: data/ is committed. It documents exactly
where every input file came from and lets a maintainer refresh the copy. "Upstream" means the
two earlier studies whose files this repository builds on.

Reads   a checkout of `ml-project2-2` (Cohort A: 15 proteins, Boltz-2 predictions and their scores)
        a checkout of `ml-project2`   (Cohort B: summary tables of a 25-target PDB benchmark)
Writes  data/cohort_a/..., data/cohort_b/tables/... and data/MANIFEST.sha256 (checksums of every
        file under data/). Nothing is ever written outside this repository.

Run (there is no make target, because a normal rebuild never needs it):
    python -m combined_study.sync_inputs                     upstream repos next to this one (../ml-project2-2, ../ml-project2)
    python -m combined_study.sync_inputs --cohort-a PATH --cohort-b PATH

Afterwards run `make check-inputs` (or `git status data/`) to see whether anything changed.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import List, Tuple

from combined_study.checksums import DATA_MANIFEST, input_files, write_manifest
from combined_study.config import StudyPaths

ROOT = StudyPaths.resolve().combined_root

# The one place that says where each input comes from: (source, upstream path, local path).
# `source` is "a" for ml-project2-2 and "b" for ml-project2. An upstream path with a `*` is a
# pattern; each file it matches is copied to <local path>/<its directory name>/<its file name>.
# The patterns select the predicted structures (.cif) and Boltz confidence files (.json) of the
# two ligand-bound inputs of every protein (<PROTEIN>_A, <PROTEIN>_B), for both sampling arms.
PATH_MAP: Tuple[Tuple[str, str, str], ...] = (
    ("a", "data/cases.csv", "data/cohort_a/cases.csv"),
    ("a", "data/reference_origins.csv", "data/cohort_a/reference_origins.csv"),
    ("a", "data/scores/scores_scale15.csv", "data/cohort_a/scores/scores_scale15.csv"),
    ("a", "data/scores/scores_scale12.csv", "data/cohort_a/scores/scores_scale12.csv"),
    ("a", "results/features_bound.csv", "data/cohort_a/features_bound.csv"),
    ("a", "results/pocket_warning/heldout_risk_scores.csv", "data/cohort_a/heldout_risk_scores.csv"),
    ("a", "results/benchmark/master_comparison_table.csv", "data/cohort_a/master_comparison_table.csv"),
    ("a", "runs/scale15/boltz_results_inputs/predictions/*_[AB]/*.cif", "data/cohort_a/predictions/scale15"),
    ("a", "runs/scale15/boltz_results_inputs/predictions/*_[AB]/confidence_*.json", "data/cohort_a/predictions/scale15"),
    ("a", "runs/scale12/boltz_results_inputs/predictions/*_[AB]/*.cif", "data/cohort_a/predictions/scale12"),
    ("a", "runs/scale12/boltz_results_inputs/predictions/*_[AB]/confidence_*.json", "data/cohort_a/predictions/scale12"),
    ("b", "reports/tables/stage1_verdicts.csv", "data/cohort_b/tables/stage1_verdicts.csv"),
    ("b", "reports/tables/stage2_primary.csv", "data/cohort_b/tables/stage2_primary.csv"),
    ("b", "reports/tables/stage3_q1_apo_tier.csv", "data/cohort_b/tables/stage3_q1_apo_tier.csv"),
    ("b", "reports/tables/stage3_q2_verdicts.csv", "data/cohort_b/tables/stage3_q2_verdicts.csv"),
    ("b", "reports/tables/stage3_q2_per_residue.csv", "data/cohort_b/tables/stage3_q2_per_residue.csv"),
    ("b", "reports/tables/stage3_q2_per_tier.csv", "data/cohort_b/tables/stage3_q2_per_tier.csv"),
    ("b", "reports/tables/stage3_specificity.csv", "data/cohort_b/tables/stage3_specificity.csv"),
    ("b", "reports/tables/stage4_audit_per_tier.csv", "data/cohort_b/tables/stage4_audit_per_tier.csv"),
    ("b", "reports/tables/stage4_audit_per_target.csv", "data/cohort_b/tables/stage4_audit_per_target.csv"),
    ("b", "reports/tables/stage4_hygiene_pr_pass.csv", "data/cohort_b/tables/stage4_hygiene_pr_pass.csv"),
    ("b", "reports/tables/stage4_backbone_sidechain.csv", "data/cohort_b/tables/stage4_backbone_sidechain.csv"),
    ("b", "reports/tables/stage4_subspace_pca.csv", "data/cohort_b/tables/stage4_subspace_pca.csv"),
    ("b", "reports/tables/stage4_calibration_targets.csv", "data/cohort_b/tables/stage4_calibration_targets.csv"),
    ("b", "reports/tables/stage4_phase2_arms.csv", "data/cohort_b/tables/stage4_phase2_arms.csv"),
    ("b", "reports/tables/stage4_phase2b_q1.csv", "data/cohort_b/tables/stage4_phase2b_q1.csv"),
    ("b", "reports/tables/stage4_phase3_push.csv", "data/cohort_b/tables/stage4_phase3_push.csv"),
    ("b", "reports/tables/stage4_phase3_null.csv", "data/cohort_b/tables/stage4_phase3_null.csv"),
    ("b", "reports/tables/stage4_phase3_decoys.csv", "data/cohort_b/tables/stage4_phase3_decoys.csv"),
    ("b", "reports/tables/stage4_mitigation_m1_gate_sweep.csv", "data/cohort_b/tables/stage4_mitigation_m1_gate_sweep.csv"),
    ("b", "reports/tables/stage4_mitigation_m1_stability.csv", "data/cohort_b/tables/stage4_mitigation_m1_stability.csv"),
    ("b", "reports/tables/stage4_mitigation_m2_selection.csv", "data/cohort_b/tables/stage4_mitigation_m2_selection.csv"),
    ("b", "reports/tables/stage4_mitigation_m3_multimsa.csv", "data/cohort_b/tables/stage4_mitigation_m3_multimsa.csv"),
)


def planned_copies(cohort_a: Path, cohort_b: Path) -> List[Tuple[Path, str]]:
    """Expand PATH_MAP into (upstream file, local repo-relative path) pairs; exit if a file is missing."""
    upstream_root = {"a": cohort_a, "b": cohort_b}
    copies: List[Tuple[Path, str]] = []
    for source, upstream, local in PATH_MAP:
        if "*" in upstream:
            matches = sorted(p for p in upstream_root[source].glob(upstream) if p.is_file())
            if not matches:
                sys.exit(f"no upstream file matches {upstream} in {upstream_root[source]}")
            copies += [(p, f"{local}/{p.parent.name}/{p.name}") for p in matches]
        else:
            src = upstream_root[source] / upstream
            if not src.is_file():
                sys.exit(f"upstream file not found: {src}")
            copies.append((src, local))
    return copies


def main() -> None:
    """Copy every file named by PATH_MAP into data/, then rewrite data/MANIFEST.sha256."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cohort-a", type=Path, default=ROOT.parent / "ml-project2-2", help="checkout of ml-project2-2 (default: ../ml-project2-2)")
    parser.add_argument("--cohort-b", type=Path, default=ROOT.parent / "ml-project2", help="checkout of ml-project2 (default: ../ml-project2)")
    args = parser.parse_args()

    data_dir = (ROOT / "data").resolve()
    copies = planned_copies(args.cohort_a.resolve(), args.cohort_b.resolve())
    for src, local in copies:
        dest = (ROOT / local).resolve()
        if data_dir not in dest.parents:  # never write outside this repository's data/ directory
            sys.exit(f"refusing to write outside data/: {dest}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)

    n_cohort_a = sum(1 for _, local in copies if local.startswith("data/cohort_a/"))
    print(f"copied {n_cohort_a} Cohort A files from {args.cohort_a}")
    print(f"copied {len(copies) - n_cohort_a} Cohort B files from {args.cohort_b}")
    n_listed = write_manifest(ROOT / DATA_MANIFEST, ROOT, input_files(ROOT))
    print(f"wrote {n_listed} checksums to {DATA_MANIFEST}")


if __name__ == "__main__":
    main()
