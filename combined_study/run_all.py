"""Rebuild every table (t1..t10) and figure (fig1..fig6) of the study from the inputs in data/.

The pipeline is six named steps, always run in this order:

    inputs      check the input files in data/ against data/MANIFEST.sha256
    features    predicted structures -> confidence and clash features           -> t6
    evaluate    cross-validated warning scores and the failure taxonomy         -> t7, t8, bound300_oof_predictions.csv
    robustness  threshold sensitivity and paired AUROC differences              -> t9, t10
    tables      cross-study summary tables                                      -> t1..t5
    figures     six SVG figures (plus PNG copies if rsvg-convert is installed)  -> fig1..fig6

Reads   data/ (inputs). A step also reads the tables that earlier steps wrote.
Writes  results/tables/ and results/figures/, or DIR/tables/ and DIR/figures/ with --out-dir DIR.

Usage (from the repository root; `make all` runs the first line):
    python -m combined_study.run_all                            all steps, outputs in results/
    python -m combined_study.run_all --only features,evaluate   only the named steps
    python -m combined_study.run_all --out-dir /tmp/try         outputs in /tmp/try, results/ is not touched

A step that needs a table from an earlier step takes it from memory if that step ran in the same
command, and otherwise reads the CSV file from the output directory. So `--only robustness` works
once `features` and `evaluate` have been run into the same directory.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import pandas as pd

from combined_study.checksums import DATA_MANIFEST, compare_with_manifest, input_files
from combined_study.clash_features import extract_bound_physics_features
from combined_study.config import StudyPaths
from combined_study.cross_study_tables import (
    T1_CSV,
    T2_CSV,
    build_t1_benchmark_grounding,
    build_t2_matched_triple_master,
    build_t3_bridge_targets,
    build_t4_intervention_table,
    build_t5_counterfactuals_and_physics,
)
from combined_study.figures import generate_all_figures
from combined_study.loading import ARMS
from combined_study.robustness import build_robustness_tables
from combined_study.warning_evaluation import (
    DEFAULT_N_BOOTSTRAP,
    OOF_PREDICTIONS_CSV,
    T7_CSV,
    T8_CSV,
    evaluate_warning_methods,
)

# Tables that one step writes and a later step reads: the feature table (here) and the
# per-sample table OOF_PREDICTIONS_CSV (named in warning_evaluation.py). "oof" is short for
# out-of-fold: the warning score of each sample comes from a model that was trained without
# that sample's protein. The number of bootstrap resamples behind every confidence interval in
# t7 and t10 is DEFAULT_N_BOOTSTRAP of warning_evaluation.py.
FEATURES_CSV = "t6_bound300_physics_features.csv"

# Tables made so far in this run, by file name. Lets a later step reuse them without re-reading.
Tables = Dict[str, pd.DataFrame]


def csv_from_earlier_step(paths: StudyPaths, file_name: str, step: str) -> Path:
    """Path of a table that the earlier step `step` wrote; stop with a clear message if it is not there."""
    csv_path = paths.tables_dir / file_name
    if not csv_path.is_file():
        sys.exit(f"{csv_path} not found. Run the step '{step}' first (with the same --out-dir).")
    return csv_path


def table_from_earlier_step(tables: Tables, paths: StudyPaths, file_name: str, step: str) -> pd.DataFrame:
    """Return a table that the earlier step `step` produced: from memory, or else from its CSV file."""
    if file_name not in tables:
        # float_precision="round_trip" reads every number back exactly as it was written, so a
        # step run on its own gives the same output bytes as a full run.
        tables[file_name] = pd.read_csv(csv_from_earlier_step(paths, file_name, step), float_precision="round_trip")
    return tables[file_name]


def step_inputs(paths: StudyPaths, tables: Tables) -> None:
    """Stop if data/ is not exactly what data/MANIFEST.sha256 lists: a changed, missing or extra file."""
    root = paths.combined_root
    files = input_files(root)
    differs, missing, unlisted = compare_with_manifest(root / DATA_MANIFEST, root, files)
    if differs or missing or unlisted:
        sys.exit(
            f"The files under data/ do not match {DATA_MANIFEST} ({len(differs)} changed, {len(missing)} missing, "
            f"{len(unlisted)} not listed); run `make check-inputs` for the list."
        )
    print(f"      Verified {len(files)} input files.")


def step_features(paths: StudyPaths, tables: Tables) -> None:
    """Compute the per-sample features from the 300 predicted structures and write t6."""
    features_df = extract_bound_physics_features(
        predictions_root=paths.cohort_a_predictions_dir,
        arms=ARMS,
        output_csv=paths.tables_dir / FEATURES_CSV,
    )
    tables[FEATURES_CSV] = features_df
    print(
        f"      Extracted {len(features_df)} bound rows (incomplete={int(features_df['flag_incomplete_features'].sum())}, "
        f"PoseBusters clashes={int(features_df['posebusters_clash_flag'].sum())}, "
        f"severe clashes={int(features_df['severe_clash_flag'].sum())})."
    )


def step_evaluate(paths: StudyPaths, tables: Tables) -> None:
    """Score every warning method with cross-validation and write t7, t8 and the out-of-fold predictions."""
    features_df = table_from_earlier_step(tables, paths, FEATURES_CSV, "features")
    t7_df, t8_df, oof_df = evaluate_warning_methods(features_df, paths, n_boot=DEFAULT_N_BOOTSTRAP)
    tables[OOF_PREDICTIONS_CSV] = oof_df
    severe_clashes = oof_df[oof_df["severe_clash_flag"] == 1]
    print(
        f"      Severe clash error precision: {int(severe_clashes['wrong_pocket'].sum())}/{len(severe_clashes)} "
        f"({100.0 * severe_clashes['wrong_pocket'].mean():.1f}%)."
    )
    # AUROC of six warning scores, among them the four that README.md quotes (ML4, ML6, Boltz
    # confidence, clash gate). ML4, ML5 and ML6 are logistic regressions on 4, 5 and 6 features;
    # LOPO / LOFO = tested with leave-one-protein-out / leave-one-superfamily-out cross-validation.
    auroc = t7_df.set_index("score_col")["pooled_auroc"]
    print(
        f"      Pooled AUROC -> ML4 LOPO: {auroc['risk_ml4_lopo']:.3f}, "
        f"ML5+Clash LOPO: {auroc['risk_ml5_phys_lopo']:.3f}, "
        f"ML6+Clash+Ligand spread LOPO: {auroc['risk_ml6_phys_pose_lopo']:.3f}, "
        f"Boltz conf: {auroc['risk_neg_conf']:.3f}, "
        f"Severe clash gate + conf: {auroc['risk_severe_clash_plus_conf']:.3f}, "
        f"ML4 LOFO: {auroc['risk_ml4_lofo']:.3f}."
    )
    print("      Collapse taxonomy counts across 60 bound pools (the columns are the four outcome types of t8;")
    print("      Compressive / Permissive_Collapse_0of5 = no accurate sample, with / without a steric clash):")
    print(t8_df.groupby(["arm", "regime"]).size().unstack(fill_value=0).to_string())


def step_robustness(paths: StudyPaths, tables: Tables) -> None:
    """Write t9 (threshold sensitivity) and t10 (paired AUROC differences)."""
    oof_df = table_from_earlier_step(tables, paths, OOF_PREDICTIONS_CSV, "evaluate")
    t9_df, t10_df = build_robustness_tables(oof_df, paths, n_boot=DEFAULT_N_BOOTSTRAP)
    print(f"      Wrote t9 threshold sensitivity ({len(t9_df)} rows) and t10 paired AUROC deltas ({len(t10_df)} rows).")


def step_tables(paths: StudyPaths, tables: Tables) -> None:
    """Write the cross-study tables t1..t5 (Cohort A and Cohort B are never pooled)."""
    oof_df = table_from_earlier_step(tables, paths, OOF_PREDICTIONS_CSV, "evaluate")
    t1_df = build_t1_benchmark_grounding(paths)
    t2_df = build_t2_matched_triple_master(paths, oof_df)
    t3_df = build_t3_bridge_targets(paths, oof_df)
    t4_df = build_t4_intervention_table(paths, t2_df)
    t5_df = build_t5_counterfactuals_and_physics(paths, oof_df)
    print(
        f"      Wrote t1 ({len(t1_df)} rows), t2 ({len(t2_df)} rows), t3 ({len(t3_df)} rows), "
        f"t4 ({len(t4_df)} rows), t5 ({len(t5_df)} rows)."
    )


def step_figures(paths: StudyPaths, tables: Tables) -> None:
    """Draw fig1..fig6. figures.py reads its numbers from the table files, so check first that they exist."""
    csv_from_earlier_step(paths, T7_CSV, "evaluate")
    csv_from_earlier_step(paths, T8_CSV, "evaluate")
    csv_from_earlier_step(paths, OOF_PREDICTIONS_CSV, "evaluate")
    csv_from_earlier_step(paths, T1_CSV, "tables")
    csv_from_earlier_step(paths, T2_CSV, "tables")
    for svg_path, png_path in generate_all_figures(paths):
        if png_path is None:
            print(f"      Wrote {svg_path.name}")
        else:
            print(f"      Wrote {svg_path.name} and {png_path.name}")


# Step name -> (what is printed when it starts, the function that runs it), in pipeline order.
STEPS: Dict[str, Tuple[str, Callable[[StudyPaths, Tables], None]]] = {
    "inputs": (f"Checking the input files in data/ against {DATA_MANIFEST}...", step_inputs),
    "features": ("Extracting confidence, clash and ligand-spread features from 300 predicted structures (t6)...", step_features),
    "evaluate": ("Running leave-one-protein-out and leave-one-superfamily-out evaluation and the collapse taxonomy (t7, t8)...", step_evaluate),
    "robustness": ("Building the robustness tables (t9, t10)...", step_robustness),
    "tables": ("Building the cross-study tables t1..t5 (Cohort A and Cohort B kept separate)...", step_tables),
    "figures": ("Drawing six SVG figures (and 240-DPI PNG copies)...", step_figures),
}


def parse_only(only: Optional[str]) -> List[str]:
    """Turn the --only value ("features,evaluate") into step names in pipeline order; no value means all steps."""
    if only is None:
        return list(STEPS)
    wanted = {name.strip() for name in only.split(",") if name.strip()}
    unknown = sorted(wanted - STEPS.keys())
    if unknown or not wanted:
        sys.exit(f"--only: unknown step(s) {', '.join(unknown) or '(none given)'}. Choose from: {', '.join(STEPS)}.")
    return [name for name in STEPS if name in wanted]


def main() -> None:
    """Run the chosen steps in pipeline order."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", metavar="STEP[,STEP]", default=None,
                        help=f"run only these steps (comma-separated): {', '.join(STEPS)}")
    parser.add_argument("--out-dir", type=Path, default=None, metavar="DIR",
                        help="write tables/ and figures/ under DIR instead of results/")
    args = parser.parse_args()

    step_names = parse_only(args.only)
    paths = StudyPaths.resolve(out_dir=args.out_dir.resolve() if args.out_dir is not None else None)
    paths.tables_dir.mkdir(parents=True, exist_ok=True)
    paths.figures_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {paths.results_dir}")

    tables: Tables = {}
    for number, name in enumerate(step_names, start=1):
        message, run_step = STEPS[name]
        print(f"[{number}/{len(step_names)}] {name}: {message}")
        run_step(paths, tables)
    print("Done.")


if __name__ == "__main__":
    main()
