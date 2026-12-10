"""Single deterministic entrypoint rebuilding all tables (t1-t10) and figures from the inputs in data/.

Usage (from the repository root):
    make all
which runs
    PYTHONPATH=. python -m combined_study.run_all
"""

from __future__ import annotations

import sys

from combined_study.checksums import DATA_MANIFEST, compare_with_manifest, input_files
from combined_study.clash_features import extract_bound_physics_features
from combined_study.config import StudyPaths
from combined_study.cross_study_tables import (
    build_t1_benchmark_grounding,
    build_t2_matched_triple_master,
    build_t3_bridge_targets,
    build_t4_causal_localization,
    build_t5_counterfactuals_and_physics,
)
from combined_study.figures import generate_all_figures
from combined_study.robustness import build_robustness_tables
from combined_study.warning_evaluation import run_selective_uq_evaluation


def main() -> None:
    paths = StudyPaths.resolve()
    root = paths.combined_root
    print(f"[1/5] Checking the input files in data/ against {DATA_MANIFEST}...")
    files = input_files(root)
    differs, missing, unlisted = compare_with_manifest(root / DATA_MANIFEST, root, files)
    if differs or missing:
        sys.exit(f"Input files differ from {DATA_MANIFEST}; run `make check-inputs` for the list.")
    print(f"      Verified {len(files) - len(unlisted)} input files.")
    paths.tables_dir.mkdir(parents=True, exist_ok=True)
    paths.figures_dir.mkdir(parents=True, exist_ok=True)

    print("[2/5] Running zero-leakage physical clash & ligand dispersion extractor on 300 bound CIFs...")
    phys_df = extract_bound_physics_features(
        predictions_root=paths.cohort_a_predictions_dir,
        arms=("scale15", "scale12"),
        output_csv=paths.tables_dir / "t6_bound300_physics_features.csv",
    )
    print(
        f"      Extracted {len(phys_df)} bound rows (incomplete={int(phys_df['flag_incomplete_features'].sum())}, "
        f"PoseBusters clashes={int(phys_df['posebusters_clash_flag'].sum())}, "
        f"severe clashes={int(phys_df['severe_clash_flag'].sum())})."
    )

    print("[3/5] Running LOPO (15-protein) & LOFO (6-superfamily) selective UQ and collapse taxonomy...")
    t7_df, t8_df, oof_df = run_selective_uq_evaluation(phys_df, paths, n_boot=5000)
    sev_sub = oof_df[oof_df["severe_clash_flag"] == 1]
    print(
        f"      Severe clash error precision: {int(sev_sub['wrong_pocket'].sum())}/{len(sev_sub)} "
        f"({100.0 * sev_sub['wrong_pocket'].mean():.1f}%)."
    )
    t7_idx = t7_df.set_index("score_col")
    print(
        f"      Pooled AUROC -> ML4 LOPO: {t7_idx.loc['risk_ml4_lopo','pooled_auroc']:.3f}, "
        f"ML5+Clash LOPO: {t7_idx.loc['risk_ml5_phys_lopo','pooled_auroc']:.3f}, "
        f"Boltz conf: {t7_idx.loc['risk_neg_conf','pooled_auroc']:.3f}, "
        f"ML4 LOFO: {t7_idx.loc['risk_ml4_lofo','pooled_auroc']:.3f}."
    )
    print("      Collapse taxonomy counts across 60 bound pools:")
    print(t8_df.groupby(["arm", "regime"]).size().unstack(fill_value=0).to_string())

    t9_df, t10_df = build_robustness_tables(oof_df, paths, n_boot=5000)
    print(f"      Wrote t9 threshold sensitivity ({len(t9_df)} rows) and t10 paired AUROC deltas ({len(t10_df)} rows).")
    print("[4/5] Building cross-study harmonization tables t1..t5 (strict Cohort A / B separation)...")
    t1_df = build_t1_benchmark_grounding(paths)
    t2_df = build_t2_matched_triple_master(paths, oof_df)
    t3_df = build_t3_bridge_targets(paths, oof_df)
    t4_df = build_t4_causal_localization(paths, t2_df)
    t5_df = build_t5_counterfactuals_and_physics(paths, oof_df)
    print(
        f"      Wrote t1 ({len(t1_df)} rows), t2 ({len(t2_df)} rows), t3 ({len(t3_df)} rows), "
        f"t4 ({len(t4_df)} rows), t5 ({len(t5_df)} rows)."
    )

    print("[5/5] Generating six publication SVG + 240-DPI PNG figures...")
    figs = generate_all_figures(paths)
    for svg_p, png_p in figs:
        print(f"      Wrote {svg_p.name} and {png_p.name}")
    print("Done.")


if __name__ == "__main__":
    main()
