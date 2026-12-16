"""Standalone inference CLI for the trained pocket-error warning tool.

Accepts a directory of predicted Boltz mmCIF structures and confidence JSONs,
extracts the four prediction-time features (zero crystal inputs), and outputs
predicted pocket-error risk probabilities P(pocket RMSD > 2.0 A).

Inputs: a trained model (results/pocket_warning/pocket_warning_model.joblib, written by
``make train``) and a directory of Boltz outputs. Output: a CSV with the four features, the
risk probability ``predicted_error_risk`` (higher = more likely a wrong pocket) and flag
columns that mark rows outside the range the model was trained on.

Run::

    PYTHONPATH=. python -m pocket_warning.predict --model results/pocket_warning/pocket_warning_model.joblib \
        --run-dir runs/scale15 --arm scale15 --output risk_scores.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

import joblib
import numpy as np
import pandas as pd

from pocket_warning.features import extract_features_for_arm


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Extract features from ``--run-dir``, score them with ``--model`` and write the risk CSV to ``--output``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Path to pocket_warning_model.joblib")
    parser.add_argument("--run-dir", type=Path, required=True, help="Directory with Boltz CIFs and confidence JSONs")
    parser.add_argument("--arm", type=str, default="inference", help="Label for this prediction arm")
    parser.add_argument("--output", type=Path, required=True, help="Output CSV with risk scores")
    parser.add_argument("--protein-chain", default="A", help="label_asym_id of the protein chain (default: A)")
    parser.add_argument("--ligand-chain", default="B", help="label_asym_id of the ligand chain (default: B)")
    args = parser.parse_args(argv)

    bundle = joblib.load(args.model)
    pipe = bundle["pipeline"]
    feature_cols = bundle["feature_cols"]
    feature_ranges = bundle.get("feature_ranges")
    n_peers_train = bundle.get("n_peers_at_training")

    rows = extract_features_for_arm(
        args.run_dir, arm=args.arm, protein_chain=args.protein_chain, ligand_chain=args.ligand_chain
    )
    df = pd.DataFrame(rows)
    valid = df["flag_incomplete_features"] == 0
    df["predicted_error_risk"] = np.nan
    df["flag_out_of_training_range"] = 0
    df["flag_peer_count_differs"] = 0
    if valid.any():
        X = df.loc[valid, feature_cols].to_numpy(dtype=np.float64)
        df.loc[valid, "predicted_error_risk"] = pipe.predict_proba(X)[:, 1]
    if feature_ranges:
        for col in feature_cols:
            lo, hi = feature_ranges[col]
            outside = valid & ((df[col] < lo) | (df[col] > hi))
            df.loc[outside, "flag_out_of_training_range"] = 1
    if n_peers_train is not None:
        df.loc[df["n_peers"] != n_peers_train, "flag_peer_count_differs"] = 1
    n_ood = int(df["flag_out_of_training_range"].sum())
    n_peer = int(df["flag_peer_count_differs"].sum())
    if n_ood:
        print(f"WARNING: {n_ood} rows have a feature outside the training range; risk scores are extrapolations.")
    if n_peer:
        print(f"WARNING: {n_peer} rows were computed with a peer count different from training ({n_peers_train}); "
              "peer_pocket_rmsd_median is not on the training scale.")
    if (~valid).any():
        print(f"WARNING: {int((~valid).sum())} rows have incomplete features and no risk score.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"Wrote risk scores for {len(df)} ligand-bound models -> {args.output}")


if __name__ == "__main__":
    main()
