"""Integrity tests for the scored data, the LOPO pipeline and the selection rules.

Run with ``PYTHONPATH=. python pocket_warning/test_pipeline.py`` (no pytest needed) or with pytest.
These tests read the committed artifacts (scores_*.csv, results/*) and the 450 predicted CIFs.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from pocket_warning.features import FEATURE_COLS, kabsch_aligned_rmsd  # noqa: E402
from pocket_warning.selection import (  # noqa: E402
    DEFAULT_TIE_BAND_A, exact_tie_report, flag_top_k, nearer_holo, pick_best_of_five, two_ligand_counts,
)

SCORES = pd.concat([pd.read_csv(ROOT / "scores_scale15.csv"), pd.read_csv(ROOT / "scores_scale12.csv")], ignore_index=True)
FEATURES = pd.read_csv(ROOT / "results/features_bound.csv")
OOF = pd.read_csv(ROOT / "results/pocket_warning/heldout_risk_scores.csv")
KEY = ["protein", "state", "job", "arm", "rank"]


def test_feature_table_complete() -> None:
    """300 bound rows, 5 models per input, every flag zero (the claim REPORT.md §5 makes)."""
    assert len(FEATURES) == 300
    flags = [c for c in FEATURES.columns if c.startswith("flag_")]
    assert (FEATURES[flags] == 0).all().all(), FEATURES[flags].sum()
    assert (FEATURES["n_peers"] == 4).all()
    assert FEATURES.groupby(["arm", "protein", "state"]).size().eq(5).all()
    assert FEATURES[list(FEATURE_COLS)].notna().all().all()


def test_label_join_integrity() -> None:
    """Features and scorer rows join one-to-one; labels follow the 2.0 Å rule exactly."""
    bound = SCORES[SCORES.state.isin(["A", "B"])]
    assert len(bound) == 300 and not bound.duplicated(KEY).any() and not FEATURES.duplicated(KEY).any()
    merged = FEATURES.merge(bound, on=KEY, suffixes=("", "_s"))
    assert len(merged) == 300
    assert np.allclose(merged["confidence_score"], merged["confidence_score_s"], atol=1e-7)
    assert np.allclose(merged["ligand_iptm"], merged["ligand_iptm_s"], atol=1e-7)
    assert ((SCORES["own_pocket_rmsd"] > 2.0).astype(int) == SCORES["wrong_pocket"]).all()
    assert len(SCORES) == 450 and SCORES.groupby(["arm", "job"]).size().eq(5).all()
    assert OOF["ml_risk"].between(0, 1).all() and len(OOF) == 300


def test_rank_is_confidence_order() -> None:
    """Boltz rank 0 is the highest-confidence sample in all 90 (arm, input) groups."""
    for _, grp in SCORES.groupby(["arm", "job"]):
        conf = grp.sort_values("rank")["confidence_score"].to_numpy()
        assert (np.diff(conf) <= 1e-12).all(), grp[["arm", "job", "rank", "confidence_score"]]


def test_no_exact_ties_so_tie_rule_is_moot() -> None:
    """No exact duplicate scores occur within any selection or warning group."""
    cols = ["confidence_score", "ligand_iptm", "local_pocket_plddt", "ml_risk"]
    sel = exact_tie_report(OOF, cols, ("arm", "protein", "state"))
    warn = exact_tie_report(OOF, cols, ("arm", "protein"))
    assert sel.empty and warn.empty, pd.concat([sel, warn])
    apo = exact_tie_report(SCORES[SCORES.state == "apo"], ["confidence_score"], ("arm", "job"))
    assert apo.empty
    bound = SCORES[SCORES.state.isin(["A", "B"])]
    assert ((bound["rmsd_to_A"] - bound["rmsd_to_B"]).abs() > DEFAULT_TIE_BAND_A).all()


def test_selection_rules_are_shared_and_deterministic() -> None:
    """flag_top_k and pick_best_of_five break ties toward the smaller rank, and selection reproduces results CSVs."""
    df = pd.DataFrame({"arm": "x", "protein": "p", "state": ["A"] * 5, "rank": [0, 1, 2, 3, 4], "s": [1.0, 1.0, 0.5, 0.5, 0.9]})
    assert int(pick_best_of_five(df, "s", ascending=False).iloc[0]["rank"]) == 0
    assert int(pick_best_of_five(df, "s", ascending=True).iloc[0]["rank"]) == 2
    assert flag_top_k(df, "s", ascending=True, k=2)["rank"].tolist() == [2, 3]
    assert nearer_holo(1.0, 1.0 + 5e-7) == "tie" and nearer_holo(1.0, 1.1) == "A" and nearer_holo(1.2, 1.1) == "B"
    sel = pd.read_csv(ROOT / "results/pocket_warning/selection_comparison.csv")
    for arm in ("scale15", "scale12"):
        sub = OOF[OOF.arm == arm]
        picks = pick_best_of_five(sub, "ml_risk", ascending=True)
        row = sel[(sel.arm == arm) & (sel.selector == "Held-out ML risk")].iloc[0]
        assert int((picks.wrong_pocket == 0).sum()) == row.bound_accurate
        assert two_ligand_counts(picks) == {"both_own": row.both_own, "both_same": row.both_same, "neither": row.neither}


def test_kabsch_handles_reflection() -> None:
    """A mirrored input must not be matched by an improper rotation: RMSD stays large and the rotation is proper."""
    rng = np.random.default_rng(3)
    core = rng.normal(scale=8.0, size=(50, 3))
    mirrored = core * np.array([1.0, 1.0, -1.0])
    rmsd = kabsch_aligned_rmsd(mirrored, core, mirrored, core)
    assert rmsd > 1.0, rmsd
    x_c, y_c = mirrored.mean(0), core.mean(0)
    u, _, vt = np.linalg.svd((mirrored - x_c).T @ (core - y_c))
    u[:, -1] *= np.sign(np.linalg.det(u @ vt))
    assert np.isclose(np.linalg.det(u @ vt), 1.0)


def test_scores_reproduce_from_models_subset() -> None:
    """Re-score every AURKA and REN model from the CIFs and compare with scores_*.csv (≤ 1e-5 Å)."""
    from triple import aligned_pocket, evaluate, load_case, read_ca, rms
    import csv
    cases = {r["gene"]: r for r in csv.DictReader((ROOT / "cases.csv").open())}
    for gene in ("AURKA", "REN"):
        case = cases[gene]
        base = ROOT / "cases" / case["group"]
        definition = load_case(base / (case["case"] + ".json"))
        seq = definition["sequence"]
        mask = evaluate(definition, base, reference_only=True)
        core, pocket = mask["core_positions"], mask["pocket_positions"]
        crystals = {s: read_ca(definition["states"][s]["crystal"], base, seq)[0] for s in ("apo", "A", "B")}
        refs = {s: aligned_pocket(c, crystals["A"], core, pocket) for s, c in crystals.items()}
        for arm in ("scale15", "scale12"):
            for state in ("apo", "A", "B"):
                job = case[state + "_job"]
                for rank in range(5):
                    path = ROOT / "runs" / arm / "boltz_results_inputs" / "predictions" / job / f"{job}_model_{rank}.cif"
                    coords = read_ca({"path": str(path), "chain": "A", "chain_id_type": "label"}, base, seq)[0]
                    model = aligned_pocket(coords, crystals["A"], core, pocket)
                    row = SCORES[(SCORES.arm == arm) & (SCORES.job == job) & (SCORES["rank"] == rank)].iloc[0]
                    assert abs(rms(model, refs[state]) - row.own_pocket_rmsd) < 1e-5
                    assert abs(rms(model, refs["A"]) - row.rmsd_to_A) < 1e-5 and abs(rms(model, refs["B"]) - row.rmsd_to_B) < 1e-5


def test_lopo_reproduces_heldout_risk() -> None:
    """Re-running the LOPO fit reproduces heldout_risk_scores.csv and the fold coefficients."""
    from pocket_warning.train_eval import run_lopo_cv
    oof, folds = run_lopo_cv(OOF.drop(columns=["ml_risk"]))
    assert np.allclose(oof["ml_risk"], OOF["ml_risk"], atol=1e-9)
    saved = pd.read_csv(ROOT / "results/pocket_warning/lopo_fold_coefficients.csv")
    assert np.allclose(folds[[c for c in folds.columns if c.startswith("coef_")]].to_numpy(),
                       saved[[c for c in saved.columns if c.startswith("coef_")]].to_numpy(), atol=1e-8)
    summary = json.loads((ROOT / "results/pocket_warning/final_model_summary.json").read_text())
    assert summary["n_samples"] == 300 and summary["n_errors"] == int(OOF["wrong_pocket"].sum()) == 133


def test_result_checksums_match_pre_audit_snapshot() -> None:
    """The audit changed no scored or modelled result: every pre-audit checksum still matches."""
    snap = ROOT / "results/provenance/pre_audit_checksums.txt"
    for line in snap.read_text().splitlines():
        digest, name = line.split()
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name


if __name__ == "__main__":
    names = [n for n in dir() if n.startswith("test_")]
    for n in names:
        globals()[n]()
        print(f"ok  {n}")
    print(f"ALL {len(names)} PIPELINE TESTS PASSED")
