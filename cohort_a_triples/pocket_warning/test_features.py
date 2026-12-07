"""Rigorous unit tests for zero-leakage feature extraction (pocket_warning/features.py)."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np

from pocket_warning.features import (
    compute_group_peer_disagreement,
    extract_features_for_arm,
    kabsch_aligned_rmsd,
)

ROOT = Path(__file__).resolve().parents[1]


def test_zero_leakage_source_audit() -> None:
    """Confirm features.py never imports triple.py or references crystal directories/labels."""
    src = (ROOT / "pocket_warning" / "features.py").read_text()
    tree = ast.parse(src)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
    assert "triple" not in imported, "features.py must not import crystal scoring module triple.py"
    # Inspect non-docstring string literals and identifiers in the AST
    code_tokens = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            code_tokens.add(node.id)
        elif isinstance(node, ast.Attribute):
            code_tokens.add(node.attr)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            code_tokens.add(node.value)
    # Remove module/function docstrings from string-constant check
    docstrings = {
        ast.get_docstring(node, clean=False)
        for node in ast.walk(tree)
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef))
    }
    code_tokens -= docstrings
    for forbidden in ("structures", "cases/moving", "own_pocket_rmsd", "wrong_pocket", "nearer_holo"):
        assert not any(forbidden in tok for tok in code_tokens), (
            f"Forbidden crystal reference {forbidden!r} found in features.py executable code"
        )


def test_kabsch_rigid_invariance_and_exact_pocket_shift() -> None:
    """Verify Kabsch alignment is invariant to global SE(3) transforms and recovers exact pocket shifts."""
    rng = np.random.default_rng(42)
    core = rng.normal(scale=10.0, size=(80, 3))
    pocket = rng.normal(scale=4.0, size=(20, 3)) + np.array([15.0, 0.0, 0.0])

    # Random proper rotation (det = +1) and translation
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, -1] *= -1
    translation = np.array([12.3, -45.6, 78.9])

    # 1. Pure global rigid transform -> 0.0 A RMSD
    core_rot = core @ q + translation
    pocket_rot = pocket @ q + translation
    rmsd_zero = kabsch_aligned_rmsd(core_rot, core, pocket_rot, pocket)
    assert rmsd_zero < 1e-10, f"Expected ~0 RMSD under rigid transform, got {rmsd_zero}"

    # 2. Known 3.0 A shift of every pocket atom along x (in fixed frame), plus random global SE(3)
    shift_vec = np.array([3.0, 0.0, 0.0])
    pocket_shifted_rot = (pocket + shift_vec) @ q + translation
    rmsd_shift = kabsch_aligned_rmsd(core_rot, core, pocket_shifted_rot, pocket)
    assert abs(rmsd_shift - 3.0) < 1e-10, f"Expected 3.0 A RMSD, got {rmsd_shift}"


def test_peer_disagreement_median_and_symmetry() -> None:
    """Verify union-pocket median peer RMSD on a synthetic 5-sample ensemble with known displacements."""
    rng = np.random.default_rng(7)
    n_res = 60
    base_coords = {i: rng.normal(scale=10.0, size=3) for i in range(1, n_res + 1)}
    union_pocket = list(range(10, 20))  # 10 pocket residues

    # Build 5 models where model k has pocket shifted along x by s_k in [0, 0, 0, 2, 6] A
    # plus an arbitrary global rigid rotation + translation.
    shifts = [0.0, 0.0, 0.0, 2.0, 6.0]
    models = []
    for idx, s in enumerate(shifts):
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(q) < 0:
            q[:, -1] *= -1
        t = rng.normal(scale=20.0, size=3)
        ca = {}
        for pos, xyz in base_coords.items():
            vec = xyz + (np.array([s, 0.0, 0.0]) if pos in union_pocket else 0.0)
            ca[pos] = vec @ q + t
        # Give slightly different subsets of union_pocket per model to test union behavior
        sub_contacts = union_pocket[:8] if idx % 2 == 0 else union_pocket[2:]
        models.append({"ca_coords": ca, "contact_residues": sub_contacts})

    medians, no_peers, insuff, n_union = compute_group_peer_disagreement(models)
    assert n_union == 10
    assert not any(no_peers) and not any(insuff)
    # Pairwise distances to peers:
    # s=0 -> peers [0, 0, 2, 6] -> median = 1.0
    # s=2 -> peers [2, 2, 2, 4] -> median = 2.0
    # s=6 -> peers [6, 6, 6, 4] -> median = 6.0
    expected = [1.0, 1.0, 1.0, 2.0, 6.0]
    for got, exp in zip(medians, expected):
        assert abs(got - exp) < 1e-9, f"Expected median {exp}, got {got}"


def test_pilot_bound_extraction() -> None:
    """Prototype verification on the 30 ligand-bound models in baseline/models."""
    rows = extract_features_for_arm(
        ROOT / "baseline" / "models",
        arm="pilot",
    )
    assert len(rows) == 30, f"Expected 30 bound pilot rows, got {len(rows)}"
    for r in rows:
        assert math.isfinite(r["confidence_score"]), r
        assert math.isfinite(r["ligand_iptm"]), r
        assert math.isfinite(r["local_pocket_plddt"]), r
        assert 0.0 <= r["local_pocket_plddt"] <= 100.0, r
        assert r["n_contact_residues"] >= 5, f"Suspiciously small contact pocket: {r}"
        assert r["flag_empty_pocket"] == 0, r
        assert r["flag_missing_ligand"] == 0, r
        # Pilot has 1 sample per input -> peer disagreement must be explicitly flagged
        assert r["flag_no_peers"] == 1, r
        assert math.isnan(r["peer_pocket_rmsd_median"]), r


if __name__ == "__main__":
    test_zero_leakage_source_audit()
    test_kabsch_rigid_invariance_and_exact_pocket_shift()
    test_peer_disagreement_median_and_symmetry()
    test_pilot_bound_extraction()
    print("ALL FEATURE EXTRACTOR UNIT TESTS PASSED!")
