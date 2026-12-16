"""The eight benchmark "arms" (one Boltz run of 45 inputs x 5 samples each).

An arm is one combination of random seed, MSA depth (number of aligned homologs given to
Boltz) and ``step_scale`` (diffusion sampling temperature; lower = more diverse samples).
This registry is the single source of truth for arm names and paths; every analysis script
imports it instead of keeping its own copy.

Reads nothing and writes nothing; it is imported, not run. Seed 0 and seed 1 differ only in
the random seed of Boltz sampling (and, for the 32-sequence arms, of the MSA subsample).
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]

# (name, seed, msa_depth, step_scale, run_rel, scores_rel) -- order is part of the output contract.
ARM_REGISTRY: Tuple[Tuple[str, int, int, float, str, str], ...] = tuple(
    (name, seed, depth, scale, f"runs/{name}", f"data/scores/scores_{name}.csv")
    for name, seed, depth, scale in (
        ("scale15", 0, 256, 1.5),
        ("scale12", 0, 256, 1.2),
        ("msa32_scale15", 0, 32, 1.5),
        ("msa32_scale12", 0, 32, 1.2),
        ("seed1_msa256_scale15", 1, 256, 1.5),
        ("seed1_msa256_scale12", 1, 256, 1.2),
        ("seed1_msa32_scale15", 1, 32, 1.5),
        ("seed1_msa32_scale12", 1, 32, 1.2),
    )
)

# The two arms of the original 450-prediction benchmark (seed 0, MSA 256).
MAIN_ARMS = ("scale15", "scale12")


def arm_names() -> Tuple[str, ...]:
    """Names of all eight arms, in registry order."""
    return tuple(entry[0] for entry in ARM_REGISTRY)


def available_arms(arms_filter: Optional[Sequence[str]] = None, root: Path = ROOT) -> List[tuple]:
    """Registry entries (optionally filtered by name) whose run directory and score CSV exist.

    Returns ``(name, seed, msa_depth, step_scale, run_path, score_path)`` with absolute paths.
    """
    found = []
    for name, seed, depth, scale, run_rel, score_rel in ARM_REGISTRY:
        if arms_filter and name not in arms_filter:
            continue
        run_path, score_path = root / run_rel, root / score_rel
        if run_path.is_dir() and score_path.is_file():
            found.append((name, seed, depth, scale, run_path, score_path))
    return found
