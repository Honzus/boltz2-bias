"""Shared loaders, constants and helpers for the supplementary analyses (imported, not run).

OOF = "out-of-fold": the warning-model risk of a prediction comes from a model trained without that
prediction's protein. LOPO = leave-one-protein-out cross-validation.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from analysis.arms import MAIN_ARMS
from analysis.crystal_geometry import BOUND, CUTOFF_A, STATES  # noqa: F401  (re-exported)
from analysis.stats import BOOT_SEED

ROOT = Path(__file__).resolve().parents[2]

SEED = BOOT_SEED
ARMS = MAIN_ARMS
PROTEINS = ("AURKA", "CDK2", "CSNK2A1", "EGFR", "FGFR1", "GRIA2", "GRIN1", "HSP90AA1",
            "MAP4K4", "MAPK14", "MET", "NTRK2", "PYL2", "REN", "TNKS2")

# Risk-direction scores: higher value = more likely to be a wrong pocket.
RISK_SCORES = {
    "ml_risk": ("ml_risk", +1.0),
    "confidence_score": ("confidence_score", -1.0),
    "ligand_iptm": ("ligand_iptm", -1.0),
    "local_pocket_plddt": ("local_pocket_plddt", -1.0),
}

# Structural superfamily of each benchmark protein (fold-level grouping used for the
# leave-one-superfamily-out ablation). Kinases share the bilobal protein-kinase fold.
SUPERFAMILY: Dict[str, str] = {
    "AURKA": "protein_kinase", "CDK2": "protein_kinase", "CSNK2A1": "protein_kinase",
    "EGFR": "protein_kinase", "FGFR1": "protein_kinase", "MAP4K4": "protein_kinase",
    "MAPK14": "protein_kinase", "MET": "protein_kinase", "NTRK2": "protein_kinase",
    "GRIA2": "iGluR_ligand_binding_domain", "GRIN1": "iGluR_ligand_binding_domain",
    "HSP90AA1": "GHKL_ATPase", "PYL2": "START_PYL_receptor",
    "REN": "aspartic_protease", "TNKS2": "PARP_catalytic",
}


def load_scores() -> pd.DataFrame:
    """All rows of data/scores/scores_<arm>.csv for the two main arms, plus ``accurate`` (pocket RMSD <= 2.0 angstrom)."""
    frames = [pd.read_csv(ROOT / "data" / "scores" / f"scores_{arm}.csv") for arm in ARMS]
    df = pd.concat(frames, ignore_index=True)
    df["accurate"] = (df["own_pocket_rmsd"] <= CUTOFF_A).astype(int)
    assert (df["accurate"] == 1 - df["wrong_pocket"]).all()
    return df


def load_oof() -> pd.DataFrame:
    """Out-of-fold warning-model risks (results/pocket_warning/heldout_risk_scores.csv): 300 bound predictions, each
    scored by a model trained on the other 14 proteins.
    """
    df = pd.read_csv(ROOT / "results/pocket_warning/heldout_risk_scores.csv")
    assert len(df) == 300 and df["ml_risk"].notna().all()
    return df


def load_cases_csv() -> List[dict]:
    """Rows of data/cases.csv (one per protein: gene, group, case and the three job names)."""
    with (ROOT / "data" / "cases.csv").open() as fh:
        return list(csv.DictReader(fh))


def load_case_json(gene: str) -> dict:
    """Validated case definition (sequence, core and pocket residues, crystal files) of one protein."""
    from analysis.crystal_geometry import load_case  # noqa: WPS433
    return load_case(ROOT / "data" / "cases" / "moving" / f"{gene}.json")


def risk_values(df: pd.DataFrame, name: str) -> np.ndarray:
    """Column of risk score ``name`` oriented so that a higher value means a wrong pocket is more likely."""
    col, sign = RISK_SCORES[name]
    return sign * df[col].to_numpy(dtype=float)


def r4(x) -> float:
    """Round to 4 decimals and return a plain float."""
    return float(round(float(x), 4))


def write_csv(df: pd.DataFrame, out_dir: Path, name: str) -> Path:
    """Write ``df`` to ``out_dir/name`` (creating the directory, no index column) and return the path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    df.to_csv(path, index=False)
    return path


def write_json(obj, path: Path) -> None:
    """Write ``obj`` as indented JSON, converting numpy numbers and arrays."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_json_default) + "\n")


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")
