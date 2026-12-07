"""Shared loaders, constants and helpers for the supplementary analyses."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

SEED = 20251206
ARMS = ("scale15", "scale12")
STATES = ("apo", "A", "B")
BOUND = ("A", "B")
CUTOFF_A = 2.0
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
    frames = [pd.read_csv(ROOT / f"scores_{arm}.csv") for arm in ARMS]
    df = pd.concat(frames, ignore_index=True)
    df["accurate"] = (df["own_pocket_rmsd"] <= CUTOFF_A).astype(int)
    assert (df["accurate"] == 1 - df["wrong_pocket"]).all()
    return df


def load_oof() -> pd.DataFrame:
    df = pd.read_csv(ROOT / "results/pocket_warning/heldout_risk_scores.csv")
    assert len(df) == 300 and df["ml_risk"].notna().all()
    return df


def load_features() -> pd.DataFrame:
    return pd.read_csv(ROOT / "results/features_bound.csv")


def load_cases_csv() -> List[dict]:
    with (ROOT / "cases.csv").open() as fh:
        return list(csv.DictReader(fh))


def load_case_json(gene: str) -> dict:
    from triple import load_case  # noqa: WPS433
    return load_case(ROOT / "cases" / "moving" / f"{gene}.json")


def risk_values(df: pd.DataFrame, name: str) -> np.ndarray:
    col, sign = RISK_SCORES[name]
    return sign * df[col].to_numpy(dtype=float)


def holm(pvalues: Sequence[float]) -> List[float]:
    """Holm step-down adjusted p-values (family-wise error control)."""
    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adjusted = np.empty(m)
    running = 0.0
    for i, idx in enumerate(order):
        running = max(running, (m - i) * p[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted.tolist()


def r4(x) -> float:
    return float(round(float(x), 4))


def write_csv(df: pd.DataFrame, out_dir: Path, name: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    df.to_csv(path, index=False)
    return path


def write_json(obj, path: Path) -> None:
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
