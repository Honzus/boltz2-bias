"""Path resolution, target mappings, and SHA-256 provenance verification for ml-project-combined.

All upstream paths from ml-project2-2 (matched-triple diffusion benchmark) and
ml-project2 (population-scale PDB benchmark & Stage 4 causal/counterfactual diagnostics)
are read strictly read-only.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple


SUPERFAMILY_MAP: Dict[str, str] = {
    "AURKA": "protein_kinase",
    "CDK2": "protein_kinase",
    "CSNK2A1": "protein_kinase",
    "EGFR": "protein_kinase",
    "FGFR1": "protein_kinase",
    "MAP4K4": "protein_kinase",
    "MAPK14": "protein_kinase",
    "MET": "protein_kinase",
    "NTRK2": "protein_kinase",
    "GRIA2": "iglu_lbd",
    "GRIN1": "iglu_lbd",
    "HSP90AA1": "hsp90_atpase",
    "PYL2": "abscisic_receptor_start",
    "REN": "aspartic_protease",
    "TNKS2": "parp_artd",
}

# Shared proteins bridging Cohort A (ml-project2-2) and Cohort B (ml-project2)
BRIDGE_TARGETS: Tuple[Tuple[str, str], ...] = (
    ("GRIA2", "GRIA2"),
    ("MAPK14", "MK14"),
    ("EGFR", "EGFR"),
    ("HSP90AA1", "HSP90A"),
)

# Additional Cohort B mechanistic & specificity exemplars
MECHANISTIC_EXEMPLARS: Tuple[str, ...] = (
    "BACE1",
    "INHA",
    "PKM2",
    "TP53",
    "PPARG",
)

UPSTREAM_TRIPLES_FILES: Tuple[str, ...] = (
    "cases.csv",
    "reference_origins.csv",
    "scores_scale15.csv",
    "scores_scale12.csv",
    "results/features_bound.csv",
    "results/pocket_warning/heldout_risk_scores.csv",
    "results/benchmark/master_comparison_table.csv",
)

UPSTREAM_ENSEMBLE_FILES: Tuple[str, ...] = (
    "reports/tables/stage1_verdicts.csv",
    "reports/tables/stage2_primary.csv",
    "reports/tables/stage3_q1_apo_tier.csv",
    "reports/tables/stage3_q2_verdicts.csv",
    "reports/tables/stage3_q2_per_residue.csv",
    "reports/tables/stage3_q2_per_tier.csv",
    "reports/tables/stage3_specificity.csv",
    "reports/tables/stage4_audit_per_tier.csv",
    "reports/tables/stage4_audit_per_target.csv",
    "reports/tables/stage4_hygiene_pr_pass.csv",
    "reports/tables/stage4_backbone_sidechain.csv",
    "reports/tables/stage4_subspace_pca.csv",
    "reports/tables/stage4_calibration_targets.csv",
    "reports/tables/stage4_phase2_arms.csv",
    "reports/tables/stage4_phase2b_q1.csv",
    "reports/tables/stage4_phase3_push.csv",
    "reports/tables/stage4_phase3_null.csv",
    "reports/tables/stage4_phase3_decoys.csv",
    "reports/tables/stage4_mitigation_m1_gate_sweep.csv",
    "reports/tables/stage4_mitigation_m1_stability.csv",
    "reports/tables/stage4_mitigation_m2_selection.csv",
    "reports/tables/stage4_mitigation_m3_multimsa.csv",
)


@dataclass(frozen=True)
class StudyPaths:
    """Resolved filesystem paths for the combined study and read-only upstream repos."""

    combined_root: Path
    triples_root: Path
    ensemble_root: Path

    @classmethod
    def resolve(cls) -> "StudyPaths":
        combined_root = Path(__file__).resolve().parents[2]
        triples_env = os.environ.get("ML_PROJ2_TRIPLES")
        ensemble_env = os.environ.get("ML_PROJ2_ENSEMBLE")
        triples_root = Path(triples_env).resolve() if triples_env else (combined_root.parent / "ml-project2-2").resolve()
        ensemble_root = Path(ensemble_env).resolve() if ensemble_env else (combined_root.parent / "ml-project2").resolve()
        return cls(
            combined_root=combined_root,
            triples_root=triples_root,
            ensemble_root=ensemble_root,
        )

    @property
    def results_dir(self) -> Path:
        return self.combined_root / "results"

    @property
    def tables_dir(self) -> Path:
        return self.results_dir / "tables"

    @property
    def figures_dir(self) -> Path:
        return self.results_dir / "figures"

    def require(self, path: Path, label: str = "upstream file") -> Path:
        if not path.exists():
            raise FileNotFoundError(
                f"Required {label} not found: {path}. "
                f"Set ML_PROJ2_TRIPLES / ML_PROJ2_ENSEMBLE if upstream repos moved."
            )
        return path


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def count_csv_data_rows(path: Path) -> int:
    """Count non-header lines in a CSV file."""
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        n_lines = sum(1 for _ in fh)
    return max(0, n_lines - 1)


def write_provenance_manifest(paths: StudyPaths) -> Dict[str, object]:
    """Audit and write SHA-256 hashes and row counts for all upstream source CSVs."""
    paths.results_dir.mkdir(parents=True, exist_ok=True)
    paths.tables_dir.mkdir(parents=True, exist_ok=True)
    paths.figures_dir.mkdir(parents=True, exist_ok=True)

    records: List[Dict[str, object]] = []
    for source_tag, root, rel_list in (
        ("ml-project2-2", paths.triples_root, UPSTREAM_TRIPLES_FILES),
        ("ml-project2", paths.ensemble_root, UPSTREAM_ENSEMBLE_FILES),
    ):
        for rel in rel_list:
            full_path = paths.require(root / rel, label=f"{source_tag}:{rel}")
            records.append({
                "source_repo": source_tag,
                "relative_path": rel,
                "sha256": sha256_file(full_path),
                "bytes": full_path.stat().st_size,
                "data_rows": count_csv_data_rows(full_path),
            })

    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "combined_root": str(paths.combined_root),
        "triples_root": str(paths.triples_root),
        "ensemble_root": str(paths.ensemble_root),
        "n_upstream_files": len(records),
        "files": records,
    }
    out_path = paths.results_dir / "provenance_manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
