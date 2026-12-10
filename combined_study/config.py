"""Paths and protein registries for ml-project-combined.

Every path is relative to the repository. Inputs are read from data/ (a copy of the files this
study needs from the two upstream repositories; see data/cohort_a/SOURCE.md and
data/cohort_b/SOURCE.md) and outputs are written to results/, or to another directory if one
is given (`python -m combined_study.run_all --out-dir DIR`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple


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


@dataclass(frozen=True)
class StudyPaths:
    """Filesystem paths of the study: inputs under data/, outputs under results/ (or under `out_dir`)."""

    combined_root: Path
    out_dir: Optional[Path] = None  # write tables/ and figures/ here instead of results/ (None = results/)

    @classmethod
    def resolve(cls, out_dir: Optional[Path] = None) -> "StudyPaths":
        """Paths of this repository; `out_dir` redirects the outputs (inputs always come from data/)."""
        return cls(combined_root=Path(__file__).resolve().parents[1], out_dir=out_dir)

    @property
    def cohort_a_dir(self) -> Path:
        """Cohort A inputs: tables copied from ml-project2-2."""
        return self.combined_root / "data" / "cohort_a"

    @property
    def cohort_a_predictions_dir(self) -> Path:
        """Cohort A Boltz-2 predictions: <arm>/<PROTEIN>_<A|B>/*.cif and confidence_*.json."""
        return self.cohort_a_dir / "predictions"

    @property
    def cohort_b_tables_dir(self) -> Path:
        """Cohort B inputs: stage*.csv tables copied from ml-project2."""
        return self.combined_root / "data" / "cohort_b" / "tables"

    @property
    def results_dir(self) -> Path:
        """Output directory: results/ in the repository unless `out_dir` was given."""
        if self.out_dir is not None:
            return self.out_dir
        return self.combined_root / "results"

    @property
    def tables_dir(self) -> Path:
        return self.results_dir / "tables"

    @property
    def figures_dir(self) -> Path:
        return self.results_dir / "figures"

    def require(self, path: Path, label: str = "input file") -> Path:
        if not path.exists():
            raise FileNotFoundError(
                f"Required {label} not found: {path}. "
                f"The inputs are part of this repository (data/); run `make check-inputs`."
            )
        return path
