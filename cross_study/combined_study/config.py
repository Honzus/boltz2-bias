"""Where the files of this study are, and which proteins it covers. Imported, not run.

What it does
    `StudyPaths` gives every other module the location of the inputs and outputs. Every path
    is relative to the repository. The three registries below name the proteins of the study.

Reads   nothing itself. The inputs are in data/: a copy of the files this study needs from the
        two upstream repositories (see data/cohort_a/SOURCE.md and data/cohort_b/SOURCE.md).
Writes  nothing itself. Outputs go to results/, or to another directory if one is given
        (`python -m combined_study.run_all --out-dir DIR`).

"Cohort A" and "Cohort B" are the two upstream studies that this repository combines.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple


# The superfamily of each of the 15 Cohort A proteins. A superfamily is a group of proteins that
# share an ancestor and have the same overall 3D shape; 9 of the 15 are protein kinases. Used for
# "leave-one-superfamily-out" cross-validation: test on one superfamily, train on the other five.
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

# The four proteins that occur in both cohorts, as (name in Cohort A, name in Cohort B).
# Table t3 puts the results of the two cohorts for these proteins side by side.
BRIDGE_TARGETS: Tuple[Tuple[str, str], ...] = (
    ("GRIA2", "GRIA2"),
    ("MAPK14", "MK14"),
    ("EGFR", "EGFR"),
    ("HSP90AA1", "HSP90A"),
)

# Five more Cohort B proteins that table t3 lists (they are not part of Cohort A).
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
        """Where the tables t1..t10 (CSV files) are written."""
        return self.results_dir / "tables"

    @property
    def figures_dir(self) -> Path:
        """Where the figures fig1..fig6 (SVG and PNG files) are written."""
        return self.results_dir / "figures"

    def require(self, path: Path, label: str = "input file") -> Path:
        """Return `path` unchanged if it exists; otherwise stop with a message that names `label`."""
        if not path.exists():
            raise FileNotFoundError(
                f"Required {label} not found: {path}. "
                f"The inputs are part of this repository (data/); run `make check-inputs`."
            )
        return path
