"""Compute, from the predictions alone, the features that may reveal a wrongly predicted pocket.

What it does
    Boltz-2 predicts the 3D shape of a protein together with a small molecule (the "ligand")
    bound to it. The part of the protein that touches the ligand is the "pocket". For each
    ligand-bound input Boltz-2 was run 5 times (5 "samples"). This module turns every sample
    into one table row with ten numbers ("features") that a warning method can use to flag a
    sample whose pocket is probably wrong:

    Confidence values that Boltz-2 reports itself, and agreement among the 5 samples
      1. confidence_score          overall confidence of the sample (0..1)
      2. ligand_iptm               confidence in how protein and ligand sit together (0..1)
      3. local_pocket_plddt        mean pLDDT of the pocket residues; pLDDT is the per-residue
                                   confidence (0..100)
      4. peer_pocket_rmsd_median   how far the pocket of this sample is from the pockets of the
                                   other 4 samples (median RMSD, in Angstrom)
    Geometry checks between protein atoms and ligand atoms
      5. min_interatomic_dist_A    smallest protein-ligand atom distance
      6. n_clashes_lt_2p0A         number of protein-ligand atom pairs closer than 2.0 A
      7. max_vdw_overlap_A         largest van der Waals overlap (PoseBusters rule, see below)
      8. posebusters_clash_flag    1 if that overlap is above 0
      9. severe_clash_flag         1 if that overlap is at least 0.25 A
     10. peer_ligand_rmsd_median_A how far the ligand of this sample is from the ligands of the
                                   other 4 samples (median RMSD, in Angstrom)

    The features must not use the experimental answer (the crystal reference or any label
    derived from it), otherwise a warning method built on them would be cheating. This module
    therefore opens only predicted files. Two tests check that: tests/test_clash_features.py
    scans this source file for imports and names that would give access to the answer, and
    tests/test_file_access.py records which files the code opens when it runs.

Words used below
    Angstrom (A)       unit of length, 1e-10 m; a carbon-carbon bond is about 1.5 A long.
    residue            one amino acid of the protein chain; residues are numbered 1, 2, 3, ...
    heavy atom         any atom that is not hydrogen. Only heavy atoms are used.
    C-alpha (CA)       one backbone carbon atom per residue; used as "the position" of a residue.
    RMSD               root-mean-square distance between matched atoms of two samples.
    Kabsch alignment   the rotation and shift that best superimposes two sets of points.
    van der Waals      a table value for the size of an atom of a given element. Atoms of two
    (vdW) radius       molecules that sit closer than their radii allow overlap, which real
                       molecules avoid. Such an overlap is called a "clash".
    PoseBusters        a published set of plausibility checks for predicted ligand positions
                       (Buttenschoen et al., 2024). Its clash rule: two atoms overlap if they
                       are closer than 0.75 x (sum of their vdW radii).
    mmCIF (.cif)       text format for one 3D model of a molecule: one row per atom.

Reads   data/cohort_a/predictions/<arm>/<PROTEIN>_<A|B>/<PROTEIN>_<A|B>_model_<0..4>.cif
        and, next to each .cif, confidence_<PROTEIN>_<A|B>_model_<0..4>.json
Writes  results/tables/t6_bound300_physics_features.csv
        (300 rows = 15 proteins x 2 ligands x 2 arms x 5 samples)

Run     make features
        = python -m combined_study.run_all --only features
        (this module has no command line of its own; run_all calls extract_bound_physics_features)
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Sequence, Set, Tuple

import gemmi
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist


# Features 1-4 of the list above. The upstream study (ml-project2-2) used exactly these four;
# warning_evaluation.py trains its baseline model on them.
INTERNAL_FEATURE_COLS: Tuple[str, ...] = (
    "confidence_score",
    "ligand_iptm",
    "local_pocket_plddt",
    "peer_pocket_rmsd_median",
)

# Each predicted file has two chains (molecules): Boltz-2 names the protein "A" and the ligand "B".
PROTEIN_CHAIN = "A"
LIGAND_CHAIN = "B"

# Each protein was predicted with two different ligands, called ligand A and ligand B. The input
# directories are named <PROTEIN>_A and <PROTEIN>_B. (Unrelated to the chain names above.)
BOUND_STATES = ("A", "B")

# Hydrogen and its isotopes. Hydrogen atoms are skipped everywhere in this module.
HYDROGEN_SYMBOLS = frozenset({"H", "D", "T"})

# A residue belongs to the pocket if one of its heavy atoms is at most this far from a ligand heavy atom.
POCKET_CONTACT_CUTOFF_A = 5.0

# Feature 6 counts protein-ligand atom pairs closer than this. Heavy atoms that are not chemically
# bonded to each other normally stay further apart.
CLOSE_PAIR_DISTANCE_A = 2.0

# Van der Waals radii in Angstrom per chemical element (upper case), from the table of Bondi.
BONDI_VDW_RADII: Dict[str, float] = {
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "S": 1.80,
    "P": 1.80,
    "F": 1.47,
    "CL": 1.75,
    "BR": 1.85,
    "I": 1.98,
    "B": 1.92,
    "SI": 2.10,
    "SE": 1.90,
}
# Radius used for an element that is not in the table (the value for carbon).
DEFAULT_VDW_RADIUS = 1.70
# PoseBusters rule: two atoms overlap if their distance is below 0.75 x (sum of their vdW radii).
POSEBUSTERS_VDW_SCALE = 0.75
# An overlap of at least this many Angstrom is called a severe clash (feature 9).
SEVERE_CLASH_OVERLAP_A = 0.25

# A rotation in 3D is only determined by at least three points.
MIN_ATOMS_FOR_ALIGNMENT = 3

# The columns read from the atom table (`_atom_site`) of an mmCIF file, in this order.
ATOM_SITE_COLUMNS = [
    "group_PDB",           # ATOM or HETATM (not used)
    "label_asym_id",       # chain name
    "label_atom_id",       # atom name, e.g. CA
    "label_seq_id",        # residue number in the protein sequence ("." for ligand atoms)
    "pdbx_PDB_model_num",  # model number; only model 1 is read
    "label_alt_id",        # label of an alternative position of the same atom ("." if there is none)
    "occupancy",           # fraction of molecules that have the atom at this position (1 = all)
    "Cartn_x",             # x, y, z position in Angstrom
    "Cartn_y",
    "Cartn_z",
    "type_symbol",         # chemical element
    "B_iso_or_equiv",      # Boltz-2 stores the pLDDT confidence here
    "label_comp_id",       # residue (or ligand) name
    "auth_seq_id",         # residue number as printed in the file
]
# An mmCIF file can hold several models; a Boltz-2 file holds one, with number 1.
FIRST_MODEL = "1"
# The two ways an mmCIF file says "this atom has no alternative position".
NO_ALTERNATIVE_POSITION = (".", "?")

# Where the predictions sit inside one upstream Boltz run directory. The `model_file` column
# keeps this upstream-relative form, which is also how the upstream score tables name each sample.
UPSTREAM_PREDICTIONS_SUBDIR = "boltz_results_inputs/predictions"

# "Not a number": the value of a feature that could not be computed.
NAN = float("nan")

# Clash features of a sample without ligand atoms (or without protein atoms): nothing can be measured.
NO_CLASH_METRICS: Dict[str, float] = {
    "min_interatomic_dist_A": NAN,
    "n_clashes_lt_2p0A": 0,
    "max_vdw_overlap_A": NAN,
    "posebusters_clash_flag": 0,
    "severe_clash_flag": 0,
}

# A ligand atom is identified by (residue number, residue name, atom name), all as text.
LigandAtomKey = Tuple[str, str, str]
# Result of kabsch_transform: (centre of the moved points, centre of the fixed points, rotation matrix).
Superposition = Tuple[np.ndarray, np.ndarray, np.ndarray]


class AtomRow(NamedTuple):
    """One usable heavy-atom row of the atom table."""

    chain: str
    atom_name: str
    element: str  # upper case, e.g. "C" or "CL"
    xyz: np.ndarray  # position, shape (3,), in Angstrom
    b_factor: float  # the pLDDT confidence of the atom's residue
    seq_id: str  # residue number in the protein sequence, as text
    residue_name: str
    residue_number: str  # residue number as printed in the file, as text
    priority: Tuple[float, int, str]  # if an atom is listed twice, the row with the smaller priority is kept


@dataclass
class ParsedSample:
    """What is kept from one predicted .cif file."""

    ca_coords: Dict[int, np.ndarray]  # residue number -> C-alpha position
    ca_plddt: Dict[int, float]  # residue number -> pLDDT
    ligand_coords: Dict[LigandAtomKey, np.ndarray]  # ligand heavy atom -> position
    pocket_residues: List[int]  # residue numbers within POCKET_CONTACT_CUTOFF_A of the ligand, sorted
    local_pocket_plddt: float  # feature 3 (NaN if it cannot be computed)
    clash_metrics: Dict[str, float]  # features 5-9
    missing_ligand: bool  # the file has no ligand heavy atom
    empty_pocket: bool  # no residue is near the ligand
    missing_ca_in_pocket: bool  # a pocket residue has no C-alpha atom with a pLDDT value


def kabsch_transform(mobile_align: np.ndarray, fixed_align: np.ndarray) -> Superposition:
    """Kabsch alignment: the rotation and shift that best superimposes `mobile_align` on `fixed_align`.

    Both arrays are (n, 3) positions of the same n atoms in two samples. To move any points
    `p` of the mobile sample into the frame of the fixed one: (p - mobile_centre) @ rotation + fixed_centre.
    The rotation is proper, i.e. it never mirrors the molecule.
    """
    if mobile_align.shape != fixed_align.shape or mobile_align.ndim != 2 or mobile_align.shape[1] != 3:
        raise ValueError("Alignment arrays must have identical shape (N, 3).")
    if len(mobile_align) < MIN_ATOMS_FOR_ALIGNMENT:
        raise ValueError("Need at least 3 atoms for Kabsch superposition.")

    mobile_centre = mobile_align.mean(axis=0)
    fixed_centre = fixed_align.mean(axis=0)
    covariance = (mobile_align - mobile_centre).T @ (fixed_align - fixed_centre)
    u, _, vt = np.linalg.svd(covariance)
    # u @ vt is the best rotation, except that it can be a mirror image (determinant -1).
    # Flipping the last column of u turns a mirror image back into a rotation.
    det_sign = np.sign(np.linalg.det(u @ vt))
    if det_sign == 0:
        det_sign = 1.0
    u[:, -1] *= det_sign
    rotation = u @ vt
    return mobile_centre, fixed_centre, rotation


def rmsd_after_superposition(mobile: np.ndarray, fixed: np.ndarray, superposition: Superposition) -> float:
    """RMSD between matched (n, 3) points of two samples, after moving `mobile` with a Kabsch alignment."""
    mobile_centre, fixed_centre, rotation = superposition
    diff = ((mobile - mobile_centre) @ rotation + fixed_centre) - fixed
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def compute_steric_metrics(
    prot_xyz: np.ndarray,
    prot_elems: Sequence[str],
    lig_xyz: np.ndarray,
    lig_elems: Sequence[str],
) -> Dict[str, float]:
    """Clash features 5-9 from the heavy-atom positions and elements of protein and ligand.

    "Steric" means "about atoms getting in each other's way". The overlap of an atom pair is
    POSEBUSTERS_VDW_SCALE x (sum of the two vdW radii) minus their distance; above 0 is a clash.
    """
    distances = cdist(prot_xyz, lig_xyz)  # distances[i, j] = protein atom i to ligand atom j
    prot_radii = np.array([BONDI_VDW_RADII.get(el, DEFAULT_VDW_RADIUS) for el in prot_elems], dtype=np.float64)
    lig_radii = np.array([BONDI_VDW_RADII.get(el, DEFAULT_VDW_RADIUS) for el in lig_elems], dtype=np.float64)
    allowed_distances = POSEBUSTERS_VDW_SCALE * (prot_radii[:, None] + lig_radii[None, :])
    overlaps = allowed_distances - distances
    max_overlap = float(max(0.0, float(overlaps.max())))
    return {
        "min_interatomic_dist_A": float(distances.min()),
        "n_clashes_lt_2p0A": int(np.sum(distances < CLOSE_PAIR_DISTANCE_A)),
        "max_vdw_overlap_A": max_overlap,
        "posebusters_clash_flag": int(max_overlap > 0.0),
        "severe_clash_flag": int(max_overlap >= SEVERE_CLASH_OVERLAP_A),
    }


def parse_atom_row(row: Sequence[str]) -> Optional[AtomRow]:
    """Turn one row of the atom table into an AtomRow, or None if the row is not used.

    Not used: other models than the first, other chains than protein and ligand, hydrogen atoms,
    and rows with unreadable numbers or an occupancy that is not above 0.
    """
    (_, chain, atom_name, seq_id, model, alt_id, occupancy_text, x, y, z,
     element_text, b_factor_text, residue_name, residue_number) = row
    if model != FIRST_MODEL:
        return None
    if chain != PROTEIN_CHAIN and chain != LIGAND_CHAIN:
        return None
    element = element_text.strip().upper()
    if element in HYDROGEN_SYMBOLS:
        return None
    try:
        occupancy = float(occupancy_text)
        xyz = np.array([float(x), float(y), float(z)], dtype=np.float64)
        b_factor = float(b_factor_text)
    except ValueError:
        return None
    if not np.isfinite(occupancy) or occupancy <= 0.0 or not np.isfinite(xyz).all():
        return None

    # A file may list one atom at several alternative positions. Prefer the highest occupancy,
    # then "no label", then label "A", then the other labels in alphabetical order.
    alt_rank = 0 if alt_id in NO_ALTERNATIVE_POSITION else (1 if alt_id == "A" else 2)
    priority = (-occupancy, alt_rank, alt_id)
    return AtomRow(chain, atom_name, element, xyz, b_factor, seq_id, residue_name, residue_number, priority)


def keep_preferred(best: dict, key: object, priority: Tuple[float, int, str], value: tuple) -> None:
    """Store (priority, value) under `key`, unless `best` already has an entry there with a priority that is not larger."""
    if key not in best or priority < best[key][0]:
        best[key] = (priority, value)


def without_priority(best: dict) -> dict:
    """Turn the {key: (priority, value)} dict filled by keep_preferred into {key: value}, keeping the order."""
    return {key: value for key, (_, value) in best.items()}


def read_heavy_atoms(cif_path: Path) -> Tuple[dict, dict, dict]:
    """Read the protein and ligand heavy atoms of one predicted .cif file.

    Returns three dicts, each in the order in which the atoms first appear in the file:
      protein atoms  (residue number, atom name) -> (position, element)
      ligand atoms   (residue number, residue name, atom name) -> (position, element)
      C-alpha atoms  residue number -> (position, pLDDT)
    """
    block = gemmi.cif.read(str(cif_path)).sole_block()
    protein_atoms: dict = {}
    ligand_atoms: dict = {}
    ca_atoms: dict = {}
    for row in block.find("_atom_site.", ATOM_SITE_COLUMNS):
        atom = parse_atom_row(row)
        if atom is None:
            continue
        if atom.chain == PROTEIN_CHAIN:
            if not atom.seq_id.isdigit():
                continue
            residue = int(atom.seq_id)
            keep_preferred(protein_atoms, (residue, atom.atom_name), atom.priority, (atom.xyz, atom.element))
            # The element check tells a C-alpha atom (carbon) from a calcium ion, which is also named "CA".
            if atom.atom_name == "CA" and atom.element == "C":
                keep_preferred(ca_atoms, residue, atom.priority, (atom.xyz, atom.b_factor))
        elif atom.chain == LIGAND_CHAIN:
            ligand_key = (atom.residue_number, atom.residue_name, atom.atom_name)
            keep_preferred(ligand_atoms, ligand_key, atom.priority, (atom.xyz, atom.element))
    return without_priority(protein_atoms), without_priority(ligand_atoms), without_priority(ca_atoms)


def find_pocket_residues(prot_xyz: np.ndarray, prot_residues: Sequence[int], lig_xyz: np.ndarray) -> List[int]:
    """Sorted numbers of the residues with a heavy atom within POCKET_CONTACT_CUTOFF_A of a ligand heavy atom.

    `prot_residues[i]` is the residue number of the protein atom at `prot_xyz[i]`.
    """
    distance_to_ligand = cdist(prot_xyz, lig_xyz).min(axis=1)  # per protein atom: its nearest ligand atom
    near_ligand: Set[int] = {
        prot_residues[idx]
        for idx, distance in enumerate(distance_to_ligand)
        if distance <= POCKET_CONTACT_CUTOFF_A
    }
    return sorted(near_ligand)


def parse_predicted_cif(cif_path: Path) -> ParsedSample:
    """Read one predicted .cif file and compute everything that needs only this one sample."""
    protein_atoms, ligand_atoms, ca_atoms = read_heavy_atoms(cif_path)
    ca_coords = {residue: xyz for residue, (xyz, _) in ca_atoms.items()}
    ca_plddt = {residue: plddt for residue, (_, plddt) in ca_atoms.items() if np.isfinite(plddt)}
    ligand_coords = {atom: xyz for atom, (xyz, _) in ligand_atoms.items()}

    pocket_residues: List[int] = []
    clash_metrics = dict(NO_CLASH_METRICS)
    if ligand_atoms and protein_atoms:
        prot_xyz = np.vstack([xyz for xyz, _ in protein_atoms.values()])
        prot_elems = [element for _, element in protein_atoms.values()]
        prot_residues = [residue for residue, _ in protein_atoms.keys()]
        lig_xyz = np.vstack([xyz for xyz, _ in ligand_atoms.values()])
        lig_elems = [element for _, element in ligand_atoms.values()]
        pocket_residues = find_pocket_residues(prot_xyz, prot_residues, lig_xyz)
        clash_metrics = compute_steric_metrics(prot_xyz, prot_elems, lig_xyz, lig_elems)

    empty_pocket = len(pocket_residues) == 0
    missing_ca_in_pocket = any(residue not in ca_plddt for residue in pocket_residues)
    if not empty_pocket and not missing_ca_in_pocket:
        local_pocket_plddt = float(np.mean([ca_plddt[residue] for residue in pocket_residues]))
    else:
        local_pocket_plddt = NAN

    return ParsedSample(
        ca_coords=ca_coords,
        ca_plddt=ca_plddt,
        ligand_coords=ligand_coords,
        pocket_residues=pocket_residues,
        local_pocket_plddt=local_pocket_plddt,
        clash_metrics=clash_metrics,
        missing_ligand=len(ligand_atoms) == 0,
        empty_pocket=empty_pocket,
        missing_ca_in_pocket=missing_ca_in_pocket,
    )


def read_confidence_json(cif_path: Path) -> Tuple[float, float, bool]:
    """Read features 1 and 2 from the Boltz-2 confidence file that belongs to `cif_path`.

    Returns (confidence_score, ligand_iptm, missing). `missing` is True, and both values are
    NaN, if the file does not exist or does not hold two finite numbers.
    """
    conf_path = cif_path.with_name(f"confidence_{cif_path.stem}.json")
    if not conf_path.is_file():
        return NAN, NAN, True
    data = json.loads(conf_path.read_text(encoding="utf-8"))
    try:
        confidence_score = float(data["confidence_score"])
        ligand_iptm = float(data["ligand_iptm"])
    except (KeyError, TypeError, ValueError):
        return NAN, NAN, True
    if not (math.isfinite(confidence_score) and math.isfinite(ligand_iptm)):
        return NAN, NAN, True
    return confidence_score, ligand_iptm, False


def peer_rmsds(sample: ParsedSample, peer: ParsedSample, union_pocket: Set[int]) -> Optional[Tuple[float, float]]:
    """(pocket C-alpha RMSD, ligand heavy-atom RMSD) between two samples of the same input.

    The two samples are first superimposed on the C-alpha atoms outside the pocket (the stable
    body of the protein), so both RMSDs measure movement relative to that body. `union_pocket`
    holds the residues that are in the pocket of any sample of the input. Returns None if the
    two samples share no pocket residue, fewer than 3 other residues, or no ligand atom.
    """
    shared_residues = set(sample.ca_coords.keys()) & set(peer.ca_coords.keys())
    shared_pocket = sorted(shared_residues & union_pocket)
    shared_body = sorted(shared_residues - union_pocket)
    shared_ligand_atoms = sorted(set(sample.ligand_coords.keys()) & set(peer.ligand_coords.keys()))
    if len(shared_pocket) == 0 or len(shared_body) < MIN_ATOMS_FOR_ALIGNMENT or len(shared_ligand_atoms) == 0:
        return None

    superposition = kabsch_transform(
        np.vstack([sample.ca_coords[residue] for residue in shared_body]),
        np.vstack([peer.ca_coords[residue] for residue in shared_body]),
    )
    pocket_rmsd = rmsd_after_superposition(
        np.vstack([sample.ca_coords[residue] for residue in shared_pocket]),
        np.vstack([peer.ca_coords[residue] for residue in shared_pocket]),
        superposition,
    )
    ligand_rmsd = rmsd_after_superposition(
        np.vstack([sample.ligand_coords[atom] for atom in shared_ligand_atoms]),
        np.vstack([peer.ligand_coords[atom] for atom in shared_ligand_atoms]),
        superposition,
    )
    return pocket_rmsd, ligand_rmsd


def median_if_complete(values: Sequence[float], n_expected: int) -> float:
    """Median of `values`, or NaN unless there are exactly `n_expected` of them."""
    return float(np.median(values)) if len(values) == n_expected else NAN


def compute_group_peer_metrics(samples: Sequence[ParsedSample]) -> Tuple[List[float], List[float], int]:
    """Features 4 and 10: how much each sample of one input differs from the other samples.

    Returns (pocket medians, ligand medians, size of the union pocket). Entry i of each list is
    the median RMSD between sample i and every other sample; it is NaN if one of those
    comparisons is not possible (see peer_rmsds) or if there is only one sample.
    """
    n = len(samples)
    union_pocket: Set[int] = set()
    for sample in samples:
        union_pocket.update(sample.pocket_residues)

    if n < 2:
        return [NAN] * n, [NAN] * n, len(union_pocket)

    pocket_medians: List[float] = []
    ligand_medians: List[float] = []
    for i in range(n):
        pocket_rmsds: List[float] = []
        ligand_rmsds: List[float] = []
        for j in range(n):
            if i == j:
                continue
            pair = peer_rmsds(samples[i], samples[j], union_pocket)
            if pair is None:
                continue
            pocket_rmsds.append(pair[0])
            ligand_rmsds.append(pair[1])
        pocket_medians.append(median_if_complete(pocket_rmsds, n - 1))
        ligand_medians.append(median_if_complete(ligand_rmsds, n - 1))

    return pocket_medians, ligand_medians, len(union_pocket)


def sample_number(cif_path: Path) -> int:
    """The N of `<job>_model_N.cif`: Boltz-2's own ranking of the samples (0 = most confident)."""
    return int(cif_path.stem.rsplit("_", 1)[-1])


def featurize_job(job_dir: Path, arm: str) -> List[Dict[str, object]]:
    """Feature rows for all samples of one input directory `<PROTEIN>_<A|B>` (a "job").

    Returns an empty list for a directory that is not a ligand-bound input.
    """
    job = job_dir.name
    if "_" not in job:
        return []
    protein, state = job.rsplit("_", 1)
    if state not in BOUND_STATES:
        return []

    cif_files = sorted(job_dir.glob(f"{job}_model_*.cif"), key=sample_number)
    samples = [parse_predicted_cif(cif_path) for cif_path in cif_files]
    pocket_medians, ligand_medians, n_union_pocket = compute_group_peer_metrics(samples)

    rows: List[Dict[str, object]] = []
    for idx, (cif_path, sample) in enumerate(zip(cif_files, samples)):
        confidence_score, ligand_iptm, missing_json = read_confidence_json(cif_path)
        incomplete = (
            missing_json
            or sample.missing_ligand
            or sample.empty_pocket
            or sample.missing_ca_in_pocket
            or not math.isfinite(pocket_medians[idx])
            or not math.isfinite(ligand_medians[idx])
            or not math.isfinite(sample.clash_metrics["max_vdw_overlap_A"])
        )
        rows.append({
            "protein": protein,
            "state": state,
            "job": job,
            "arm": arm,
            "rank": sample_number(cif_path),
            "model_file": f"{UPSTREAM_PREDICTIONS_SUBDIR}/{job}/{cif_path.name}",
            "confidence_score": confidence_score,
            "ligand_iptm": ligand_iptm,
            "local_pocket_plddt": sample.local_pocket_plddt,
            "peer_pocket_rmsd_median": pocket_medians[idx],
            **sample.clash_metrics,
            "peer_ligand_rmsd_median_A": ligand_medians[idx],
            "n_contact_residues": len(sample.pocket_residues),
            "n_union_pocket_residues": n_union_pocket,
            "n_ligand_heavy_atoms": len(sample.ligand_coords),
            "flag_incomplete_features": int(incomplete),
        })
    return rows


def extract_bound_physics_features(
    predictions_root: Path,
    arms: Sequence[str],
    output_csv: Optional[Path] = None,
) -> pd.DataFrame:
    """Build the feature table of every ligand-bound sample under `predictions_root/<arm>/`.

    One row per sample, sorted by arm, protein, ligand (`state`) and sample number (`rank`).
    If `output_csv` is given the table is also written there. An "arm" is one sampler setting.
    """
    rows: List[Dict[str, object]] = []
    for arm in arms:
        arm_dir = predictions_root / arm
        if not arm_dir.is_dir():
            raise FileNotFoundError(f"Prediction directory not found: {arm_dir}")
        for job_dir in sorted(path for path in arm_dir.iterdir() if path.is_dir()):
            rows.extend(featurize_job(job_dir, arm))

    features = pd.DataFrame(rows).sort_values(["arm", "protein", "state", "rank"]).reset_index(drop=True)
    if output_csv is not None:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        features.to_csv(output_csv, index=False)
    return features
