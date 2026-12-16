"""Two more prediction-time features for ligand-bound Boltz-2 samples: clash overlap and ligand peer RMSD.

Plain-language summary
----------------------
Input : a run directory of Boltz-2 outputs (predicted .cif structures).
Output: one table row per ligand-bound prediction with the two features below.

pocket_warning/features.py describes each prediction by four numbers that are about the protein
(two Boltz confidences, the pocket confidence, and how much the pocket differs between the samples).
The two features here look at the predicted ligand instead:

1. max_vdw_overlap_A         : How far the predicted ligand and the predicted protein run into each
                               other, in angstrom. Real atoms cannot overlap much, so a large value
                               means a physically impossible placement (a "steric clash"). It is 0
                               when no atom pair is too close.
2. peer_ligand_rmsd_median_A : How far the ligand of this sample sits from the ligand of the other
                               samples of the same (protein, ligand, setting), in angstrom. A large
                               value means the samples disagree about where the ligand goes.

Zero-leakage guarantee
----------------------
Like features.py, this module reads ONLY predicted mmCIF structures. It never imports or reads
experimental crystal structures, crystal residue masks, or crystal-derived labels. A test
(tests/test_pose_features.py) inspects the source code of this file to enforce it.

How the two numbers are computed
--------------------------------
Only heavy atoms (every atom except hydrogen) are used.

* Van der Waals (vdW) radius: a table value for the size of an atom of one chemical element, for
  example 1.70 angstrom for carbon. Two atoms that are not bonded to each other normally stay about
  the sum of their two radii apart.
* Overlap of one protein atom and one ligand atom: ``0.75 * (radius_1 + radius_2) - distance``.
  A value above 0 means the two atoms are closer than 75% of the sum of their radii. This is the
  distance rule of the PoseBusters checks (reference 3 in REPORT.md). The radii are the Bondi
  values in ``BONDI_VDW_RADII``. The PoseBusters program itself was not run, and another radius
  table gives other overlaps.
* max_vdw_overlap_A is the largest overlap over all protein-ligand atom pairs, or 0 if no pair
  overlaps.
* peer_ligand_rmsd_median_A: superpose this sample on one peer sample with the C-alpha atoms outside
  the predicted pocket (the same superposition as ``peer_pocket_rmsd_median`` in features.py). Then
  take the RMSD between the ligand atoms of the two samples, matched by atom name. Repeat for the
  other peers and take the median. Atoms are matched by name only: for a symmetric ligand (one
  that looks the same after swapping some of its atoms) the value can be larger than the true
  difference.

Run: this module has no command line. ``make pose_features`` (analysis/supplementary/pose_features.py)
calls ``extract_pose_features_for_arm`` for the two main arms and writes the table.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import gemmi
import numpy as np
from scipy.spatial.distance import cdist

from pocket_warning.features import HYDROGEN_SYMBOLS, discover_bound_models, kabsch_aligned_rmsd, parse_predicted_cif

POSE_FEATURE_COLS: Tuple[str, ...] = (
    "max_vdw_overlap_A",
    "peer_ligand_rmsd_median_A",
)

# Van der Waals radii in angstrom per chemical element (upper case), from the table of Bondi (1964).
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
# Radius used for an element that is not in the table (the value for carbon). The output column
# n_atoms_default_vdw_radius counts how often this happened; it is 0 for every benchmark prediction.
DEFAULT_VDW_RADIUS = 1.70
# Two atoms overlap when their distance is below this fraction of the sum of their vdW radii.
VDW_DISTANCE_SCALE = 0.75
# max_vdw_overlap_A is the largest protein-ligand van der Waals overlap of one sample by the
# PoseBusters rule (0.75 x sum of radii). An overlap of at least 0.25 angstrom is called a
# "severe clash". The cut-off was chosen in-sample in the combined study (cross_study/), so the
# clash rule built on it is a sanity check and not a tuned method.
SEVERE_CLASH_OVERLAP_A = 0.25
# The "clash rule" score of analysis/supplementary/pose_features.py adds this offset to the
# risk of a sample with a severe clash: (overlap >= 0.25) * 10.0 - confidence_score. Confidence
# lies between 0 and 1, so every clashing sample ranks above every non-clashing one and, inside
# each of the two groups, the less confident sample ranks higher.
CLASH_RULE_OFFSET = 10.0

# A ligand atom is identified by (residue number, residue name, atom name), all as text.
LigandAtomKey = Tuple[str, str, str]


def read_heavy_atoms_with_elements(
    cif_path: Path,
    protein_chain: str = "A",
    ligand_chain: str = "B",
) -> Dict[str, object]:
    """Read the protein and ligand heavy atoms of one predicted mmCIF, keeping the chemical element of each atom.

    ``parse_predicted_cif`` in features.py reads the same atoms but returns neither ligand
    coordinates nor elements, which the two features here need. The row filters are the same.

    Returns a dictionary containing:
      - protein_xyz: (n, 3) array of protein heavy-atom coordinates in angstrom
      - protein_elements: list of n element symbols (upper case)
      - ligand_coords: dict mapping (auth_seq_id, label_comp_id, label_atom_id) -> (3,) xyz
      - ligand_elements: dict mapping the same keys -> element symbol (upper case)
    """
    block = gemmi.cif.read(str(cif_path)).sole_block()
    cols = [
        "label_asym_id",      # 0 chain
        "label_atom_id",      # 1 atom name
        "label_seq_id",       # 2 residue number in the sequence ("." for ligand atoms)
        "pdbx_PDB_model_num", # 3
        "label_alt_id",       # 4
        "occupancy",          # 5
        "Cartn_x",            # 6
        "Cartn_y",            # 7
        "Cartn_z",            # 8
        "type_symbol",        # 9 chemical element
        "label_comp_id",      # 10 residue or ligand name
        "auth_seq_id",        # 11
    ]
    # If a file lists one atom at several alternative positions, keep one with the same priority rule as features.py.
    prot_best: Dict[Tuple[int, str], Tuple[Tuple[float, int, str], np.ndarray, str]] = {}
    lig_best: Dict[LigandAtomKey, Tuple[Tuple[float, int, str], np.ndarray, str]] = {}

    for r in block.find("_atom_site.", cols):
        if r[3] != "1":
            continue
        asym = r[0]
        if asym != protein_chain and asym != ligand_chain:
            continue
        elem = r[9].strip().upper()
        if elem in HYDROGEN_SYMBOLS:
            continue
        try:
            occ = float(r[5])
            xyz = np.array([float(r[6]), float(r[7]), float(r[8])], dtype=np.float64)
        except ValueError:
            continue
        if not np.isfinite(occ) or occ <= 0.0 or not np.isfinite(xyz).all():
            continue
        alt = r[4]
        alt_rank = 0 if alt in (".", "?") else (1 if alt == "A" else 2)
        priority = (-occ, alt_rank, alt)

        if asym == protein_chain:
            if not r[2].isdigit():
                continue
            pkey = (int(r[2]), r[1])
            if pkey not in prot_best or priority < prot_best[pkey][0]:
                prot_best[pkey] = (priority, xyz, elem)
        else:
            lkey = (r[11], r[10], r[1])
            if lkey not in lig_best or priority < lig_best[lkey][0]:
                lig_best[lkey] = (priority, xyz, elem)

    protein_xyz = np.vstack([item[1] for item in prot_best.values()]) if prot_best else np.zeros((0, 3))
    return {
        "protein_xyz": protein_xyz,
        "protein_elements": [item[2] for item in prot_best.values()],
        "ligand_coords": {key: item[1] for key, item in lig_best.items()},
        "ligand_elements": {key: item[2] for key, item in lig_best.items()},
    }


def max_vdw_overlap(
    protein_xyz: np.ndarray,
    protein_elements: Sequence[str],
    ligand_xyz: np.ndarray,
    ligand_elements: Sequence[str],
) -> float:
    """Largest van der Waals overlap (angstrom) between any protein heavy atom and any ligand heavy atom.

    The overlap of one pair is ``VDW_DISTANCE_SCALE * (radius_protein_atom + radius_ligand_atom) - distance``.
    Returns 0.0 when no pair overlaps, and NaN when the protein or the ligand has no atoms.
    """
    if len(protein_xyz) == 0 or len(ligand_xyz) == 0:
        return float("nan")
    prot_radii = np.array([BONDI_VDW_RADII.get(el, DEFAULT_VDW_RADIUS) for el in protein_elements], dtype=np.float64)
    lig_radii = np.array([BONDI_VDW_RADII.get(el, DEFAULT_VDW_RADIUS) for el in ligand_elements], dtype=np.float64)
    allowed = VDW_DISTANCE_SCALE * (prot_radii[:, None] + lig_radii[None, :])
    overlaps = allowed - cdist(protein_xyz, ligand_xyz)  # [i, j] = protein atom i against ligand atom j
    return float(max(0.0, float(overlaps.max())))


def compute_group_ligand_peer_rmsd(
    parsed_models: Sequence[Dict[str, object]],
    ligand_coords: Sequence[Dict[LigandAtomKey, np.ndarray]],
) -> List[float]:
    """Median ligand heavy-atom RMSD to the peers within one (protein, ligand, arm) group.

    ``parsed_models`` are the outputs of ``parse_predicted_cif`` for the samples of the group and
    ``ligand_coords`` the ligand atoms of the same samples, in the same order. Each pair of samples
    is superposed on all common non-pocket C-alpha atoms (the pocket is the union of the samples'
    predicted 5 A contact residues, as in ``compute_group_peer_disagreement``); the RMSD is then
    measured on the ligand atoms that both samples have, matched by atom name.

    Returns one value per sample. It is NaN if the group has a single sample, or if a pair has
    fewer than 3 common non-pocket C-alpha atoms or no common ligand atom.
    """
    n = len(parsed_models)
    union_pocket: Set[int] = set()
    for m in parsed_models:
        union_pocket.update(m["contact_residues"])  # type: ignore[arg-type]

    medians: List[float] = []
    for i in range(n):
        ca_i: Dict[int, np.ndarray] = parsed_models[i]["ca_coords"]  # type: ignore[assignment]
        peer_dists: List[float] = []
        for j in range(n):
            if i == j:
                continue
            ca_j: Dict[int, np.ndarray] = parsed_models[j]["ca_coords"]  # type: ignore[assignment]
            common_nonpocket = sorted((set(ca_i.keys()) & set(ca_j.keys())) - union_pocket)
            common_atoms = sorted(set(ligand_coords[i].keys()) & set(ligand_coords[j].keys()))
            if len(common_nonpocket) < 3 or len(common_atoms) == 0:
                continue
            peer_dists.append(kabsch_aligned_rmsd(
                np.vstack([ca_i[p] for p in common_nonpocket]),
                np.vstack([ca_j[p] for p in common_nonpocket]),
                np.vstack([ligand_coords[i][a] for a in common_atoms]),
                np.vstack([ligand_coords[j][a] for a in common_atoms]),
            ))
        complete = n >= 2 and len(peer_dists) == n - 1
        medians.append(float(np.median(peer_dists)) if complete else float("nan"))
    return medians


def extract_pose_features_for_arm(
    run_dir: Path,
    arm: str,
    valid_proteins: Optional[Set[str]] = None,
    protein_chain: str = "A",
    ligand_chain: str = "B",
) -> List[Dict[str, object]]:
    """Extract the two pose features for all ligand-bound samples in one arm directory.

    Returns one row per sample, sorted by protein, ligand (``state``) and Boltz rank: the same rows
    and the same order as ``extract_features_for_arm`` in features.py.
    """
    run_dir = run_dir.resolve(strict=True)
    records = discover_bound_models(run_dir, arm=arm, valid_proteins=valid_proteins)
    if not records:
        raise ValueError(f"No ligand-bound *_A_model_*.cif or *_B_model_*.cif files found under {run_dir}")

    # Group by (protein, state): the samples of one group are each other's peers.
    groups: Dict[Tuple[str, str], List[Dict[str, object]]] = {}
    for rec in records:
        groups.setdefault((str(rec["protein"]), str(rec["state"])), []).append(rec)

    rows: List[Dict[str, object]] = []
    for key in sorted(groups.keys()):
        group_recs = sorted(groups[key], key=lambda r: int(r["rank"]))
        parsed_list = [
            parse_predicted_cif(Path(r["cif_path"]), protein_chain=protein_chain, ligand_chain=ligand_chain)
            for r in group_recs
        ]
        atoms_list = [
            read_heavy_atoms_with_elements(Path(r["cif_path"]), protein_chain=protein_chain, ligand_chain=ligand_chain)
            for r in group_recs
        ]
        peer_medians = compute_group_ligand_peer_rmsd(parsed_list, [a["ligand_coords"] for a in atoms_list])  # type: ignore[misc]

        for rec, atoms, peer_med in zip(group_recs, atoms_list, peer_medians):
            lig_keys = list(atoms["ligand_coords"].keys())  # type: ignore[union-attr]
            lig_xyz = np.vstack([atoms["ligand_coords"][k] for k in lig_keys]) if lig_keys else np.zeros((0, 3))  # type: ignore[index]
            lig_elements = [atoms["ligand_elements"][k] for k in lig_keys]  # type: ignore[index]
            prot_elements: List[str] = atoms["protein_elements"]  # type: ignore[assignment]
            overlap = max_vdw_overlap(atoms["protein_xyz"], prot_elements, lig_xyz, lig_elements)  # type: ignore[arg-type]
            n_default = sum(el not in BONDI_VDW_RADII for el in [*prot_elements, *lig_elements])
            rows.append({
                "protein": rec["protein"],
                "state": rec["state"],
                "job": rec["job"],
                "arm": rec["arm"],
                "rank": rec["rank"],
                "model_file": rec["model_file"],
                "max_vdw_overlap_A": overlap,
                "peer_ligand_rmsd_median_A": peer_med,
                "n_ligand_heavy_atoms": len(lig_keys),
                "n_atoms_default_vdw_radius": int(n_default),
                "flag_incomplete_pose_features": int(not (math.isfinite(overlap) and math.isfinite(peer_med))),
            })
    return rows
