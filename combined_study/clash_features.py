"""Zero-leakage physical geometry, PoseBusters clash, and ensemble dispersion extractor.

Zero-leakage contract
---------------------
This module reads ONLY Boltz-2 predicted mmCIF files and their matching confidence JSON
files inside the prediction run directories. Experimental reference coordinates, ground-truth
pocket masks, and evaluation labels are strictly inaccessible from this module (enforced
via an AST unit test in tests/test_clash_features.py).

Extracted prediction-time features per ligand-bound sample (300 rows = 15 proteins x 2 ligands x 2 arms x 5 draws):
  Internal confidence & pocket ensemble features (matching upstream ml-project2-2):
    1. confidence_score          : Overall Boltz confidence from confidence_*.json
    2. ligand_iptm               : Ligand-interface confidence from confidence_*.json
    3. local_pocket_plddt        : Mean C-alpha pLDDT of protein residues with >=1 heavy atom <= 5.0 A of ligand
    4. peer_pocket_rmsd_median   : Median pairwise union-pocket C-alpha RMSD to 4 peer draws after non-pocket Kabsch fit
  New zero-leakage physical & pose observables:
    5. min_interatomic_dist_A    : Minimum Euclidean distance (A) between protein chain A and ligand chain B heavy atoms
    6. n_clashes_lt_2p0A         : Number of protein-ligand heavy-atom pairs closer than 2.0 A
    7. max_vdw_overlap_A         : Max positive PoseBusters steric overlap: max(0, 0.75*(r_i + r_j) - d_ij) (Bondi radii)
    8. posebusters_clash_flag    : 1 if max_vdw_overlap_A > 0.0 else 0
    9. severe_clash_flag         : 1 if max_vdw_overlap_A >= 0.25 else 0
   10. peer_ligand_rmsd_median_A : Median pairwise matched ligand heavy-atom RMSD to 4 peer draws after non-pocket fit
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple

import gemmi
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist


INTERNAL_FEATURE_COLS: Tuple[str, ...] = (
    "confidence_score",
    "ligand_iptm",
    "local_pocket_plddt",
    "peer_pocket_rmsd_median",
)

PHYSICS_FEATURE_COLS: Tuple[str, ...] = (
    "min_interatomic_dist_A",
    "n_clashes_lt_2p0A",
    "max_vdw_overlap_A",
    "posebusters_clash_flag",
    "severe_clash_flag",
    "peer_ligand_rmsd_median_A",
)

HYDROGEN_SYMBOLS = frozenset({"H", "D", "T"})

# Standard Bondi van der Waals radii (Angstroms), matching PoseBusters (Buttenschoen et al., 2024)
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
DEFAULT_VDW_RADIUS = 1.70
POSEBUSTERS_VDW_SCALE = 0.75
SEVERE_CLASH_OVERLAP_A = 0.25


def kabsch_transform(
    mobile_align: np.ndarray,
    fixed_align: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute proper rotation R and centroids mapping mobile_align onto fixed_align."""
    if mobile_align.shape != fixed_align.shape or mobile_align.ndim != 2 or mobile_align.shape[1] != 3:
        raise ValueError("Alignment arrays must have identical shape (N, 3).")
    if len(mobile_align) < 3:
        raise ValueError("Need at least 3 atoms for Kabsch superposition.")

    x_center = mobile_align.mean(axis=0)
    y_center = fixed_align.mean(axis=0)
    cov = (mobile_align - x_center).T @ (fixed_align - y_center)
    u, _, vt = np.linalg.svd(cov)
    det_sign = np.sign(np.linalg.det(u @ vt))
    if det_sign == 0:
        det_sign = 1.0
    u[:, -1] *= det_sign
    rot = u @ vt
    return x_center, y_center, rot


def kabsch_aligned_rmsd(
    mobile_align: np.ndarray,
    fixed_align: np.ndarray,
    mobile_eval: np.ndarray,
    fixed_eval: np.ndarray,
) -> float:
    """Superpose mobile onto fixed on align atoms (proper rotation) and return RMSD on eval atoms."""
    if mobile_eval.shape != fixed_eval.shape or mobile_eval.ndim != 2 or mobile_eval.shape[1] != 3:
        raise ValueError("Evaluation coordinate arrays must have identical shape (M, 3).")
    if len(mobile_eval) == 0:
        raise ValueError("Need at least 1 evaluation atom.")
    x_center, y_center, rot = kabsch_transform(mobile_align, fixed_align)
    transformed = (mobile_eval - x_center) @ rot + y_center
    diff = transformed - fixed_eval
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def compute_steric_metrics(
    prot_xyz: np.ndarray,
    prot_elems: Sequence[str],
    lig_xyz: np.ndarray,
    lig_elems: Sequence[str],
) -> Dict[str, float]:
    """Compute minimum heavy-atom distance, <2.0 A pair count, and PoseBusters vdW overlap."""
    dists = cdist(prot_xyz, lig_xyz)
    prot_radii = np.array([BONDI_VDW_RADII.get(el, DEFAULT_VDW_RADIUS) for el in prot_elems], dtype=np.float64)
    lig_radii = np.array([BONDI_VDW_RADII.get(el, DEFAULT_VDW_RADIUS) for el in lig_elems], dtype=np.float64)
    vdw_thresh = POSEBUSTERS_VDW_SCALE * (prot_radii[:, None] + lig_radii[None, :])
    overlaps = vdw_thresh - dists
    max_ov = float(max(0.0, float(overlaps.max())))
    min_dist = float(dists.min())
    n_lt_2 = int(np.sum(dists < 2.0))
    return {
        "min_interatomic_dist_A": min_dist,
        "n_clashes_lt_2p0A": n_lt_2,
        "max_vdw_overlap_A": max_ov,
        "posebusters_clash_flag": int(max_ov > 0.0),
        "severe_clash_flag": int(max_ov >= SEVERE_CLASH_OVERLAP_A),
    }


def parse_predicted_cif(
    cif_path: Path,
    protein_chain: str = "A",
    ligand_chain: str = "B",
    contact_cutoff: float = 5.0,
) -> Dict[str, object]:
    """Parse one predicted Boltz mmCIF for protein/ligand heavy atoms, pLDDT, and steric clashes."""
    block = gemmi.cif.read(str(cif_path)).sole_block()
    cols = [
        "group_PDB",          # 0
        "label_asym_id",      # 1
        "label_atom_id",      # 2
        "label_seq_id",       # 3
        "pdbx_PDB_model_num", # 4
        "label_alt_id",       # 5
        "occupancy",          # 6
        "Cartn_x",            # 7
        "Cartn_y",            # 8
        "Cartn_z",            # 9
        "type_symbol",        # 10
        "B_iso_or_equiv",     # 11
        "label_comp_id",      # 12
        "auth_seq_id",        # 13
    ]

    prot_heavy_best: Dict[Tuple[int, str], Tuple[Tuple[float, int, str], np.ndarray, str]] = {}
    lig_heavy_best: Dict[Tuple[str, str, str], Tuple[Tuple[float, int, str], np.ndarray, str]] = {}
    ca_best: Dict[int, Tuple[Tuple[float, int, str], np.ndarray, float]] = {}

    for r in block.find("_atom_site.", cols):
        if r[4] != "1":
            continue
        asym = r[1]
        if asym != protein_chain and asym != ligand_chain:
            continue
        elem = r[10].strip().upper()
        if elem in HYDROGEN_SYMBOLS:
            continue
        try:
            occ = float(r[6])
            xyz = np.array([float(r[7]), float(r[8]), float(r[9])], dtype=np.float64)
            bfac = float(r[11])
        except ValueError:
            continue
        if not np.isfinite(occ) or occ <= 0.0 or not np.isfinite(xyz).all():
            continue

        alt = r[5]
        alt_rank = 0 if alt in (".", "?") else (1 if alt == "A" else 2)
        priority = (-occ, alt_rank, alt)
        atom_id = r[2]

        if asym == protein_chain:
            if not r[3].isdigit():
                continue
            seq_id = int(r[3])
            pkey = (seq_id, atom_id)
            if pkey not in prot_heavy_best or priority < prot_heavy_best[pkey][0]:
                prot_heavy_best[pkey] = (priority, xyz, elem)
            if atom_id == "CA" and elem == "C":
                if seq_id not in ca_best or priority < ca_best[seq_id][0]:
                    ca_best[seq_id] = (priority, xyz, bfac)
        elif asym == ligand_chain:
            lkey = (r[13], r[12], atom_id)
            if lkey not in lig_heavy_best or priority < lig_heavy_best[lkey][0]:
                lig_heavy_best[lkey] = (priority, xyz, elem)

    ca_coords = {pos: item[1] for pos, item in ca_best.items()}
    ca_plddt = {pos: item[2] for pos, item in ca_best.items() if np.isfinite(item[2])}
    lig_coords = {lkey: item[1] for lkey, item in lig_heavy_best.items()}

    n_lig = len(lig_heavy_best)
    flag_missing_ligand = n_lig == 0
    contact_residues: List[int] = []

    steric = {
        "min_interatomic_dist_A": float("nan"),
        "n_clashes_lt_2p0A": 0,
        "max_vdw_overlap_A": float("nan"),
        "posebusters_clash_flag": 0,
        "severe_clash_flag": 0,
    }

    if not flag_missing_ligand and prot_heavy_best:
        prot_keys = list(prot_heavy_best.keys())
        prot_xyz = np.vstack([prot_heavy_best[k][1] for k in prot_keys])
        prot_elems = [prot_heavy_best[k][2] for k in prot_keys]
        lig_keys = list(lig_heavy_best.keys())
        lig_xyz = np.vstack([lig_heavy_best[k][1] for k in lig_keys])
        lig_elems = [lig_heavy_best[k][2] for k in lig_keys]

        dists = cdist(prot_xyz, lig_xyz)
        min_per_prot = dists.min(axis=1)
        contact_set: Set[int] = {
            prot_keys[idx][0]
            for idx, d in enumerate(min_per_prot)
            if d <= contact_cutoff
        }
        contact_residues = sorted(contact_set)
        steric = compute_steric_metrics(prot_xyz, prot_elems, lig_xyz, lig_elems)

    flag_empty_pocket = len(contact_residues) == 0
    missing_ca = [pos for pos in contact_residues if pos not in ca_plddt]
    flag_missing_ca_in_pocket = len(missing_ca) > 0
    if not flag_empty_pocket and not flag_missing_ca_in_pocket:
        local_pocket_plddt = float(np.mean([ca_plddt[pos] for pos in contact_residues]))
    else:
        local_pocket_plddt = float("nan")

    return {
        "ca_coords": ca_coords,
        "ca_plddt": ca_plddt,
        "lig_coords": lig_coords,
        "contact_residues": contact_residues,
        "local_pocket_plddt": local_pocket_plddt,
        "n_ligand_heavy_atoms": n_lig,
        "flag_missing_ligand": flag_missing_ligand,
        "flag_empty_pocket": flag_empty_pocket,
        "flag_missing_ca_in_pocket": flag_missing_ca_in_pocket,
        **steric,
    }


def read_confidence_json(cif_path: Path) -> Tuple[float, float, bool]:
    """Read confidence_score and ligand_iptm from the matching Boltz confidence JSON."""
    conf_path = cif_path.with_name(f"confidence_{cif_path.stem}.json")
    if not conf_path.is_file():
        return float("nan"), float("nan"), True
    data = json.loads(conf_path.read_text(encoding="utf-8"))
    try:
        conf = float(data["confidence_score"])
        iptm = float(data["ligand_iptm"])
    except (KeyError, TypeError, ValueError):
        return float("nan"), float("nan"), True
    if not (math.isfinite(conf) and math.isfinite(iptm)):
        return float("nan"), float("nan"), True
    return conf, iptm, False


def compute_group_peer_metrics(
    parsed_models: Sequence[Dict[str, object]],
) -> Tuple[List[float], List[float], int]:
    """Compute median peer union-pocket C-alpha RMSD and peer ligand heavy-atom RMSD."""
    n = len(parsed_models)
    union_pocket: Set[int] = set()
    for m in parsed_models:
        union_pocket.update(m["contact_residues"])  # type: ignore[arg-type]

    if n < 2:
        return [float("nan")] * n, [float("nan")] * n, len(union_pocket)

    pocket_medians: List[float] = []
    ligand_medians: List[float] = []

    for i in range(n):
        ca_i: Dict[int, np.ndarray] = parsed_models[i]["ca_coords"]  # type: ignore[assignment]
        lig_i: Dict[Tuple[str, str, str], np.ndarray] = parsed_models[i]["lig_coords"]  # type: ignore[assignment]
        p_dists: List[float] = []
        l_dists: List[float] = []
        for j in range(n):
            if i == j:
                continue
            ca_j: Dict[int, np.ndarray] = parsed_models[j]["ca_coords"]  # type: ignore[assignment]
            lig_j: Dict[Tuple[str, str, str], np.ndarray] = parsed_models[j]["lig_coords"]  # type: ignore[assignment]
            common_ca = set(ca_i.keys()) & set(ca_j.keys())
            common_pocket = sorted(common_ca & union_pocket)
            common_nonpocket = sorted(common_ca - union_pocket)
            common_lig = sorted(set(lig_i.keys()) & set(lig_j.keys()))

            if len(common_pocket) == 0 or len(common_nonpocket) < 3 or len(common_lig) == 0:
                continue
            mob_align = np.vstack([ca_i[p] for p in common_nonpocket])
            fix_align = np.vstack([ca_j[p] for p in common_nonpocket])
            x_c, y_c, rot = kabsch_transform(mob_align, fix_align)

            mob_pkt = np.vstack([ca_i[p] for p in common_pocket])
            fix_pkt = np.vstack([ca_j[p] for p in common_pocket])
            diff_pkt = ((mob_pkt - x_c) @ rot + y_c) - fix_pkt
            p_dists.append(float(np.sqrt(np.mean(np.sum(diff_pkt * diff_pkt, axis=1)))))

            mob_lig = np.vstack([lig_i[k] for k in common_lig])
            fix_lig = np.vstack([lig_j[k] for k in common_lig])
            diff_lig = ((mob_lig - x_c) @ rot + y_c) - fix_lig
            l_dists.append(float(np.sqrt(np.mean(np.sum(diff_lig * diff_lig, axis=1)))))

        pocket_medians.append(float(np.median(p_dists)) if len(p_dists) == n - 1 else float("nan"))
        ligand_medians.append(float(np.median(l_dists)) if len(l_dists) == n - 1 else float("nan"))

    return pocket_medians, ligand_medians, len(union_pocket)


# Where the predictions sit inside one upstream Boltz run directory. The `model_file` column
# keeps this upstream-relative form, which is also how the upstream score tables name each model.
UPSTREAM_PREDICTIONS_SUBDIR = "boltz_results_inputs/predictions"


def extract_bound_physics_features(
    predictions_root: Path,
    arms: Sequence[str] = ("scale15", "scale12"),
    output_csv: Path | None = None,
) -> pd.DataFrame:
    """Discover and featurize all bound (A/B) predicted models across arms without crystal access."""
    rows: List[Dict[str, object]] = []

    for arm in arms:
        pred_root = predictions_root / arm
        if not pred_root.is_dir():
            raise FileNotFoundError(f"Prediction directory not found: {pred_root}")

        job_dirs = sorted(p for p in pred_root.iterdir() if p.is_dir())
        for job_dir in job_dirs:
            job = job_dir.name
            if "_" not in job:
                continue
            protein, state = job.rsplit("_", 1)
            if state not in ("A", "B"):
                continue

            cif_files = sorted(
                job_dir.glob(f"{job}_model_*.cif"),
                key=lambda p: int(p.stem.rsplit("_", 1)[-1]),
            )
            if not cif_files:
                continue

            parsed_group: List[Dict[str, object]] = []
            conf_group: List[Tuple[float, float, bool]] = []
            ranks: List[int] = []
            rel_paths: List[str] = []

            for cif_path in cif_files:
                rank = int(cif_path.stem.rsplit("_", 1)[-1])
                parsed_group.append(parse_predicted_cif(cif_path))
                conf_group.append(read_confidence_json(cif_path))
                ranks.append(rank)
                rel_paths.append(f"{UPSTREAM_PREDICTIONS_SUBDIR}/{job}/{cif_path.name}")

            pkt_peer_meds, lig_peer_meds, n_union = compute_group_peer_metrics(parsed_group)

            for idx, parsed in enumerate(parsed_group):
                conf, iptm, missing_json = conf_group[idx]
                flag_incomplete = int(
                    missing_json
                    or bool(parsed["flag_missing_ligand"])
                    or bool(parsed["flag_empty_pocket"])
                    or bool(parsed["flag_missing_ca_in_pocket"])
                    or not math.isfinite(pkt_peer_meds[idx])
                    or not math.isfinite(lig_peer_meds[idx])
                    or not math.isfinite(float(parsed["max_vdw_overlap_A"]))
                )
                rows.append({
                    "protein": protein,
                    "state": state,
                    "job": job,
                    "arm": arm,
                    "rank": ranks[idx],
                    "model_file": rel_paths[idx],
                    "confidence_score": conf,
                    "ligand_iptm": iptm,
                    "local_pocket_plddt": float(parsed["local_pocket_plddt"]),
                    "peer_pocket_rmsd_median": pkt_peer_meds[idx],
                    "min_interatomic_dist_A": float(parsed["min_interatomic_dist_A"]),
                    "n_clashes_lt_2p0A": int(parsed["n_clashes_lt_2p0A"]),
                    "max_vdw_overlap_A": float(parsed["max_vdw_overlap_A"]),
                    "posebusters_clash_flag": int(parsed["posebusters_clash_flag"]),
                    "severe_clash_flag": int(parsed["severe_clash_flag"]),
                    "peer_ligand_rmsd_median_A": lig_peer_meds[idx],
                    "n_contact_residues": len(parsed["contact_residues"]),  # type: ignore[arg-type]
                    "n_union_pocket_residues": n_union,
                    "n_ligand_heavy_atoms": int(parsed["n_ligand_heavy_atoms"]),
                    "flag_incomplete_features": flag_incomplete,
                })

    df = pd.DataFrame(rows).sort_values(["arm", "protein", "state", "rank"]).reset_index(drop=True)
    if output_csv is not None:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_csv, index=False)
    return df
