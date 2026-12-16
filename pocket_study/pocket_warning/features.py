"""Extract the four prediction-time features for ligand-bound Boltz-2 samples.

Plain-language summary
----------------------
Input : a run directory of Boltz-2 outputs (predicted .cif structures + confidence_*.json).
Output: one table row per ligand-bound prediction with the four features below
        (the model inputs) plus ``flag_*`` columns marking incomplete values.

"Zero leakage" means the features never look at the experimental (crystal) answer.
If a feature used the crystal structure, the warning model would be "cheating" and
could not be used on a new protein where no crystal exists. Here every number comes
from the prediction alone, so the same code works at prediction time. Tests enforce
this by inspecting the source code of this file.

Zero-leakage guarantee
----------------------
This module reads ONLY predicted mmCIF structures and their matching Boltz
confidence JSON files. It never imports or reads experimental crystal
structures, crystal pocket/core residue masks, or crystal-derived RMSD labels.

The four prediction-time features (see sampling/pocket_warning.md):
1. confidence_score        : Overall Boltz confidence from confidence_*.json
2. ligand_iptm             : Ligand-interface confidence from confidence_*.json
3. local_pocket_plddt      : Mean C-alpha pLDDT (CIF B_iso_or_equiv) of protein
                             residues with >=1 heavy atom within 5.0 A of any
                             predicted ligand heavy atom
4. peer_pocket_rmsd_median : Median pairwise pocket C-alpha RMSD (in A) to the
                             other peer samples of the same (protein, ligand,
                             setting), after Kabsch superposition on all common
                             non-pocket C-alpha atoms using the union of the
                             peers' predicted 5.0 A contact residue sets.

Terms: mmCIF is the text format of a predicted structure; pLDDT is Boltz's per-residue confidence
(0 to 100, stored in the B-factor column); a "pocket" here is the set of protein residues that touch
the predicted ligand; Kabsch superposition is the best rigid rotation + translation between two
point sets.

Run (the 8-arm analysis calls ``extract_features_for_arm`` itself; this command makes the two
main arms' table used for training)::

    make features
    # = PYTHONPATH=. python -m pocket_warning.features --arm-dir scale15=runs/scale15 --arm-dir scale12=runs/scale12 \
    #     --cases-csv data/cases.csv --output results/features_bound.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import gemmi
import numpy as np
from scipy.spatial.distance import cdist

FEATURE_COLS: Tuple[str, ...] = (
    "confidence_score",
    "ligand_iptm",
    "local_pocket_plddt",
    "peer_pocket_rmsd_median",
)

HYDROGEN_SYMBOLS = frozenset({"H", "D", "T"})


def kabsch_aligned_rmsd(
    mobile_align: np.ndarray,
    fixed_align: np.ndarray,
    mobile_eval: np.ndarray,
    fixed_eval: np.ndarray,
) -> float:
    """Superpose ``mobile`` onto ``fixed`` using the ``*_align`` atoms, then return the RMSD of the ``*_eval`` atoms.

    All arrays are (n, 3) coordinates in angstrom; the align and eval sets may differ. Fitting on
    one set (the stable protein body) and measuring on another (the pocket) shows whether the
    pocket moved relative to the body. The rotation is proper (no mirror image).
    """
    if mobile_align.shape != fixed_align.shape or mobile_align.ndim != 2 or mobile_align.shape[1] != 3:
        raise ValueError("Alignment coordinate arrays must have identical shape (N, 3).")
    if mobile_eval.shape != fixed_eval.shape or mobile_eval.ndim != 2 or mobile_eval.shape[1] != 3:
        raise ValueError("Evaluation coordinate arrays must have identical shape (M, 3).")
    if len(mobile_align) < 3 or len(mobile_eval) == 0:
        raise ValueError("Need at least 3 alignment atoms and 1 evaluation atom.")

    x_center = mobile_align.mean(axis=0)
    y_center = fixed_align.mean(axis=0)
    cov = (mobile_align - x_center).T @ (fixed_align - y_center)
    u, _, vt = np.linalg.svd(cov)
    # Guard against improper rotation (reflection)
    det_sign = np.sign(np.linalg.det(u @ vt))
    if det_sign == 0:
        det_sign = 1.0
    u[:, -1] *= det_sign
    rot = u @ vt
    transformed = (mobile_eval - x_center) @ rot + y_center
    diff = transformed - fixed_eval
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def parse_predicted_cif(
    cif_path: Path,
    protein_chain: str = "A",
    ligand_chain: str = "B",
    contact_cutoff: float = 5.0,
) -> Dict[str, object]:
    """Parse one predicted Boltz mmCIF for protein heavy atoms, ligand heavy atoms, and C-alpha pLDDT.

    Returns a dictionary containing:
      - ca_coords: dict[int, np.ndarray] mapping 1-based label_seq_id -> (3,) C-alpha xyz
      - ca_plddt : dict[int, float] mapping 1-based label_seq_id -> C-alpha B_iso_or_equiv
      - contact_residues: list[int] sorted 1-based label_seq_id within contact_cutoff A of ligand
      - local_pocket_plddt: float (mean C-alpha pLDDT over contact_residues, or NaN if empty/missing)
      - n_ligand_heavy_atoms: int
      - flag_missing_ligand: bool
      - flag_empty_pocket: bool
      - flag_missing_ca_in_pocket: bool
    """
    block = gemmi.cif.read(str(cif_path)).sole_block()
    cols = [
        "group_PDB",         # 0
        "label_asym_id",     # 1
        "label_atom_id",     # 2
        "label_seq_id",      # 3
        "pdbx_PDB_model_num",# 4
        "label_alt_id",      # 5
        "occupancy",         # 6
        "Cartn_x",           # 7
        "Cartn_y",           # 8
        "Cartn_z",           # 9
        "type_symbol",       # 10
        "B_iso_or_equiv",    # 11
        "label_comp_id",     # 12
        "auth_seq_id",       # 13
    ]

    # Deduplicate alternate conformers with the exact same priority rule as analysis/crystal_geometry.py
    prot_heavy_best: Dict[Tuple[int, str], Tuple[Tuple[float, int, str], np.ndarray]] = {}
    lig_heavy_best: Dict[Tuple[str, str, str], Tuple[Tuple[float, int, str], np.ndarray]] = {}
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
                prot_heavy_best[pkey] = (priority, xyz)
            if atom_id == "CA" and elem == "C":
                if seq_id not in ca_best or priority < ca_best[seq_id][0]:
                    ca_best[seq_id] = (priority, xyz, bfac)
        elif asym == ligand_chain:
            lkey = (r[13], r[12], atom_id)
            if lkey not in lig_heavy_best or priority < lig_heavy_best[lkey][0]:
                lig_heavy_best[lkey] = (priority, xyz)

    ca_coords = {pos: item[1] for pos, item in ca_best.items()}
    ca_plddt = {pos: item[2] for pos, item in ca_best.items() if np.isfinite(item[2])}

    n_lig = len(lig_heavy_best)
    flag_missing_ligand = n_lig == 0

    contact_residues: List[int] = []
    if not flag_missing_ligand and prot_heavy_best:
        prot_keys = list(prot_heavy_best.keys())
        prot_xyz = np.vstack([prot_heavy_best[k][1] for k in prot_keys])
        lig_xyz = np.vstack([v[1] for v in lig_heavy_best.values()])
        dists = cdist(prot_xyz, lig_xyz)
        min_dists = dists.min(axis=1)
        contact_set: Set[int] = {
            prot_keys[idx][0]
            for idx, d in enumerate(min_dists)
            if d <= contact_cutoff
        }
        contact_residues = sorted(contact_set)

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
        "contact_residues": contact_residues,
        "local_pocket_plddt": local_pocket_plddt,
        "n_ligand_heavy_atoms": n_lig,
        "flag_missing_ligand": flag_missing_ligand,
        "flag_empty_pocket": flag_empty_pocket,
        "flag_missing_ca_in_pocket": flag_missing_ca_in_pocket,
    }


def compute_group_peer_disagreement(
    parsed_models: Sequence[Dict[str, object]],
) -> Tuple[List[float], List[bool], List[bool], int]:
    """Compute median pairwise pocket C-alpha RMSD to peers within one (protein, ligand, arm) group.

    Uses the union of predicted 5 A contact residue sets across all models in the group,
    superposes each pair on all common non-pocket C-alpha atoms, and measures C-alpha RMSD
    on all common pocket C-alpha atoms.

    The alignment uses the non-pocket atoms (not a rigid core), so loops and tails that move can
    inflate the value. Analysis code that aligns on a rigid core gets values that differ by up to
    about 1 A. Returns (medians, incomplete flags, no-peer flags, size of the union pocket).
    """
    n = len(parsed_models)
    union_pocket: Set[int] = set()
    for m in parsed_models:
        union_pocket.update(m["contact_residues"])  # type: ignore[arg-type]

    if n < 2:
        return [float("nan")] * n, [True] * n, [False] * n, len(union_pocket)

    medians: List[float] = []
    no_peers_flags: List[bool] = [False] * n
    insuff_flags: List[bool] = []

    for i in range(n):
        ca_i: Dict[int, np.ndarray] = parsed_models[i]["ca_coords"]  # type: ignore[assignment]
        peer_dists: List[float] = []
        pair_failed = False
        for j in range(n):
            if i == j:
                continue
            ca_j: Dict[int, np.ndarray] = parsed_models[j]["ca_coords"]  # type: ignore[assignment]
            common = set(ca_i.keys()) & set(ca_j.keys())
            common_pocket = sorted(common & union_pocket)
            common_nonpocket = sorted(common - union_pocket)
            if len(common_pocket) == 0 or len(common_nonpocket) < 3:
                pair_failed = True
                continue
            mob_align = np.vstack([ca_i[p] for p in common_nonpocket])
            fix_align = np.vstack([ca_j[p] for p in common_nonpocket])
            mob_eval = np.vstack([ca_i[p] for p in common_pocket])
            fix_eval = np.vstack([ca_j[p] for p in common_pocket])
            d_ij = kabsch_aligned_rmsd(mob_align, fix_align, mob_eval, fix_eval)
            peer_dists.append(d_ij)

        insuff_flags.append(pair_failed)
        if not pair_failed and len(peer_dists) == n - 1:
            medians.append(float(np.median(peer_dists)))
        else:
            medians.append(float("nan"))

    return medians, no_peers_flags, insuff_flags, len(union_pocket)


def read_confidence_json(cif_path: Path) -> Tuple[float, float, bool]:
    """Read confidence_score and ligand_iptm from the matching Boltz confidence JSON."""
    conf_path = cif_path.with_name(f"confidence_{cif_path.stem}.json")
    if not conf_path.is_file():
        return float("nan"), float("nan"), True
    data = json.loads(conf_path.read_text())
    try:
        conf = float(data["confidence_score"])
        iptm = float(data["ligand_iptm"])
    except (KeyError, TypeError, ValueError):
        return float("nan"), float("nan"), True
    if not (math.isfinite(conf) and math.isfinite(iptm)):
        return float("nan"), float("nan"), True
    return conf, iptm, False


def discover_bound_models(
    run_dir: Path,
    arm: str,
    valid_proteins: Optional[Set[str]] = None,
) -> List[Dict[str, object]]:
    """Discover ligand-bound (*_A_model_*.cif, *_B_model_*.cif) predictions in a Boltz output dir."""
    records: List[Dict[str, object]] = []
    seen: Set[Tuple[str, int]] = set()
    for path in sorted(run_dir.rglob("*_model_*.cif")):
        job, sep, idx_str = path.stem.rpartition("_model_")
        if not sep or not idx_str.isdigit():
            continue
        protein, sep2, state = job.rpartition("_")
        if not sep2 or state not in ("A", "B"):
            continue
        if valid_proteins is not None and protein not in valid_proteins:
            continue
        rank = int(idx_str)
        if (job, rank) in seen:
            raise ValueError(f"Duplicate prediction found for {job} rank {rank} under {run_dir}")
        seen.add((job, rank))
        records.append({
            "protein": protein,
            "state": state,
            "job": job,
            "arm": arm,
            "rank": rank,
            "cif_path": path,
            "model_file": str(path.relative_to(run_dir)),
        })
    records.sort(key=lambda r: (str(r["protein"]), str(r["state"]), int(r["rank"])))
    return records


def extract_features_for_arm(
    run_dir: Path,
    arm: str,
    valid_proteins: Optional[Set[str]] = None,
    contact_cutoff: float = 5.0,
    protein_chain: str = "A",
    ligand_chain: str = "B",
) -> List[Dict[str, object]]:
    """Extract the 4 prediction-time features for all ligand-bound samples in one arm directory."""
    run_dir = run_dir.resolve(strict=True)
    records = discover_bound_models(run_dir, arm=arm, valid_proteins=valid_proteins)
    if not records:
        raise ValueError(f"No ligand-bound *_A_model_*.cif or *_B_model_*.cif files found under {run_dir}")

    # Group by (protein, state, arm) for peer disagreement
    groups: Dict[Tuple[str, str, str], List[Dict[str, object]]] = {}
    for rec in records:
        key = (str(rec["protein"]), str(rec["state"]), str(rec["arm"]))
        groups.setdefault(key, []).append(rec)

    rows: List[Dict[str, object]] = []
    for key in sorted(groups.keys()):
        group_recs = sorted(groups[key], key=lambda r: int(r["rank"]))
        parsed_list = [
            parse_predicted_cif(
                Path(r["cif_path"]),
                protein_chain=protein_chain,
                ligand_chain=ligand_chain,
                contact_cutoff=contact_cutoff,
            )
            for r in group_recs
        ]
        peer_medians, no_peers_flags, insuff_flags, n_union = compute_group_peer_disagreement(parsed_list)

        for rec, parsed, peer_med, flag_no_peers, flag_insuff in zip(
            group_recs, parsed_list, peer_medians, no_peers_flags, insuff_flags
        ):
            conf, iptm, flag_missing_json = read_confidence_json(Path(rec["cif_path"]))
            local_plddt = float(parsed["local_pocket_plddt"])
            flag_empty = bool(parsed["flag_empty_pocket"])
            flag_missing_lig = bool(parsed["flag_missing_ligand"])
            flag_missing_ca = bool(parsed["flag_missing_ca_in_pocket"])

            flag_incomplete = (
                flag_missing_json
                or flag_empty
                or flag_missing_lig
                or flag_missing_ca
                or flag_no_peers
                or flag_insuff
                or not all(math.isfinite(v) for v in (conf, iptm, local_plddt, peer_med))
            )

            rows.append({
                "protein": rec["protein"],
                "state": rec["state"],
                "job": rec["job"],
                "arm": rec["arm"],
                "rank": rec["rank"],
                "model_file": rec["model_file"],
                "confidence_score": conf,
                "ligand_iptm": iptm,
                "local_pocket_plddt": local_plddt,
                "peer_pocket_rmsd_median": peer_med,
                "n_contact_residues": len(parsed["contact_residues"]),
                "n_union_pocket_residues": n_union,
                "n_ligand_heavy_atoms": parsed["n_ligand_heavy_atoms"],
                "n_peers": len(group_recs) - 1,
                "flag_missing_json": int(flag_missing_json),
                "flag_missing_ligand": int(flag_missing_lig),
                "flag_empty_pocket": int(flag_empty),
                "flag_missing_ca_in_pocket": int(flag_missing_ca),
                "flag_no_peers": int(flag_no_peers),
                "flag_insufficient_nonpocket": int(flag_insuff),
                "flag_incomplete_features": int(flag_incomplete),
            })
    return rows


def write_feature_csv(rows: Sequence[Dict[str, object]], output_path: Path) -> None:
    """Write extracted feature rows to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("No rows to write.")
    with output_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Command-line entry point: extract features for each ``--arm-dir ARM=PATH`` and write one CSV."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--arm-dir",
        action="append",
        required=True,
        metavar="ARM=PATH",
        help="Arm name and Boltz prediction directory, e.g. scale15=runs/scale15. Repeat for multiple arms.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output CSV path for extracted prediction-time features.",
    )
    parser.add_argument(
        "--cases-csv",
        type=Path,
        default=None,
        help="Optional cases.csv (used ONLY to filter to the 15 benchmark gene names, never for crystal data).",
    )
    parser.add_argument(
        "--contact-cutoff",
        type=float,
        default=5.0,
        help="Heavy-atom distance cutoff in Angstroms for predicted pocket contacts (default: 5.0).",
    )
    parser.add_argument("--protein-chain", default="A", help="label_asym_id of the protein chain in predicted CIFs (default: A)")
    parser.add_argument("--ligand-chain", default="B", help="label_asym_id of the ligand chain in predicted CIFs (default: B)")
    args = parser.parse_args(argv)

    valid_proteins: Optional[Set[str]] = None
    if args.cases_csv is not None:
        with args.cases_csv.open() as handle:
            valid_proteins = {row["gene"] for row in csv.DictReader(handle)}

    all_rows: List[Dict[str, object]] = []
    for spec in args.arm_dir:
        if "=" not in spec:
            parser.error(f"--arm-dir must have format ARM=PATH, got {spec!r}")
        arm, path_str = spec.split("=", 1)
        arm_rows = extract_features_for_arm(
            Path(path_str),
            arm=arm,
            valid_proteins=valid_proteins,
            contact_cutoff=args.contact_cutoff,
            protein_chain=args.protein_chain,
            ligand_chain=args.ligand_chain,
        )
        all_rows.extend(arm_rows)

    write_feature_csv(all_rows, args.output)
    n_incomplete = sum(int(r["flag_incomplete_features"]) for r in all_rows)
    n_empty = sum(int(r["flag_empty_pocket"]) for r in all_rows)
    print(
        f"Extracted prediction-time features for {len(all_rows)} ligand-bound samples "
        f"-> {args.output} (empty_pockets={n_empty}, incomplete={n_incomplete})."
    )


if __name__ == "__main__":
    main()
