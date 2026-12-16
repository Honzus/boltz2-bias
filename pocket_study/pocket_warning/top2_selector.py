"""Zero-leakage Top-2 structure selectors operating strictly on Boltz prediction outputs.

Zero-leakage guarantee
----------------------
This module reads ONLY predicted mmCIF files and their matching confidence JSON values
(via ``pocket_warning.features``). It never imports or reads crystal structures,
crystal residue masks, or ground-truth RMSD / accuracy labels.

Implemented deterministic Top-2 selectors (from a 5-sample pool per input):
1. ``select_top2_confidence``         : Two highest ``confidence_score`` samples.
2. ``select_top2_ligand_iptm``        : Two highest ``ligand_iptm`` samples (bound only).
3. ``select_conf1_plus_max_diff``     : Highest-confidence sample + the peer sample whose
                                        predicted pocket C-alpha coordinates have the
                                        largest Kabsch-aligned RMSD from it, reusing the
                                        exact non-pocket alignment & union 5 A predicted
                                        contact residue definition from
                                        ``pocket_warning.features``.
4. ``select_conf1_plus_max_diff_r0``  : Sensitivity variant using only rank-0's predicted
                                        5 A contact residue set as the pocket mask.

Exact score or distance ties are broken deterministically toward the smaller Boltz rank.

Why label-free: the pair is chosen using only what Boltz produced, so the same rule can be
applied to a new protein with no experimental structure. The experimental scores are used
afterwards, in analysis/select_top2.py, only to grade the chosen pairs. Library module; run
through ``make select_top2``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from pocket_warning.features import kabsch_aligned_rmsd, parse_predicted_cif, read_confidence_json
from pocket_warning.selection import order_by_score

# State names ("apo", "A", "B") and the 2.0 A cutoff are written out here, not imported from analysis/:
# pocket_warning must never import analysis.


def _sorted_ranks_by_col(meta_df: pd.DataFrame, col: str, ascending: bool) -> List[int]:
    ordered = order_by_score(meta_df, col, ascending=ascending)
    return [int(r) for r in ordered["rank"].tolist()]


def select_top2_confidence(meta_df: pd.DataFrame) -> Tuple[int, int]:
    """Return the two Boltz ranks with the highest ``confidence_score``."""
    ranks = _sorted_ranks_by_col(meta_df, "confidence_score", ascending=False)
    return ranks[0], ranks[1]


def select_top2_ligand_iptm(meta_df: pd.DataFrame) -> Tuple[int, int]:
    """Return the two Boltz ranks with the highest ``ligand_iptm``."""
    ranks = _sorted_ranks_by_col(meta_df, "ligand_iptm", ascending=False)
    return ranks[0], ranks[1]


def pairwise_predicted_pocket_rmsd(
    parsed_a: Dict[str, object],
    parsed_b: Dict[str, object],
    pocket_mask: Set[int],
) -> Tuple[float, bool]:
    """Compute Kabsch-aligned pocket C-alpha RMSD between two predicted models.

    Aligns on all common non-pocket C-alpha atoms and measures C-alpha RMSD on all
    common pocket residues. If ``pocket_mask`` has no common residues or fewer than 3
    non-pocket alignment residues exist, falls back to global C-alpha RMSD and returns
    ``used_fallback=True``.
    """
    ca_a: Dict[int, np.ndarray] = parsed_a["ca_coords"]  # type: ignore[assignment]
    ca_b: Dict[int, np.ndarray] = parsed_b["ca_coords"]  # type: ignore[assignment]
    common = set(ca_a.keys()) & set(ca_b.keys())
    common_pocket = sorted(common & pocket_mask)
    common_nonpocket = sorted(common - pocket_mask)

    if len(common_pocket) > 0 and len(common_nonpocket) >= 3:
        mob_align = np.vstack([ca_b[p] for p in common_nonpocket])
        fix_align = np.vstack([ca_a[p] for p in common_nonpocket])
        mob_eval = np.vstack([ca_b[p] for p in common_pocket])
        fix_eval = np.vstack([ca_a[p] for p in common_pocket])
        return kabsch_aligned_rmsd(mob_align, fix_align, mob_eval, fix_eval), False

    common_all = sorted(common)
    if len(common_all) < 3:
        return float("nan"), True
    mob = np.vstack([ca_b[p] for p in common_all])
    fix = np.vstack([ca_a[p] for p in common_all])
    return kabsch_aligned_rmsd(mob, fix, mob, fix), True


def select_conf1_plus_max_pocket_diff(
    meta_df: pd.DataFrame,
    parsed_by_rank: Dict[int, Dict[str, object]],
    pocket_mask: Set[int],
) -> Dict[str, object]:
    """Pick highest-confidence sample plus the peer with maximum predicted pocket RMSD from it.

    Returns a dictionary containing the selected ranks, all distances from the anchor sample,
    and whether the global-CA fallback was triggered.
    """
    ranks = _sorted_ranks_by_col(meta_df, "confidence_score", ascending=False)
    anchor_rank = ranks[0]
    anchor_parsed = parsed_by_rank[anchor_rank]

    best_peer = None
    best_dist = -1.0
    used_fallback_any = False
    distances: Dict[int, float] = {}

    for peer_rank in sorted(r for r in ranks if r != anchor_rank):
        dist, fallback = pairwise_predicted_pocket_rmsd(anchor_parsed, parsed_by_rank[peer_rank], pocket_mask)
        used_fallback_any = used_fallback_any or fallback
        distances[peer_rank] = dist
        # Break exact ties toward the smaller Boltz rank (strictly > updates only on strict improvement).
        if np.isfinite(dist) and (best_peer is None or dist > best_dist + 1e-12):
            best_dist = dist
            best_peer = peer_rank

    if best_peer is None:
        best_peer = ranks[1]
        best_dist = float("nan")

    return {
        "first_rank": anchor_rank,
        "second_rank": best_peer,
        "max_pocket_diff_A": float(best_dist),
        "distances_from_anchor": distances,
        "n_pocket_mask_residues": len(pocket_mask),
        "used_fallback": used_fallback_any,
    }


def load_arm_predictions_zero_leakage(
    run_dir: Path,
    valid_proteins: Optional[Iterable[str]] = None,
    contact_cutoff: float = 5.0,
) -> Dict[Tuple[str, str], Dict[int, Dict[str, object]]]:
    """Parse all predicted CIFs (apo, A, B) and confidence JSONs under one Boltz run directory."""
    valid_set = set(valid_proteins) if valid_proteins is not None else None
    grouped: Dict[Tuple[str, str], Dict[int, Dict[str, object]]] = {}

    for cif_path in sorted(run_dir.rglob("*_model_*.cif")):
        job, sep, idx_str = cif_path.stem.rpartition("_model_")
        if not sep or not idx_str.isdigit():
            continue
        protein, sep2, state = job.rpartition("_")
        if not sep2 or state not in ("apo", "A", "B"):
            continue
        if valid_set is not None and protein not in valid_set:
            continue
        rank = int(idx_str)
        parsed = parse_predicted_cif(cif_path, contact_cutoff=contact_cutoff)
        conf, iptm, _ = read_confidence_json(cif_path)
        if state == "apo":
            # Apo JSON still contains confidence_score (no ligand_iptm)
            import json
            conf_path = cif_path.with_name(f"confidence_{cif_path.stem}.json")
            data = json.loads(conf_path.read_text())
            conf = float(data["confidence_score"])
            iptm = float("nan")
        parsed["confidence_score"] = conf
        parsed["ligand_iptm"] = iptm
        parsed["rank"] = rank
        parsed["job"] = job
        grouped.setdefault((protein, state), {})[rank] = parsed

    return grouped


def run_zero_leakage_top2_selection_for_arm(
    run_dir: Path,
    arm: str,
    valid_proteins: Optional[Iterable[str]] = None,
    contact_cutoff: float = 5.0,
) -> List[Dict[str, object]]:
    """Select Top-2 pairs for all inputs in one arm using zero experimental information."""
    grouped = load_arm_predictions_zero_leakage(run_dir, valid_proteins=valid_proteins, contact_cutoff=contact_cutoff)
    proteins = sorted({prot for prot, _ in grouped})

    # Precompute per-protein union of predicted bound (A + B) contact residues for zero-leakage apo extension.
    protein_bound_union: Dict[str, Set[int]] = {}
    for prot in proteins:
        u: Set[int] = set()
        for st in ("A", "B"):
            for parsed in grouped.get((prot, st), {}).values():
                u.update(parsed["contact_residues"])  # type: ignore[arg-type]
        protein_bound_union[prot] = u

    rows: List[Dict[str, object]] = []
    for prot in proteins:
        for state in ("apo", "A", "B"):
            if (prot, state) not in grouped:
                continue
            by_rank = grouped[(prot, state)]
            ranks_sorted = sorted(by_rank.keys())
            meta_df = pd.DataFrame([
                {
                    "rank": r,
                    "confidence_score": by_rank[r]["confidence_score"],
                    "ligand_iptm": by_rank[r]["ligand_iptm"],
                }
                for r in ranks_sorted
            ])

            c1, c2 = select_top2_confidence(meta_df)
            rows.append({
                "arm": arm,
                "protein": prot,
                "state": state,
                "method": "top2_confidence",
                "first_rank": c1,
                "second_rank": c2,
                "max_pocket_diff_A": float("nan"),
                "n_pocket_mask_residues": 0,
                "used_fallback": 0,
            })

            if state in ("A", "B"):
                i1, i2 = select_top2_ligand_iptm(meta_df)
                rows.append({
                    "arm": arm,
                    "protein": prot,
                    "state": state,
                    "method": "top2_ligand_iptm",
                    "first_rank": i1,
                    "second_rank": i2,
                    "max_pocket_diff_A": float("nan"),
                    "n_pocket_mask_residues": 0,
                    "used_fallback": 0,
                })

                # Primary union predicted pocket across the 5 samples of this (protein, state)
                union_mask: Set[int] = set()
                for parsed in by_rank.values():
                    union_mask.update(parsed["contact_residues"])  # type: ignore[arg-type]
                res_u = select_conf1_plus_max_pocket_diff(meta_df, by_rank, union_mask)
                rows.append({
                    "arm": arm,
                    "protein": prot,
                    "state": state,
                    "method": "conf1_plus_max_pocket_diff",
                    "first_rank": res_u["first_rank"],
                    "second_rank": res_u["second_rank"],
                    "max_pocket_diff_A": round(float(res_u["max_pocket_diff_A"]), 5),
                    "n_pocket_mask_residues": int(res_u["n_pocket_mask_residues"]),
                    "used_fallback": int(bool(res_u["used_fallback"])),
                })

                # Sensitivity variant: rank-0's own predicted 5 A contact set
                anchor_r = int(res_u["first_rank"])
                r0_mask: Set[int] = set(by_rank[anchor_r]["contact_residues"])  # type: ignore[arg-type]
                res_r0 = select_conf1_plus_max_pocket_diff(meta_df, by_rank, r0_mask)
                rows.append({
                    "arm": arm,
                    "protein": prot,
                    "state": state,
                    "method": "conf1_plus_max_pocket_diff_r0mask",
                    "first_rank": res_r0["first_rank"],
                    "second_rank": res_r0["second_rank"],
                    "max_pocket_diff_A": round(float(res_r0["max_pocket_diff_A"]), 5),
                    "n_pocket_mask_residues": int(res_r0["n_pocket_mask_residues"]),
                    "used_fallback": int(bool(res_r0["used_fallback"])),
                })
            else:
                # Zero-leakage apo extension: use union of predicted bound (A + B) contacts from this arm
                apo_mask = protein_bound_union[prot]
                res_apo = select_conf1_plus_max_pocket_diff(meta_df, by_rank, apo_mask)
                rows.append({
                    "arm": arm,
                    "protein": prot,
                    "state": state,
                    "method": "conf1_plus_max_pocket_diff",
                    "first_rank": res_apo["first_rank"],
                    "second_rank": res_apo["second_rank"],
                    "max_pocket_diff_A": round(float(res_apo["max_pocket_diff_A"]), 5),
                    "n_pocket_mask_residues": int(res_apo["n_pocket_mask_residues"]),
                    "used_fallback": int(bool(res_apo["used_fallback"])),
                })

    return rows
