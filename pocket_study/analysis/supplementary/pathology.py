"""(h) Structural pathology of predicted ligand poses (ligand-bound models only).

For every bound model: Jaccard overlap between the predicted 5 Å contact residues and the
crystal's own-ligand 5 Å contact residues, the minimum protein–ligand heavy-atom distance
(steric clash check), the ligand-centroid displacement after superposing the model on its
own crystal's rigid core, and a heavy-atom count check of the input SMILES against the
predicted and crystal ligands.

Section h of ``make supplementary``. Reads results/pocket_warning/heldout_risk_scores.csv, runs/ and data/structures/. Writes h_pose_pathology.csv, h_pose_pathology_by_input.csv to results/supplementary/.
Run one section alone: ``PYTHONPATH=. python -m analysis.supplementary.run_all --only h``.
"""
from __future__ import annotations

from typing import Dict, Tuple

import gemmi
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from .common import ARMS, BOUND, ROOT, load_cases_csv, r4, write_csv

COLS = ["label_asym_id", "label_atom_id", "label_seq_id", "pdbx_PDB_model_num", "label_alt_id", "occupancy",
        "Cartn_x", "Cartn_y", "Cartn_z", "type_symbol", "label_comp_id", "auth_seq_id"]
HYDROGENS = {"H", "D", "T"}


def heavy_atoms(path, protein_asym: str, ligand_asym: str | None, ligand_comp: str | None = None) -> Tuple[Dict, Dict]:
    """Heavy atoms of one protein chain (keyed by (label_seq_id, atom)) and one ligand instance.

    If ``ligand_asym`` is None the ligand is located by component id (``ligand_comp``); when
    several copies exist, the copy with the most heavy atoms within 5 Å of the protein chain
    is used (the copy bound to the selected protomer).
    """
    block = gemmi.cif.read(str(path)).sole_block()
    prot = {}
    by_instance: Dict[Tuple[str, str], Dict] = {}
    for r in block.find("_atom_site.", COLS):
        if r[3] != "1" or r[9].strip().upper() in HYDROGENS:
            continue
        try:
            occ = float(r[5]); xyz = np.array([float(r[6]), float(r[7]), float(r[8])])
        except ValueError:
            continue
        if occ <= 0 or not np.isfinite(xyz).all():
            continue
        pr = (-occ, 0 if r[4] in (".", "?") else (1 if r[4] == "A" else 2), r[4])
        if r[0] == protein_asym and r[2].isdigit():
            key = (int(r[2]), r[1])
            if key not in prot or pr < prot[key][0]:
                prot[key] = (pr, xyz)
        elif (ligand_asym is not None and r[0] == ligand_asym and (ligand_comp is None or r[10] == ligand_comp)) or \
                (ligand_asym is None and ligand_comp is not None and r[10] == ligand_comp):
            inst = by_instance.setdefault((r[0], r[11]), {})
            key = (r[11], r[10], r[1])
            if key not in inst or pr < inst[key][0]:
                inst[key] = (pr, xyz)
    prot_xyz = {k: v[1] for k, v in prot.items()}
    if not by_instance:
        return prot_xyz, {}
    if len(by_instance) > 1 and prot_xyz:
        P = np.vstack(list(prot_xyz.values()))
        def n_contacts(inst):
            L = np.vstack([v[1] for v in inst.values()])
            return int((cdist(L, P).min(axis=1) <= 5.0).sum())
        best = max(by_instance.values(), key=n_contacts)
    else:
        best = next(iter(by_instance.values()))
    return prot_xyz, {k: v[1] for k, v in best.items()}


def contacts(prot: Dict, lig: Dict, cutoff: float = 5.0) -> Tuple[set, float]:
    """Protein residues with any atom within ``cutoff`` angstrom of a ligand atom, and the smallest protein-ligand
    atom distance (angstrom; very small values mean a steric clash). Inputs map atom key -> xyz.
    """
    pk = list(prot)
    d = cdist(np.vstack([prot[k] for k in pk]), np.vstack(list(lig.values())))
    mins = d.min(axis=1)
    return {pk[i][0] for i in np.where(mins <= cutoff)[0]}, float(d.min())


def run(oof: pd.DataFrame, out_dir) -> Dict:
    """Section h. Check whether predicted ligand poses are physically sensible and in the right place (see module
    docstring). ``oof`` is results/pocket_warning/heldout_risk_scores.csv
    (300 bound predictions, each scored by a model that never saw its protein). Writes h_*.csv to ``out_dir``; returns the numbers.
    """
    from rdkit import Chem
    from analysis.crystal_geometry import load_case, read_ca, select_chain, evaluate
    from pocket_warning.features import kabsch_aligned_rmsd
    rows = []
    for case in load_cases_csv():
        gene = case["gene"]
        base = ROOT / "data" / "cases" / case["group"]
        definition = load_case(base / (case["case"] + ".json"))
        seq = definition["sequence"]
        mask = evaluate(definition, base)
        core = mask["core_positions"]
        union_pocket = set(mask["pocket_positions"])  # crystal pocket = residues within 5 Å of either ligand
        for state in BOUND:
            st = definition["states"][state]
            crystal_entry = st["crystal"]
            cpath = base / crystal_entry["path"]
            block = gemmi.cif.read(str(cpath)).sole_block()
            prot_asym, _ = select_chain(block, crystal_entry["chain"], crystal_entry.get("chain_id_type", "author"))
            lig_asym = st.get("ligand_label_asym")
            cprot, clig = heavy_atoms(cpath, prot_asym, lig_asym, st.get("ccd"))
            if not clig:
                raise ValueError(f"No ligand {st.get('ccd')} found in {cpath.name} (asym {lig_asym})")
            crystal_ca = read_ca(crystal_entry, base, seq)[0]
            c_contacts, _ = contacts(cprot, clig) if clig else (set(), np.nan)
            c_centroid = np.mean(np.vstack(list(clig.values())), axis=0) if clig else None
            mol = Chem.MolFromSmiles(st["smiles"])
            smiles_heavy = mol.GetNumHeavyAtoms() if mol is not None else None
            job = case[state + "_job"]
            for arm in ARMS:
                for rank in range(5):
                    path = ROOT / "runs" / arm / "boltz_results_inputs" / "predictions" / job / f"{job}_model_{rank}.cif"
                    pprot, plig = heavy_atoms(path, "A", "B")
                    p_contacts, min_d = contacts(pprot, plig)
                    model_ca = read_ca({"path": str(path), "chain": "A", "chain_id_type": "label"}, base, seq)[0]
                    mob = np.array([model_ca[p] for p in core]); fix = np.array([crystal_ca[p] for p in core])
                    lig_xyz = np.vstack(list(plig.values()))
                    # transform ligand centroid with the core superposition
                    xc, yc = mob.mean(0), fix.mean(0)
                    u, _, vt = np.linalg.svd((mob - xc).T @ (fix - yc)); u[:, -1] *= np.sign(np.linalg.det(u @ vt))
                    p_centroid = (lig_xyz.mean(0) - xc) @ (u @ vt) + yc
                    jacc = len(p_contacts & c_contacts) / len(p_contacts | c_contacts) if (p_contacts | c_contacts) else np.nan
                    jacc_union = len(p_contacts & union_pocket) / len(p_contacts | union_pocket)
                    rows.append({"arm": arm, "protein": gene, "state": state, "job": job, "rank": rank,
                                 "n_pred_contacts": len(p_contacts), "n_crystal_contacts": len(c_contacts),
                                 "pocket_jaccard_pred_vs_crystal": jacc, "pocket_jaccard_pred_vs_union_pocket": jacc_union,
                                 "min_protein_ligand_heavy_atom_distance_A": min_d,
                                 "ligand_centroid_displacement_A": float(np.linalg.norm(p_centroid - c_centroid)) if c_centroid is not None else np.nan,
                                 "pred_ligand_heavy_atoms": len(plig), "crystal_ligand_heavy_atoms": len(clig),
                                 "smiles_heavy_atoms": smiles_heavy, "json_modeled_ligand_heavy_atoms": st.get("modeled_ligand_heavy_atoms"),
                                 "json_expected_ligand_heavy_atoms": st.get("expected_ligand_heavy_atoms"),
                                 "core_rmsd_model_vs_crystal_A": kabsch_aligned_rmsd(mob, fix, mob, fix)})
    df = pd.DataFrame(rows).merge(oof[["arm", "protein", "state", "rank", "own_pocket_rmsd", "wrong_pocket", "ligand_iptm", "confidence_score"]],
                                   on=["arm", "protein", "state", "rank"])
    write_csv(df.round(4), out_dir, "h_pose_pathology.csv")
    clash = df["min_protein_ligand_heavy_atom_distance_A"]
    by_input = df.groupby("job").agg(min_d_min=("min_protein_ligand_heavy_atom_distance_A", "min"), min_d_max=("min_protein_ligand_heavy_atom_distance_A", "max"),
                                     n_below_2p0=("min_protein_ligand_heavy_atom_distance_A", lambda s: int((s < 2.0).sum())),
                                     disp_min=("ligand_centroid_displacement_A", "min"), disp_max=("ligand_centroid_displacement_A", "max"),
                                     jacc_min=("pocket_jaccard_pred_vs_crystal", "min"), jacc_max=("pocket_jaccard_pred_vs_crystal", "max")).round(3)
    write_csv(by_input.reset_index(), out_dir, "h_pose_pathology_by_input.csv")
    grin = df[df.job == "GRIN1_B"]; cdk = df[df.job == "CDK2_A"]
    smiles_mismatch = df[(df.pred_ligand_heavy_atoms != df.smiles_heavy_atoms)]
    crystal_mismatch = df.drop_duplicates("job")
    crystal_mismatch = crystal_mismatch[crystal_mismatch.crystal_ligand_heavy_atoms != crystal_mismatch.smiles_heavy_atoms]
    return {
        "n_models": int(len(df)),
        "pocket_jaccard_vs_own_ligand_crystal_contacts": {
            "definition": "predicted 5 Å contacts vs. residues within 5 Å of the same ligand in its own crystal",
            "mean_all": r4(df.pocket_jaccard_pred_vs_crystal.mean()),
            "mean_accurate": r4(df.loc[df.wrong_pocket == 0, "pocket_jaccard_pred_vs_crystal"].mean()),
            "mean_wrong": r4(df.loc[df.wrong_pocket == 1, "pocket_jaccard_pred_vs_crystal"].mean())},
        "pocket_jaccard_vs_benchmark_union_pocket": {
            "definition": "predicted 5 Å contacts vs. the benchmark pocket mask (residues within 5 Å of either ligand; data/cases/moving/*.json)",
            "mean_all": r4(df.pocket_jaccard_pred_vs_union_pocket.mean()),
            "mean_accurate": r4(df.loc[df.wrong_pocket == 0, "pocket_jaccard_pred_vs_union_pocket"].mean()),
            "mean_wrong": r4(df.loc[df.wrong_pocket == 1, "pocket_jaccard_pred_vs_union_pocket"].mean())},
        "clash_check": {"definition": "minimum protein–ligand heavy-atom distance in the predicted model",
                        "models_below_2p0_A": int((clash < 2.0).sum()), "models_below_2p2_A": int((clash < 2.2).sum()),
                        "inputs_with_any_below_2p0_A": sorted(df.loc[clash < 2.0, "job"].unique().tolist()),
                        "GRIN1_B": {"n_below_2p0_of_10": int((grin.min_protein_ligand_heavy_atom_distance_A < 2.0).sum()),
                                    "range_of_clashing_min_distances_A": [r4(grin.loc[grin.min_protein_ligand_heavy_atom_distance_A < 2.0, "min_protein_ligand_heavy_atom_distance_A"].min()),
                                                                          r4(grin.loc[grin.min_protein_ligand_heavy_atom_distance_A < 2.0, "min_protein_ligand_heavy_atom_distance_A"].max())],
                                    "ligand_iptm_range": [r4(grin.ligand_iptm.min()), r4(grin.ligand_iptm.max())],
                                    "confidence_range": [r4(grin.confidence_score.min()), r4(grin.confidence_score.max())]}},
        "ligand_centroid_displacement": {"CDK2_A": {"range_A": [r4(cdk.ligand_centroid_displacement_A.min()), r4(cdk.ligand_centroid_displacement_A.max())],
                                                    "jaccard_range": [r4(cdk.pocket_jaccard_pred_vs_crystal.min()), r4(cdk.pocket_jaccard_pred_vs_crystal.max())],
                                                    "ligand_iptm_range": [r4(cdk.ligand_iptm.min()), r4(cdk.ligand_iptm.max())]},
                                         "inputs_with_all_10_above_5_A": sorted(df.groupby("job").ligand_centroid_displacement_A.min().pipe(lambda s: s[s > 5]).index.tolist()),
                                         "median_all_A": r4(df.ligand_centroid_displacement_A.median())},
        "smiles_heavy_atom_check": {"predicted_models_mismatching_smiles": int(len(smiles_mismatch)),
                                    "crystal_ligands_mismatching_smiles": crystal_mismatch[["job", "crystal_ligand_heavy_atoms", "smiles_heavy_atoms", "json_modeled_ligand_heavy_atoms"]].to_dict(orient="records")},
    }
