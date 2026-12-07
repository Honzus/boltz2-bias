"""Measure whether a model recovers the open/closed or other pocket shapes in a matched triple."""
import argparse
import json
from pathlib import Path

import gemmi
import numpy as np


STATES = ("apo", "A", "B")
PAIRS = (("apo", "A"), ("A", "B"))
STANDARD = frozenset("ACDEFGHIKLMNPQRSTVWY")
MIN_CORE = 20
MIN_POCKET = 10
MIN_COVERAGE = 0.70
DEFAULT_DISPLACEMENT = 2.0


def load_case(path):
    case = json.loads(path.read_text())
    sequence = case["sequence"]
    if not isinstance(sequence, str) or not sequence or not set(sequence) <= STANDARD:
        raise ValueError("Provide the complete, uppercase, standard-amino-acid sequence.")
    if set(case["states"]) != set(STATES):
        raise ValueError("Provide three states named apo, A and B.")
    for name in ("core_positions", "pocket_positions"):
        values = case[name]
        if (not values or any(type(i) is not int or i < 1 or i > len(sequence) for i in values)
                or len(set(values)) != len(values)):
            raise ValueError(f"{name} must contain unique 1-based positions within the full protein sequence.")
    if set(case["core_positions"]) & set(case["pocket_positions"]):
        raise ValueError("Use a stable alignment core separate from the pocket.")
    denominator = case.get("pocket_reference_residue_count", len(case["pocket_positions"]))
    if type(denominator) is not int or denominator < len(case["pocket_positions"]):
        raise ValueError("The fixed pocket size must cover every mapped pocket position.")
    case["pocket_reference_residue_count"] = denominator
    return case


def select_chain(block, name, id_type):
    """Use a polymer atom for resolution. Author IDs can be shared by small molecules."""
    if id_type not in ("author", "label"):
        raise ValueError("chain_id_type must be author or label.")
    table = block.find("_atom_site.", ["label_asym_id", "auth_asym_id", "label_entity_id", "label_seq_id"])
    chain_column = 1 if id_type == "author" else 0
    candidates = {(r[0], r[2]) for r in table if r[3].isdigit() and r[chain_column] == name}
    if len(candidates) != 1:
        raise ValueError(f"Chain {name!r} ({id_type}) maps to {len(candidates)} polymer chains. Set an explicit label chain.")
    return next(iter(candidates))


def verify_sequence(block, entity, expected):
    """Boltz can write all-X canonical one-letter text. Read the actual ordered monomers."""
    info = block.get_mmcif_category("_entity_poly.")
    canonical = None
    if "pdbx_seq_one_letter_code_can" in info:
        for eid, value in zip(info["entity_id"], info["pdbx_seq_one_letter_code_can"]):
            if eid == entity and isinstance(value, str):
                canonical = "".join(value.split())
    monomers = {}
    deposited = {}
    for ent, position, residue in block.find("_entity_poly_seq.", ["entity_id", "num", "mon_id"]):
        if ent != entity:
            continue
        i = int(position)
        deposited.setdefault(i, set()).add(residue)
        code = gemmi.find_tabulated_residue(residue).one_letter_code.upper()
        if code not in STANDARD and canonical and 0 < i <= len(canonical):
            code = canonical[i-1]
        if i in monomers and monomers[i] != code:
            raise ValueError(f"More than one amino acid at entity position {i}.")
        monomers[i] = code
    if set(monomers) != set(range(1, len(expected)+1)):
        raise ValueError("Crystal/prediction polymer length or numbering differs from the declared full sequence.")
    for i, residue in enumerate(expected, 1):
        if monomers[i] != residue:
            raise ValueError(f"Sequence mismatch at position {i}: expected {residue}, found {monomers[i]}.")
    return tuple(tuple(sorted(deposited[i])) for i in range(1, len(expected)+1))


def read_ca(entry, base, expected):
    path = base / entry["path"]
    try:
        block = gemmi.cif.read(str(path)).sole_block()
        chain, entity = select_chain(block, entry["chain"], entry.get("chain_id_type", "author"))
        deposited = verify_sequence(block, entity, expected)
        columns = ["label_asym_id", "label_atom_id", "label_seq_id", "pdbx_PDB_model_num",
                   "label_alt_id", "occupancy", "Cartn_x", "Cartn_y", "Cartn_z", "type_symbol"]
        best = {}
        for r in block.find("_atom_site.", columns):
            if r[0] != chain or r[1] != "CA" or not r[2].isdigit() or r[3] != "1" or r[9] != "C":
                continue
            position = int(r[2])
            occupancy = float(r[5])
            if not np.isfinite(occupancy) or occupancy <= 0:
                continue
            # At equal occupancy, prefer a single unlabelled position, then A, then lexical order.
            rank = 0 if r[4] in (".", "?") else (1 if r[4] == "A" else 2)
            priority = (-occupancy, rank, r[4])
            xyz = np.asarray([float(r[i]) for i in (6, 7, 8)])
            if np.isfinite(xyz).all() and (position not in best or priority < best[position][0]):
                best[position] = (priority, xyz)
        if not best:
            raise ValueError("No verified model-1 Cα coordinates.")
        pdb_id = block.find_value("_entry.id") or block.name
        return {p: item[1] for p, item in best.items()}, pdb_id.upper(), deposited
    except (ValueError, RuntimeError, OSError) as exc:
        raise ValueError(f"{path}: {exc}") from exc


def aligned_pocket(mobile, fixed, core_ids, pocket_ids):
    coords = lambda d, ids: np.array([d[i] for i in ids])
    x, y = coords(mobile, core_ids), coords(fixed, core_ids)
    x_center, y_center = x.mean(axis=0), y.mean(axis=0)
    u, _, vt = np.linalg.svd((x-x_center).T @ (y-y_center))
    u[:, -1] *= np.sign(np.linalg.det(u @ vt))
    return (coords(mobile, pocket_ids)-x_center) @ (u@vt) + y_center


def rms(a, b):
    return float(np.sqrt(np.mean(np.sum((a-b)**2, axis=1))))


def pair_preference(own, other):
    if abs(own-other) <= 1e-6:
        return "tie"
    return "own" if own < other else "other"


def evaluate(case, base, reference_only=False, min_shift=DEFAULT_DISPLACEMENT, prediction_root=None):
    labels = case["states"]
    sequence = case["sequence"]
    crystals = {}
    entries = []
    apo_monomers = None
    for state in STATES:
        coords, pdb_id, monomers = read_ca(labels[state]["crystal"], base, sequence)
        declared_id = labels[state].get("pdb_id")
        if declared_id and pdb_id != declared_id.upper():
            raise ValueError(f"Expected {state} crystal {declared_id}, found {pdb_id}.")
        if state == "apo":
            apo_monomers = monomers
        elif monomers != apo_monomers:
            i = next(i for i, pair in enumerate(zip(apo_monomers, monomers), 1) if pair[0] != pair[1])
            raise ValueError(f"Experimental monomer mismatch at construct position {i}: "
                             f"apo {entries[0]} has {'/'.join(apo_monomers[i-1])}, "
                             f"{state} {pdb_id} has {'/'.join(monomers[i-1])}.")
        crystals[state] = coords
        entries.append(pdb_id)
    if len(set(entries)) != 3:
        raise ValueError("Select three distinct experimental PDB entries for a benchmark triple.")
    positions = set.intersection(*(set(model) for model in crystals.values()))
    core_ids = sorted(positions & set(case["core_positions"]))
    pocket_ids = sorted(positions & set(case["pocket_positions"]))
    denominator = case["pocket_reference_residue_count"]
    if len(core_ids) < MIN_CORE or len(pocket_ids) < MIN_POCKET or len(pocket_ids)/denominator < MIN_COVERAGE:
        raise ValueError(f"Insufficient shared crystal coverage: {len(core_ids)} core and "
                         f"{len(pocket_ids)}/{denominator} pocket residues.")
    reference = crystals["A"]
    exp = {s: aligned_pocket(x, reference, core_ids, pocket_ids) for s, x in crystals.items()}
    gaps = {a+'__'+b: rms(exp[a], exp[b]) for a, b in (("apo","A"),("A","B"),("apo","B"))}
    answer = dict(case_id=case["case_id"], core_positions=core_ids, pocket_positions=pocket_ids,
                  pocket_reference_residue_count=denominator, reference_displacements_A=gaps,
                  min_displacement_A=min_shift, eligible=all(gaps[a+'__'+b] >= min_shift for a,b in PAIRS))
    if reference_only:
        return answer
    predictions = {}
    for key in STATES:
        if prediction_root is None:
            entry = labels[key]["prediction"]
        else:
            candidates = sorted(prediction_root.rglob(f"{key}_model_0.cif"))
            if len(candidates) != 1:
                raise ValueError(f"Expected one native {key}_model_0.cif under {prediction_root}, found {len(candidates)}.")
            entry = {"path": str(candidates[0].resolve()), "chain": "A", "chain_id_type": "label"}
        model, _, _ = read_ca(entry, base, sequence)
        if not (set(core_ids) | set(pocket_ids)) <= set(model):
            raise ValueError(f"{key} prediction lacks a coordinate on the frozen crystal mask.")
        predictions[key] = aligned_pocket(model, reference, core_ids, pocket_ids)
    distances = {s: {k: rms(p, exp[k]) for k in STATES} for s, p in predictions.items()}
    answer["prediction_to_crystal_A"] = distances
    answer["verdicts"] = {}
    for a,b in PAIRS:
        pa = pair_preference(distances[a][a], distances[a][b])
        pb = pair_preference(distances[b][b], distances[b][a])
        outcome = "pass" if pa == "own" and pb == "own" else "did not pass"
        if gaps[a+'__'+b] < min_shift:
            outcome = "not distinguishable at chosen cutoff"
        answer["verdicts"][a+'__'+b] = {a: pa, b: pb, "result": outcome}
    return answer


def save_inputs(case, out_dir, msa):
    protein = {"id":"A", "sequence":case["sequence"]}
    if msa is not None:
        protein["msa"] = str(msa.resolve())
    records = {}
    for key in STATES:
        sequences = [{"protein": protein}]
        if key != "apo":
            smiles = case["states"][key]["smiles"]
            if not isinstance(smiles, str) or not smiles.strip():
                raise ValueError(f"Supply a nonempty ligand SMILES for {key}.")
            sequences.append({"ligand":{"id":"B", "smiles":smiles}})
        records[key] = {"version":1, "sequences":sequences}
    if records["A"]["sequences"][1] == records["B"]["sequences"][1]:
        raise ValueError("The two holo inputs specify identical SMILES.")
    out_dir.mkdir(exist_ok=True, parents=True)
    for key, record in records.items():
        # JSON syntax is valid YAML 1.2 and preserves charged/quoted SMILES exactly.
        (out_dir/(key+".yaml")).write_text(json.dumps(record, indent=2)+"\n")
    print(f"Wrote apo.yaml, A.yaml and B.yaml to {out_dir}.")


def show(case, report):
    print(f"{report['case_id']}  |  {len(report['core_positions'])} aligned core and "
          f"{len(report['pocket_positions'])}/{report['pocket_reference_residue_count']} shared pocket positions")
    for a,b in PAIRS:
        print(f"Crystal {a} versus {b}: {report['reference_displacements_A'][a+'__'+b]:.2f} Å")
    print("Both crystal contrasts meet cutoff:", report["eligible"])
    if "verdicts" in report:
        print("\nPrediction input             To apo      To A      To B   (Å)")
        for s, row in report["prediction_to_crystal_A"].items():
            print(f"{s+' / '+case['states'][s]['label']:<27s}{row['apo']:8.2f}{row['A']:10.2f}{row['B']:10.2f}")
        for pair, row in report["verdicts"].items():
            print(f"{pair.replace('__',' vs ')}: {row['result']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for mode in ("references","score"):
        p = sub.add_parser(mode, help="Check reference contrasts." if mode=="references" else "Score predictions against the references.")
        p.add_argument("case",type=Path);p.add_argument("--json",type=Path)
        p.add_argument("--min-shift",type=float,default=DEFAULT_DISPLACEMENT)
        if mode == "score":
            p.add_argument("--boltz-output", type=Path, help="Find rank-zero apo/A/B mmCIFs under a new prediction directory.")
    p=sub.add_parser("inputs",help="Generate three Boltz-2 YAML inputs from the sequence and SMILES.")
    p.add_argument("case",type=Path);p.add_argument("out_dir",type=Path)
    p.add_argument("--msa",type=Path,help="Use the same existing .a3m alignment for all states.")
    args=parser.parse_args()
    try:
        case=load_case(args.case)
        if args.command=="inputs":
            if args.msa and not args.msa.is_file():
                raise ValueError(f"No alignment file at {args.msa}.")
            save_inputs(case,args.out_dir,args.msa)
        else:
            if not np.isfinite(args.min_shift) or args.min_shift <= 0:
                raise ValueError("Choose a positive, finite displacement cutoff.")
            result=evaluate(case,args.case.parent,args.command=="references",args.min_shift,getattr(args,"boltz_output",None))
            show(case,result)
            if args.json:
                args.json.parent.mkdir(parents=True,exist_ok=True)
                args.json.write_text(json.dumps(result,indent=2)+"\n")
    except (ValueError,RuntimeError,OSError,KeyError) as exc:
        parser.exit(2, f"Could not {args.command}: {exc}\n")

if __name__=="__main__":
    main()
