"""Crystal-structure geometry for one apo / holo-A / holo-B case (pocket RMSD after core alignment).

What "pocket RMSD after core alignment" means: each structure is reduced to its C-alpha atoms.
Two structures are first superposed using only a stable "core" set of residues (best rigid
rotation + translation, via SVD / Kabsch), so overall orientation is removed. Then the root-mean-
square distance is taken over a different set of residues, the binding "pocket". A large value
means the pocket itself changed shape while the rest of the protein stayed put. Residues are
matched by 1-based position in the full sequence; only positions present in all three crystals count.

Terms: a "crystal" is an experimentally measured structure stored as an mmCIF file (a text format
listing atoms). "apo" means no ligand bound; "A" and "B" are two different ligands. C-alpha is the
one backbone atom per residue used here as that residue's position. RMSD is in angstrom (A).

Input: a case JSON (data/cases/...) naming three crystal mmCIF files (apo, A, B), the sequence and
the core/pocket positions. Output: Python dicts used by score_samples.py and the analysis scripts.
This module is a library; it has no command line.
"""
import json

import gemmi
import numpy as np


STATES = ("apo", "A", "B")
PAIRS = (("apo", "A"), ("A", "B"))
STANDARD = frozenset("ACDEFGHIKLMNPQRSTVWY")
MIN_CORE = 20
MIN_POCKET = 10
MIN_COVERAGE = 0.70
DEFAULT_DISPLACEMENT = 2.0
# Shared by the analysis scripts: ligand-bound states and the pocket-error cutoff (Angstrom).
BOUND = ("A", "B")
CUTOFF_A = DEFAULT_DISPLACEMENT


def load_case(path):
    """Read and validate a case JSON (``path`` is a pathlib.Path); returns the dict.

    Checks the sequence, the three state names and that ``core_positions`` and
    ``pocket_positions`` are disjoint 1-based residue indices into the full sequence.
    """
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
    """Read one structure file (crystal or prediction) and return ``(coords, pdb_id, deposited)``.

    ``entry`` gives the file ``path`` (relative to ``base``) and ``chain``; ``expected`` is the full
    sequence. ``coords`` maps 1-based residue index -> C-alpha xyz (angstrom, numpy array of 3),
    from model 1, keeping the highest-occupancy alternative position. Raises ValueError if the
    sequence does not match.
    """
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
    """Superpose ``mobile`` onto ``fixed`` using only core residues, then return the pocket coordinates.

    ``mobile`` and ``fixed`` map residue index -> xyz. The best rigid rotation and translation
    (Kabsch algorithm, via SVD) is fitted on ``core_ids`` only, so that a pocket that really
    moved is not hidden by fitting on the pocket itself. Returns an (n_pocket, 3) array of the
    mobile structure's pocket C-alpha positions in the fixed structure's frame (angstrom).
    """
    coords = lambda d, ids: np.array([d[i] for i in ids])
    x, y = coords(mobile, core_ids), coords(fixed, core_ids)
    x_center, y_center = x.mean(axis=0), y.mean(axis=0)
    u, _, vt = np.linalg.svd((x-x_center).T @ (y-y_center))
    u[:, -1] *= np.sign(np.linalg.det(u @ vt))
    return (coords(mobile, pocket_ids)-x_center) @ (u@vt) + y_center


def rms(a, b):
    """Root-mean-square distance (angstrom) between two matched (n, 3) coordinate arrays."""
    return float(np.sqrt(np.mean(np.sum((a-b)**2, axis=1))))


def pair_preference(own, other):
    """Compare two RMSDs (angstrom) of one prediction, e.g. to the ligand-A and ligand-B crystals.

    Returns "own" if the first is smaller, "other" if the second is smaller, "tie" if within 1e-6 A.
    """
    if abs(own-other) <= 1e-6:
        return "tie"
    return "own" if own < other else "other"


def evaluate(case, base):
    """Crystal-only check of one case: pocket RMSD between the apo, A and B experimental structures.

    Returns the shared core/pocket residue positions, the three pairwise pocket RMSDs (Angstrom)
    and ``eligible`` (both apo-A and A-B gaps >= DEFAULT_DISPLACEMENT). Predictions are scored
    in score_samples.py.
    """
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
                  min_displacement_A=DEFAULT_DISPLACEMENT, eligible=all(gaps[a+'__'+b] >= DEFAULT_DISPLACEMENT for a,b in PAIRS))
    return answer
