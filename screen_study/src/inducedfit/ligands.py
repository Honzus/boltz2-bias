"""Decide which small molecules in a crystal structure are *ligands* worth analysing.

A crystal structure contains much more than the protein and the drug-like molecule we care
about. Crystallographers add buffers, salts, cryo-protectants and detergents (sulfate, glycerol,
PEG, ...), and those also end up modelled in the deposited file. They are called *artifacts*.
If we treated a glycerol as "the ligand" we would measure how the protein accommodates a
cryo-protectant, which is meaningless for induced fit.

We therefore use *positive* selection: a non-polymer residue counts as a ligand only when it
passes every rule in `docs/PIPELINE_SPEC.md` (not water, not on the artifact list, at least 5
heavy atoms and 2 carbons, touching at least 2 polymer residues within 4 Å). The artifact list is
the union of two curated community lists (BioLiP and PLINDER), see `data/ref/SOURCES.md`.

The module also flags properties that act as covariates later on:

- **covalent** ligands are chemically bonded to the protein (e.g. sotorasib on KRAS Cys12), so
  their pocket is shaped by a bond, not only by non-covalent fit;
- **nucleotides** (ATP, GDP, ...) are the natural substrates of kinases/GTPases rather than drugs;
- the **Murcko scaffold** (ring systems plus the linkers between them) groups chemically related
  ligands, which is how the noise model tells "same chemotype" from "different chemotype" pairs.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import gemmi
import numpy as np
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.spatial import cKDTree

log = logging.getLogger(__name__)

#: Repository-level reference data (see data/ref/SOURCES.md for provenance).
REF_DIR = Path(__file__).resolve().parents[2] / "data" / "ref"

#: Distance (Å) used for every "is touching" decision in this module.
CONTACT_CUTOFF = 4.0
MIN_HEAVY_ATOMS = 5
MIN_CARBONS = 2
MIN_CONTACT_RESIDUES = 2
#: Mean occupancies closer than this count as a tie (same tolerance as `structure.py`).
OCC_TIE_TOL = 1e-6

#: Nucleoside di-/triphosphates and their non-hydrolysable analogues. These are the natural
#: substrates of kinases and GTPases, so a pocket holding one is a "native" state, not a drug-bound one.
NUCLEOTIDES = frozenset({
    # adenine: ATP, ADP, AMP and the analogues AMP-PNP, AMP-PCP, ATP-gamma-S, AMP-CPP
    "ATP", "ADP", "AMP", "ANP", "ACP", "AGS", "APC",
    # guanine: GTP, GDP, GMP and the analogues GMP-PNP, GMP-PCP, GTP-gamma-S
    "GTP", "GDP", "5GP", "GNP", "GCP", "GSP",
    # pyrimidine NTP/NDPs
    "CTP", "CDP", "UTP", "UDP", "TTP", "TYD",
})

#: Redox, methylation, heme, and acyl cofactors frequently co-bound beside inhibitors.
COFACTORS = frozenset({
    "NAD", "NAI", "NAP", "NDP", "NDO", "SAM", "SAH", "SFG", "FAD", "FMN", "PLP", "HEM", "HEC", "COA", "ACO",
})


def is_cofactor(comp_id: str) -> bool:
    """True if ``comp_id`` is a standard enzymatic cofactor or nucleotide."""
    c = str(comp_id).strip().upper()
    return c in COFACTORS or c in NUCLEOTIDES


@dataclass
class Ligand:
    """One ligand instance (one residue) in one PDB entry.

    `auth_chain`/`auth_seq` are the author identifiers of the ligand residue itself, and
    `label_asym` is its mmCIF ``label_asym_id`` (gemmi "subchain"). `coords` holds heavy atoms only,
    after the altloc policy, in the same order as `atom_names`.
    """

    pdb_id: str
    comp_id: str
    auth_chain: str
    auth_seq: int
    label_asym: str
    coords: np.ndarray
    atom_names: list[str]
    is_covalent: bool
    is_nucleotide: bool
    contact_chains: list[str]


# ----------------------------------------------------------------------------- artifact list
def load_artifact_set(ref_dir: Path | str = REF_DIR) -> set[str]:
    """Return the CCD codes treated as crystallisation artifacts: BioLiP list ∪ PLINDER badlist.

    Two kinds of code are removed again:

    - MSE (selenomethionine): BioLiP lists it, but it is a polymer residue that `structure.py`
      converts to MET, never a ligand candidate;
    - the nucleotides in `NUCLEOTIDES`: BioLiP lists the GTP analogue GCP (GMP-PCP) as an artifact,
      but the spec keeps nucleotides as ligands and flags them with `is_nucleotide`.

    Water is handled separately.
    """
    return set(_artifact_set(str(ref_dir)))


@lru_cache(maxsize=4)
def _artifact_set(ref_dir: str) -> frozenset[str]:
    ref = Path(ref_dir)
    codes: set[str] = set()
    # BioLiP: "CODE<TAB>description", no header.
    for line in (ref / "biolip_ligand_list.txt").read_text().splitlines():
        if line.strip():
            codes.add(line.split("\t", 1)[0].strip().upper())
    # PLINDER: one code per line; "#" lines are comments (including codes commented out as obsolete).
    for line in (ref / "plinder_artifacts_badlist.csv").read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            codes.add(line.split()[0].upper())
    codes.discard("MSE")
    return frozenset(codes - NUCLEOTIDES)


# ----------------------------------------------------------------------------- ligand finding
def find_ligands(st: gemmi.Structure, pdb_id: str, artifacts: set[str] | None = None) -> list[Ligand]:
    """Return every ligand instance in model 1 of `st` that passes the positive-selection rules.

    Each residue of a non-polymer entity is judged on its own (so a ligand bound in chains A, B
    and C gives three `Ligand` objects). The rules are applied after keeping heavy atoms and
    resolving alternate locations (highest mean occupancy wins, ties go to the first listed):

    Alternate locations are resolved per residue *position* (auth chain + seqid), so when two
    different compounds are modelled at one site under different altlocs (microheterogeneity)
    only the more occupied one survives, exactly as in `structure.load_structure`.

    1. not water;
    2. `comp_id` not in the artifact set;
    3. at least 5 heavy atoms and at least 2 carbons (this also rules out every single-atom ion,
       so metals are never ligands);
    4. heavy atoms within 4.0 Å of at least 2 distinct polymer residues.

    Ligands split over several residues are out of scope and are skipped with a log
    message: branched entities (glycans) and non-polymer residues covalently linked to another
    non-polymer residue. Peptide ligands are polymers and are never candidates here.

    Contacts are computed within the asymmetric unit only (no symmetry mates), so a molecule
    that only touches a neighbouring copy in the crystal lattice does not qualify.
    """
    artifacts = load_artifact_set() if artifacts is None else artifacts
    model = st[0]
    polymer_tree, polymer_keys = _polymer_atom_index(model)
    covalent_to_polymer, multi_residue = _covalent_partners(st, model)

    ligands: list[Ligand] = []
    for chain in model:
        best_alt = _best_altloc_per_position(chain)
        for res in chain:
            if res.entity_type == gemmi.EntityType.Branched:
                log.info("%s: skipping %s %s%s, part of a branched (glycan) entity",
                         pdb_id, res.name, chain.name, res.seqid)
                continue
            if res.entity_type != gemmi.EntityType.NonPolymer or res.is_water():
                continue
            rid = _res_key(chain.name, res)
            if res.name in artifacts:
                log.debug("%s: %s %s%s is an artifact", pdb_id, res.name, chain.name, res.seqid)
                continue
            if rid in multi_residue:
                log.info("%s: skipping %s %s%s, covalently linked to another non-polymer residue "
                         "(multi-residue ligand)", pdb_id, res.name, chain.name, res.seqid)
                continue

            atoms = [a for a in res if not a.is_hydrogen()
                     and (not a.has_altloc() or a.altloc == best_alt.get(str(res.seqid)))]
            n_carbon = sum(a.element == gemmi.Element("C") for a in atoms)
            if len(atoms) < MIN_HEAVY_ATOMS or n_carbon < MIN_CARBONS:
                log.debug("%s: %s %s%s too small (%d heavy, %d C)", pdb_id, res.name,
                          chain.name, res.seqid, len(atoms), n_carbon)
                continue

            coords = np.array([a.pos.tolist() for a in atoms], dtype=float)
            touched = _touched_polymer_residues(coords, polymer_tree, polymer_keys)
            if len(touched) < MIN_CONTACT_RESIDUES:
                log.debug("%s: %s %s%s touches %d polymer residues", pdb_id, res.name,
                          chain.name, res.seqid, len(touched))
                continue

            ligands.append(Ligand(
                pdb_id=pdb_id.upper(),
                comp_id=res.name,
                auth_chain=chain.name,
                auth_seq=res.seqid.num,
                label_asym=res.subchain,
                coords=coords,
                atom_names=[a.name for a in atoms],
                is_covalent=rid in covalent_to_polymer,
                is_nucleotide=res.name in NUCLEOTIDES,
                contact_chains=sorted({key[0] for key in touched}),
            ))
    return ligands


def metal_near_site(st: gemmi.Structure, lig: Ligand, cutoff: float = CONTACT_CUTOFF) -> bool:
    """True if a metal ion in model 1 lies within `cutoff` Å of any heavy atom of `lig`.

    Metals (Mg, Zn, Mn, ...) are never ligands themselves, but a metal bridging ligand and protein
    changes how the pocket looks, so it is recorded as a per-unit covariate (`metal_near_site`).
    A metal that is part of the ligand itself (e.g. the ruthenium of an organometallic kinase
    inhibitor, PDB 2BZH) is not a separate ion and is ignored.
    """
    metal_xyz = [a.pos.tolist()
                 for chain in st[0] for res in chain
                 if res.entity_type == gemmi.EntityType.NonPolymer
                 and (chain.name, res.seqid.num, res.name) != (lig.auth_chain, lig.auth_seq, lig.comp_id)
                 for a in res if a.element.is_metal]
    if not metal_xyz:
        return False
    dist, _ = cKDTree(np.array(metal_xyz)).query(lig.coords, k=1)
    return bool(np.min(dist) <= cutoff)


def _res_key(chain_name: str, res: gemmi.Residue) -> tuple[str, str, str]:
    """Identify a residue within one model: (auth chain, auth seqid incl. insertion code, comp_id)."""
    return chain_name, str(res.seqid), res.name


def _best_altloc_per_position(chain: gemmi.Chain) -> dict[str, str]:
    """The altloc letter to keep at each residue position of `chain` (key: str(seqid)).

    This is the altloc policy shared with `structure.py`: atoms without an altloc are always kept;
    among the altloc letters of all heavy atoms at one position (which may belong to several
    residues, see microheterogeneity), keep the one with the highest mean occupancy, and on a tie
    (within `OCC_TIE_TOL`) the one listed first. Positions without altlocs are absent. It is
    idempotent, so it is safe on a structure that `structure.load_structure` already resolved.
    """
    occ: dict[str, dict[str, list[float]]] = {}
    for res in chain:
        for a in res:
            if a.has_altloc() and not a.is_hydrogen():
                occ.setdefault(str(res.seqid), {}).setdefault(a.altloc, []).append(a.occ)
    best: dict[str, str] = {}
    for pos, by_alt in occ.items():
        best_occ = -np.inf
        for alt, occs in by_alt.items():  # insertion order = order listed in the file
            if np.mean(occs) > best_occ + OCC_TIE_TOL:
                best[pos], best_occ = alt, float(np.mean(occs))
    return best


def _polymer_atom_index(model: gemmi.Model) -> tuple[cKDTree | None, list[tuple[str, str]]]:
    """KD-tree over polymer heavy atoms, plus the (auth chain, seqid) of each atom.

    All altlocs of polymer atoms are included: a ligand touching either conformation of a side
    chain is in contact with that residue.
    """
    xyz, keys = [], []
    for chain in model:
        for res in chain:
            if res.entity_type != gemmi.EntityType.Polymer:
                continue
            for a in res:
                if not a.is_hydrogen():
                    xyz.append(a.pos.tolist())
                    keys.append((chain.name, str(res.seqid)))
    return (cKDTree(np.array(xyz)) if xyz else None), keys


def _touched_polymer_residues(coords: np.ndarray, tree: cKDTree | None,
                              keys: list[tuple[str, str]]) -> set[tuple[str, str]]:
    """The (auth chain, seqid) of every polymer residue with a heavy atom within 4.0 Å of `coords`."""
    if tree is None:
        return set()
    hits = tree.query_ball_point(coords, r=CONTACT_CUTOFF)
    return {keys[i] for atom_hits in hits for i in atom_hits}


def _covalent_partners(st: gemmi.Structure, model: gemmi.Model
                       ) -> tuple[set[tuple[str, str, str]], set[tuple[str, str, str]]]:
    """Read covalent bonds (`_struct_conn` with conn_type `covale`) involving non-polymer residues.

    Returns two sets of residue keys: non-polymer residues bonded to a polymer atom (covalent
    ligands), and non-polymer residues bonded to another non-polymer residue (one ligand split
    over several CCD components). Metal coordination (`metalc`) and disulfides are other
    connection types and are ignored.
    """
    to_polymer: set[tuple[str, str, str]] = set()
    to_nonpolymer: set[tuple[str, str, str]] = set()
    for conn in st.connections:
        if conn.type != gemmi.ConnectionType.Covale:
            continue
        cras = [model.find_cra(p, ignore_segment=True) for p in (conn.partner1, conn.partner2)]
        if any(c.residue is None for c in cras):
            continue
        for me, other in (cras, cras[::-1]):
            if me.residue.entity_type != gemmi.EntityType.NonPolymer:
                continue
            key = _res_key(me.chain.name, me.residue)
            if other.residue.entity_type == gemmi.EntityType.Polymer:
                to_polymer.add(key)
            elif other.residue.entity_type == gemmi.EntityType.NonPolymer:
                to_nonpolymer.add(key)
    return to_polymer, to_nonpolymer


# ----------------------------------------------------------------------------- scaffolds
_LARGEST_FRAGMENT = rdMolStandardize.LargestFragmentChooser()
_UNCHARGER = rdMolStandardize.Uncharger()
_TAUTOMER_ENUM = rdMolStandardize.TautomerEnumerator()


def murcko_scaffold(smiles: str) -> str:
    """Canonical SMILES of the Bemis–Murcko scaffold of `smiles`; "" for an acyclic molecule.

    Standardises largest organic fragment, neutralises ionisable charges, and canonicalises NH/OH
    tautomers before extracting the Murcko scaffold so identical heterocycles deposited in different
    tautomer or protonation states map to the same chemotype. Stereochemistry is removed so
    enantiomers/diastereomers share a scaffold. Raises ValueError if RDKit cannot parse `smiles`.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit cannot parse SMILES {smiles!r}")
    if mol.GetRingInfo().NumRings() == 0:
        return ""
    mol = _LARGEST_FRAGMENT.choose(mol)
    mol = _UNCHARGER.uncharge(mol)
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    scaffold = _TAUTOMER_ENUM.Canonicalize(scaffold)
    return Chem.MolToSmiles(scaffold, isomericSmiles=False)
