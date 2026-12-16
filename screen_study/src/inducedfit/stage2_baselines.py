"""Stage 2 baselines (W5): simple per-residue flexibility scores on the reference chain, computed blind to labels.

Pre-registered in ``reports/stage2_preregistration.md`` §4. Every baseline is a per-residue score on the reference
chain of a target (``core.json`` ``reference_unit``), used only as within-target ranks. Signs are fixed so that
**higher = more mobile** (or, for the geometric baselines, "higher = the direction the hypothesis expects to move").

Baselines (names are fixed; they are the ``baseline`` column of the long tables)
-----------------------------------------------------------------------------------
``b_heavy_z``       B (primary comparator): mean isotropic B over the residue's heavy atoms, z-scored over all
                    UniProt-mapped heavy atoms of the chain (population sd), as ``bfactor.residue_zb`` at b790736.
``b_ca_z``          the same for the CA atom only (z over the chain's UniProt-mapped CA atoms).
``b_tls_z``         heavy-atom B z-scored within each TLS group of the chain (``_pdbx_refine_tls_group``, author
                    numbering); residues outside every group keep their whole-chain ``b_heavy_z``. One group ==
                    ``b_heavy_z``.
``anm_flexpert``    the official Flexpert ANM (``--output_enm``); added from the W4 prediction table
                    (:func:`flexpert_anm_rows`), not computed here.
``gnm_all``         ProDy GNM on the chain's CA, cutoff 7.3 Å, sqrt of the squared fluctuations over all non-zero
``gnm_slow10``      modes / over the 10 slowest non-zero modes.
``anm15_all``       ProDy ANM on the chain's CA, cutoff 15 Å, likewise.
``anm15_slow10``
``neg_wcn``         -WCN, WCN_i = sum_{j != i} 1 / d_ij^2 over the chain's CA.
``rsasa``           relative SASA of the ligand-free chain: biotite Shrake-Rupley (probe 1.4 Å, ProtOr radii,
                    1000 points), summed per residue, divided by the theoretical maximum ASA of Tien et al. 2013.
``loop``            biotite P-SEA (``annotate_sse``) on the chain: 1 for coil 'c', 0 for helix/strand.
``neg_lig_dist``    -(minimum heavy-atom distance from the residue to the reference unit's site ligand).
``sidechain_size``  side-chain heavy-atom count of the (parent) residue type.
``neg_break_dist``  -(label_seq_id distance to the nearest chain break or observed terminus),
                    ``stage2_inputs.break_distance``.
``core_dist``       diagnostic only (ensemble-derived): minimum distance from the residue's CA to a core CA
                    (``core.json`` ``core_unp``) of the reference chain.
``b_ens_median``    ORACLE reference, never a comparator: per unp_num, the median of ``b_heavy_z`` over all units
                    of the target (``units.csv`` rows), as ``bfactor.target_profile`` at b790736.

The whole observed chain is scored (tags, linkers and fusion partners included) so that cyclic-shift nulls and the
lag gate can use it. B is z-scored with the mean and sd of the UniProt-mapped atoms (the pre-registered rule); a
residue not mapped to the target (``unp_num`` empty) gets the same transform applied to its atoms. Within a TLS set
without any UniProt-mapped atom, the transform is undefined and the value is NaN. Residues without a CA get NaN for
the CA-based baselines (ENMs, -WCN, ``b_ca_z``, ``loop``, ``core_dist``).

The long reference table has the columns of :data:`LONG_COLUMNS`; the unit table those of :data:`UNIT_COLUMNS`.
Nothing here reads a label, a displacement or a prediction.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import gemmi
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from inducedfit.structure import ChainAtoms, extract_chains, load_structure

LONG_COLUMNS = ["target", "label_seq_id", "unp_num", "resname", "in_pocket", "observed", "baseline", "value"]
UNIT_COLUMNS = ["target", "folder", "pdb_id", "chain", "unp_num", "resname", "baseline", "value"]

BASELINES = ["b_heavy_z", "b_ca_z", "b_tls_z", "anm_flexpert", "gnm_all", "gnm_slow10", "anm15_all", "anm15_slow10",
             "neg_wcn", "rsasa", "loop", "neg_lig_dist", "sidechain_size", "neg_break_dist", "core_dist"]
ORACLE = "b_ens_median"
DIAGNOSTIC = ("core_dist",)
ENM_BASELINES = ("gnm_all", "gnm_slow10", "anm15_all", "anm15_slow10")

GNM_CUTOFF = 7.3
ANM_CUTOFF = 15.0
N_SLOW = 10
ZERO_TOL = 1e-6  # ProDy's ZERO: eigenvalues below it are rigid-body (zero) modes

# Theoretical maximum ASA (Å^2), Tien et al. 2013, PLoS ONE 8:e80635, "theoretical" column.
MAX_ASA_TIEN2013 = {
    "ALA": 129.0, "ARG": 274.0, "ASN": 195.0, "ASP": 193.0, "CYS": 167.0, "GLN": 225.0, "GLU": 223.0,
    "GLY": 104.0, "HIS": 224.0, "ILE": 197.0, "LEU": 201.0, "LYS": 236.0, "MET": 224.0, "PHE": 240.0,
    "PRO": 159.0, "SER": 155.0, "THR": 172.0, "TRP": 285.0, "TYR": 263.0, "VAL": 174.0,
}
# Side-chain heavy atoms of the standard residue types (atoms beyond N, CA, C, O).
SIDECHAIN_HEAVY = {
    "GLY": 0, "ALA": 1, "SER": 2, "CYS": 2, "PRO": 3, "THR": 3, "VAL": 3, "ASP": 4, "ASN": 4, "ILE": 4, "LEU": 4,
    "MET": 4, "GLU": 5, "GLN": 5, "LYS": 5, "HIS": 6, "PHE": 7, "ARG": 7, "TYR": 8, "TRP": 10,
}


# ----------------------------------------------------------------------------------------------
# B-factors
# ----------------------------------------------------------------------------------------------

def residue_zb(atoms: pd.DataFrame) -> pd.Series:
    """Mean z-scored B per residue (index ``unp_num``) for one chain's atom table (columns ``unp_num``, ``b``).

    The z-score uses every atom of the table (population sd); a chain with constant B (sd 0) returns NaN for every
    residue. Restored verbatim from ``inducedfit.bfactor.residue_zb`` at b790736.
    """
    b = atoms["b"].to_numpy(float)
    sd = np.nanstd(b)
    z = (b - np.nanmean(b)) / sd if sd > 0 else np.full_like(b, np.nan)
    return pd.Series(z, index=atoms.index).groupby(atoms["unp_num"].to_numpy()).mean().rename("zb")


def grouped_residue_z(b: np.ndarray, residue: np.ndarray, mapped: np.ndarray,
                      group: np.ndarray | None = None) -> pd.Series:
    """Mean z-B per residue, the z taken within each group with the mean and population sd of its mapped atoms.

    `b`, `residue`, `mapped` (bool: the atom's residue is UniProt-mapped) and `group` are per atom. Without groups
    every atom is in one set. A set whose mapped atoms are absent or have sd 0 gives NaN. With one set and all atoms
    mapped this is :func:`residue_zb`.
    """
    b = np.asarray(b, dtype=float)
    mapped = np.asarray(mapped, dtype=bool)
    group = np.zeros(len(b), dtype=int) if group is None else np.asarray(group)
    z = np.full(len(b), np.nan)
    for g in pd.unique(group):
        sel = group == g
        ref = b[sel & mapped]
        sd = np.nanstd(ref) if len(ref) else 0.0
        if sd > 0:
            z[sel] = (b[sel] - np.nanmean(ref)) / sd
    return pd.Series(z).groupby(np.asarray(residue)).mean()


def unit_b_profiles(chain: ChainAtoms) -> pd.DataFrame:
    """``b_heavy_z`` and ``b_ca_z`` per unp_num of one unit chain (columns unp_num, resname, b_heavy_z, b_ca_z)."""
    atoms = chain.atoms
    heavy = residue_zb(atoms)
    ca = atoms[atoms["atom_name"] == "CA"]
    ca_z = residue_zb(ca) if len(ca) else pd.Series(dtype=float)
    names = atoms.groupby("unp_num")["resname"].first()
    out = pd.DataFrame({"unp_num": heavy.index.astype(int), "resname": names.reindex(heavy.index).to_numpy(),
                        "b_heavy_z": heavy.to_numpy(), "b_ca_z": ca_z.reindex(heavy.index).to_numpy()})
    return out


def ensemble_median(unit_profiles: Sequence[pd.Series]) -> pd.DataFrame:
    """Per unp_num: median and mean over units of the per-unit ``b_heavy_z`` and the number of units observing it.

    One Series per ``units.csv`` row (index unp_num), as ``bfactor.target_profile`` at b790736.
    """
    mat = pd.concat(list(unit_profiles), axis=1)
    return pd.DataFrame({"unp_num": mat.index.astype(int), "zb_median": mat.median(axis=1).to_numpy(),
                         "zb_mean": mat.mean(axis=1).to_numpy(), "n_units": mat.notna().sum(axis=1).to_numpy()})


def unit_chain_profiles(units: pd.DataFrame, cache_dir: str | Path, unp_acc: str
                        ) -> tuple[dict[tuple[str, str], pd.DataFrame], list[pd.Series], list[str]]:
    """Per unit chain of a ``units.csv`` table (``pdb_id``, ``chain``): :func:`unit_b_profiles`.

    Each entry is re-loaded from the cached PDBe updated mmCIF with the pipeline loader (UniProt numbering, the
    pipeline altloc policy), as ``bfactor.target_profile`` at b790736. Returns the profiles keyed by (pdb_id, chain),
    one ``b_heavy_z`` Series (index unp_num) per units.csv row whose chain was found, and the missing unit chains.
    """
    profiles: dict[tuple[str, str], pd.DataFrame] = {}
    per_unit, missing = [], []
    cache: dict[str, dict] = {}
    for pdb_id, chain in zip(units["pdb_id"].astype(str), units["chain"].astype(str)):
        if (pdb_id, chain) not in profiles:
            if pdb_id not in cache:
                st, sifts = load_structure(Path(cache_dir) / f"{pdb_id.lower()}_updated.cif.gz")
                st.name = pdb_id
                cache = {pdb_id: {c.auth_chain: c for c in extract_chains(st, sifts, unp_acc)}}
            c = cache[pdb_id].get(chain)
            if c is None:
                missing.append(f"{pdb_id}_{chain}")
                continue
            profiles[(pdb_id, chain)] = unit_b_profiles(c)
        prof = profiles[(pdb_id, chain)]
        per_unit.append(pd.Series(prof["b_heavy_z"].to_numpy(), index=prof["unp_num"].to_numpy()))
    return profiles, per_unit, missing


def target_profile(units: pd.DataFrame, cache_dir: str | Path, unp_acc: str) -> pd.DataFrame:
    """``bfactor.target_profile`` at b790736: per unp_num the median / mean over units of the per-unit mean z-B and
    the number of units observing the residue (``attrs['missing']``: unit chains not found)."""
    _profiles, per_unit, missing = unit_chain_profiles(units, cache_dir, unp_acc)
    out = ensemble_median(per_unit)
    out.attrs["missing"] = missing
    return out


# ----------------------------------------------------------------------------------------------
# TLS groups
# ----------------------------------------------------------------------------------------------

_PHENIX = re.compile(r"^\s*\(?\s*chain\s+'?([A-Za-z0-9]+)'?\s+and\s+\(?\s*resi(?:d|seq)\s+(-?\d+)\s*(?:through|:)\s*"
                     r"(-?\d+)\s*\)?\s*\)?\s*$", re.IGNORECASE)
_PHENIX_CHAIN = re.compile(r"^\s*\(?\s*chain\s+'?([A-Za-z0-9]+)'?\s*\)?\s*$", re.IGNORECASE)
_BUSTER_ALL = re.compile(r"^\s*\{\s*([A-Za-z0-9]+)\|\*\s*\}\s*$")
_BUSTER_RANGE = re.compile(r"^\s*\{\s*([A-Za-z0-9]+)\|(-?\d+)\s*-\s*([A-Za-z0-9]+)\|(-?\d+)\s*\}\s*$")


@dataclass(frozen=True)
class TlsRange:
    """One TLS group restricted to one author chain: author residue numbers lo..hi (None = whole chain)."""

    group: str
    chain: str
    lo: int | None
    hi: int | None

    def contains(self, auth_seq: int) -> bool:
        return (self.lo is None or self.lo <= auth_seq) and (self.hi is None or auth_seq <= self.hi)


def parse_tls_selection(text: str) -> tuple[str, int | None, int | None]:
    """(chain, lo, hi) of a TLS selection string (Phenix ``chain 'A' and (resid 9 through 195 )``, BUSTER
    ``{ A|* }`` / ``{ A|5 - A|90 }``). Raises ``ValueError`` on anything else."""
    s = text.strip().strip("'\"").strip()
    for pat, conv in ((_PHENIX, lambda m: (m[1], int(m[2]), int(m[3]))),
                      (_PHENIX_CHAIN, lambda m: (m[1], None, None)),
                      (_BUSTER_ALL, lambda m: (m[1], None, None))):
        m = pat.match(s)
        if m:
            return conv(m)
    m = _BUSTER_RANGE.match(s)
    if m and m[1] == m[3]:
        return m[1], int(m[2]), int(m[4])
    raise ValueError(f"unsupported TLS selection: {text!r}")


def tls_ranges(groups: pd.DataFrame, auth_chain: str) -> list[TlsRange]:
    """TLS groups of `auth_chain` from a ``stage2_inputs.tls_groups`` table (tls_id, beg/end chain and seq,
    selection). Begin/end author fields are used when given, else the selection text is parsed.

    ``tls_id`` is ``refine_tls_id``, the TLS body: several segment rows of one body form one group (2RH1)."""
    out = []
    for g in groups.itertuples(index=False):
        if g.beg_chain or g.end_chain:
            if g.beg_chain != g.end_chain:
                raise ValueError(f"TLS group {g.tls_id} spans chains {g.beg_chain}-{g.end_chain}")
            chain, lo, hi = g.beg_chain, int(g.beg_seq), int(g.end_seq)
        else:
            chain, lo, hi = parse_tls_selection(g.selection)
        if chain == auth_chain:
            if not str(g.tls_id):
                raise ValueError("TLS group without refine_tls_id")
            out.append(TlsRange(str(g.tls_id), chain, lo, hi))
    return out


def tls_group_of(auth_seq: Iterable[int], ranges: Sequence[TlsRange]) -> np.ndarray:
    """TLS group label per residue ('' = outside every group). Raises if a residue lies in two groups."""
    out = []
    for s in auth_seq:
        hits = [r.group for r in ranges if r.contains(int(s))]
        if len(hits) > 1:
            raise ValueError(f"residue {s} in several TLS groups {hits}")
        out.append(hits[0] if hits else "")
    return np.array(out, dtype=object)


# ----------------------------------------------------------------------------------------------
# Elastic network models (numpy; ProDy is run in the Flexpert environment, scripts/stage2_enm_prody.py)
# ----------------------------------------------------------------------------------------------

def _modes(m: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    vals, vecs = np.linalg.eigh(m)
    nz = vals > ZERO_TOL
    return vals[nz], vecs[:, nz], int((~nz).sum())


def kirchhoff(coords: np.ndarray, cutoff: float = GNM_CUTOFF) -> np.ndarray:
    d = cdist(coords, coords)
    k = -((d <= cutoff) & (d > 0)).astype(float)
    np.fill_diagonal(k, -k.sum(axis=1))
    return k


def hessian(coords: np.ndarray, cutoff: float = ANM_CUTOFF) -> np.ndarray:
    n = len(coords)
    diff = coords[:, None, :] - coords[None, :, :]
    d2 = (diff ** 2).sum(-1)
    contact = (d2 <= cutoff ** 2) & (d2 > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        blocks = np.where(contact[:, :, None, None],
                          -diff[:, :, :, None] * diff[:, :, None, :] / d2[:, :, None, None], 0.0)
    idx = np.arange(n)
    blocks[idx, idx] = -blocks.sum(axis=1)
    return blocks.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)


def _flucts(vals: np.ndarray, vecs: np.ndarray, dim: int, n_modes: int | None) -> np.ndarray:
    if n_modes is not None:
        vals, vecs = vals[:n_modes], vecs[:, :n_modes]
    return np.sqrt((vecs ** 2 / vals).sum(axis=1).reshape(-1, dim).sum(axis=1))


def gnm_fluct(coords: np.ndarray, cutoff: float = GNM_CUTOFF, n_modes: int | None = None) -> tuple[np.ndarray, int]:
    """sqrt of the GNM squared fluctuation per node over all (or the `n_modes` slowest) non-zero modes; and the
    number of zero modes."""
    vals, vecs, n_zero = _modes(kirchhoff(np.asarray(coords, float), cutoff))
    return _flucts(vals, vecs, 1, n_modes), n_zero


def anm_fluct(coords: np.ndarray, cutoff: float = ANM_CUTOFF, n_modes: int | None = None) -> tuple[np.ndarray, int]:
    """sqrt of the ANM squared fluctuation per node (summed over x, y, z), all or the `n_modes` slowest non-zero
    modes; and the number of zero modes."""
    vals, vecs, n_zero = _modes(hessian(np.asarray(coords, float), cutoff))
    return _flucts(vals, vecs, 3, n_modes), n_zero


def enm_all(coords: np.ndarray) -> dict[str, np.ndarray]:
    """The four pre-registered ENM baselines (numpy implementation, used to cross-check ProDy and in tests)."""
    coords = np.asarray(coords, float)
    g = _modes(kirchhoff(coords, GNM_CUTOFF))
    a = _modes(hessian(coords, ANM_CUTOFF))
    return {"gnm_all": _flucts(g[0], g[1], 1, None), "gnm_slow10": _flucts(g[0], g[1], 1, N_SLOW),
            "anm15_all": _flucts(a[0], a[1], 3, None), "anm15_slow10": _flucts(a[0], a[1], 3, N_SLOW)}


# ----------------------------------------------------------------------------------------------
# Geometric baselines
# ----------------------------------------------------------------------------------------------

def wcn(coords: np.ndarray) -> np.ndarray:
    """Weighted contact number: sum over j != i of 1 / d_ij^2."""
    d2 = cdist(coords, coords, "sqeuclidean")
    np.fill_diagonal(d2, np.inf)
    return (1.0 / d2).sum(axis=1)


def _atom_array(atoms: pd.DataFrame, name_col: str = "resname"):
    import biotite.structure as struc

    arr = struc.AtomArray(len(atoms))
    arr.coord = atoms[["x", "y", "z"]].to_numpy(np.float32)
    arr.chain_id = np.full(len(atoms), "A")
    arr.res_id = atoms["label_seq_id"].to_numpy(int)
    arr.res_name = atoms[name_col].astype(str).to_numpy()
    arr.atom_name = atoms["atom_name"].astype(str).to_numpy()
    arr.element = atoms["element"].astype(str).str.upper().to_numpy()
    arr.hetero = np.zeros(len(atoms), dtype=bool)
    return arr


def residue_sasa(atoms: pd.DataFrame) -> pd.Series:
    """Absolute SASA per residue (index label_seq_id) of the chain alone (biotite Shrake-Rupley, defaults).

    ProtOr radii are looked up under the deposited residue name (column ``deposited`` if present), because a
    modified residue's extra atoms are unknown under its parent name (MAPK1 8AOJ CME: atom CE under CYS).
    """
    import biotite.structure as struc

    arr = _atom_array(atoms, "deposited" if "deposited" in atoms.columns else "resname")
    a = struc.sasa(arr, probe_radius=1.4)
    per_res = struc.apply_residue_wise(arr, a, np.nansum)
    return pd.Series(per_res, index=struc.get_residues(arr)[0])


def relative_sasa(atoms: pd.DataFrame) -> pd.Series:
    """SASA / Tien et al. 2013 theoretical max ASA of the residue type (column ``resname``) per label_seq_id."""
    sasa = residue_sasa(atoms)
    names = atoms.groupby("label_seq_id")["resname"].first().reindex(sasa.index)
    return sasa / names.map(MAX_ASA_TIEN2013).astype(float)


def loop_indicator(atoms: pd.DataFrame) -> pd.Series:
    """P-SEA per label_seq_id: 1.0 for coil, 0.0 for helix/strand, NaN where P-SEA assigns nothing (no CA)."""
    import biotite.structure as struc

    arr = _atom_array(atoms)
    sse = struc.annotate_sse(arr)
    ids = struc.get_residues(arr)[0]
    val = np.where(sse == int(struc.PSeaElement.COIL), 1.0, 0.0)
    val[sse == int(struc.PSeaElement.NONE)] = np.nan
    return pd.Series(val, index=ids)


def min_distance_to(atoms: pd.DataFrame, target_xyz: np.ndarray) -> pd.Series:
    """Per label_seq_id: minimum distance from any of the residue's atoms to any point of `target_xyz`."""
    d, _ = cKDTree(np.asarray(target_xyz, float)).query(atoms[["x", "y", "z"]].to_numpy(float), k=1)
    return pd.Series(d, index=atoms.index).groupby(atoms["label_seq_id"].to_numpy()).min()


def parse_unit_key(key: str) -> tuple[str, str, str, int]:
    """'5HU9_A_66K_601' -> ('5HU9', 'A', '66K', 601): PDB id, protein auth chain, ligand comp id, ligand auth seq."""
    parts = key.split("_")
    if len(parts) != 4:
        raise ValueError(f"unit key {key!r} is not PDB_CHAIN_COMP_SEQ")
    return parts[0], parts[1], parts[2], int(parts[3])


def find_site_ligand(model: gemmi.Model, auth_chain: str, comp_id: str, auth_seq: int) -> tuple[np.ndarray, str]:
    """Heavy-atom coordinates of the non-polymer residue `comp_id` `auth_seq`, and its auth chain.

    A residue in the protein's own auth chain is preferred (that is how ``pipeline.unit_key`` names the site);
    otherwise exactly one match in another chain is accepted. Raises ``ValueError`` if absent or ambiguous.
    """
    hits = []
    for chain in model:
        for res in chain:
            if res.name == comp_id and res.seqid.num == auth_seq and res.entity_type != gemmi.EntityType.Polymer:
                hits.append((chain.name, res))
    own = [h for h in hits if h[0] == auth_chain]
    pick = own if own else hits
    if len(pick) != 1:
        raise ValueError(f"site ligand {comp_id} {auth_seq} (chain {auth_chain}): {len(pick)} matches")
    name, res = pick[0]
    xyz = np.array([[a.pos.x, a.pos.y, a.pos.z] for a in res if not a.is_hydrogen()])
    if not len(xyz):
        raise ValueError(f"site ligand {comp_id} {auth_seq} has no heavy atoms")
    return xyz, name


# ----------------------------------------------------------------------------------------------
# Reference chain
# ----------------------------------------------------------------------------------------------

@dataclass
class ReferenceAtoms:
    """Heavy atoms of the whole observed reference polymer chain after the pipeline cleaning.

    ``atoms``: one row per atom with ``label_seq_id, auth_seq, resname`` (the written, parent residue type from the
    input map), ``deposited, atom_name, element, x, y, z, b, unp_num`` (<NA> when not mapped to the target),
    ``mapped``. ``chain`` is the pipeline :class:`ChainAtoms` of the same chain. ``model`` is the cleaned model 1.
    """

    atoms: pd.DataFrame
    chain: ChainAtoms
    model: gemmi.Model
    block: gemmi.cif.Block


def load_reference_atoms(path: str | Path, unp_acc: str, auth_chain: str, residue_map: pd.DataFrame) -> ReferenceAtoms:
    """Load the reference chain with ``structure.load_structure`` + ``extract_chains`` and check it against the
    input map (`residue_map`: the target's rows of ``stage2_input_map.csv``).

    Checks (``ValueError`` on failure): the observed label_seq_ids equal the map's; the UniProt numbers of the
    mapped residues equal the map's; every mapped atom's B and coordinates equal the ChainAtoms values exactly.
    """
    st, sifts = load_structure(path)
    block = gemmi.cif.read(str(path)).sole_block()
    st.name = block.name.upper()
    chains = {c.auth_chain: c for c in extract_chains(st, sifts, unp_acc)}
    if auth_chain not in chains:
        raise ValueError(f"{st.name}: chain {auth_chain} is not a target chain of {unp_acc}")
    polymer = st[0][auth_chain].get_polymer()
    m = residue_map.set_index("label_seq_id")
    rows = []
    for res in polymer:
        seq = res.label_seq
        if seq is None or seq not in m.index:
            raise ValueError(f"{st.name} {auth_chain}: residue {res.name} {res.seqid} not in the input map")
        r = m.loc[seq]
        unp = r["unp_num"]
        for a in res:
            rows.append((seq, res.seqid.num, r["resname"], res.name, a.name, a.element.name.upper(), a.pos.x,
                         a.pos.y, a.pos.z, a.b_iso, unp))
    atoms = pd.DataFrame(rows, columns=["label_seq_id", "auth_seq", "resname", "deposited", "atom_name", "element",
                                        "x", "y", "z", "b", "unp_num"])
    atoms["unp_num"] = atoms["unp_num"].astype("Int64")
    atoms["mapped"] = atoms["unp_num"].notna()

    obs_map = sorted(m.index[m["observed"].astype(bool)].astype(int))
    obs_st = sorted(atoms["label_seq_id"].unique().tolist())
    if obs_map != obs_st:
        raise ValueError(f"{st.name} {auth_chain}: observed residues differ from the input map")
    ca = chains[auth_chain]
    mine = atoms[atoms["mapped"]].assign(unp_num=lambda d: d["unp_num"].astype(int))
    j = mine.merge(ca.atoms, on=["unp_num", "atom_name"], how="outer", suffixes=("", "_p"), indicator=True)
    if (j["_merge"] != "both").any():
        raise ValueError(f"{st.name} {auth_chain}: mapped atoms differ from the pipeline ChainAtoms")
    if not (np.array_equal(j["b"], j["b_p"]) and np.array_equal(j[["x", "y", "z"]].to_numpy(),
                                                                 j[["x_p", "y_p", "z_p"]].to_numpy())):
        raise ValueError(f"{st.name} {auth_chain}: B or coordinates differ from the pipeline ChainAtoms")
    return ReferenceAtoms(atoms, ca, st[0], block)


def ca_table(atoms: pd.DataFrame) -> pd.DataFrame:
    """CA coordinates per residue (index label_seq_id), only residues with a CA."""
    return atoms[atoms["atom_name"] == "CA"].set_index("label_seq_id")[["x", "y", "z"]]


def reference_baselines(ref: ReferenceAtoms, residue_map: pd.DataFrame, site_key: str, core_unp: Iterable[int],
                        tls: pd.DataFrame, enm: Mapping[str, pd.Series] | None = None) -> tuple[pd.DataFrame, dict]:
    """Every baseline except ``anm_flexpert`` and ``b_ens_median`` for one reference chain.

    Returns a wide table (index label_seq_id over the observed residues; one column per baseline) and a dict of
    per-target diagnostics. `enm` holds the ProDy ENM series (index label_seq_id); without it the numpy ENM is used.
    `tls` is the ``stage2_inputs.tls_groups`` table of the entry.
    """
    from inducedfit.stage2_inputs import break_distance

    a = ref.atoms
    obs = sorted(a["label_seq_id"].unique().tolist())
    out = pd.DataFrame(index=pd.Index(obs, name="label_seq_id"))
    info: dict = {}

    # B: heavy atoms, CA, TLS groups
    out["b_heavy_z"] = grouped_residue_z(a["b"], a["label_seq_id"], a["mapped"])
    chk = residue_zb(ref.chain.atoms)
    seq_of = a[a["mapped"]].groupby("label_seq_id")["unp_num"].first().astype(int)
    info["b_heavy_vs_residue_zb_maxdiff"] = float(np.max(np.abs(out.loc[seq_of.index, "b_heavy_z"].to_numpy()
                                                               - chk.reindex(seq_of.to_numpy()).to_numpy())))
    cas = a[a["atom_name"] == "CA"]
    out["b_ca_z"] = grouped_residue_z(cas["b"], cas["label_seq_id"], cas["mapped"])
    ranges = tls_ranges(tls, ref.chain.auth_chain)
    grp = tls_group_of(a["auth_seq"], ranges) if ranges else np.zeros(len(a), dtype=object)
    out["b_tls_z"] = grouped_residue_z(a["b"], a["label_seq_id"], a["mapped"], grp)
    res_grp = pd.Series(grp, index=a.index).groupby(a["label_seq_id"].to_numpy()).first()
    if ranges:
        # Residues outside every TLS group carry no group offset in refinement: they keep the whole-chain z
        # (decided 2026-11-18, label-blind; affects MK14 5WJJ UniProt 116-118 and 174-177).
        outside = res_grp.index[res_grp == ""]
        out.loc[outside, "b_tls_z"] = out.loc[outside, "b_heavy_z"]
    info["n_tls_groups_chain"] = len(ranges)
    info["n_tls_sets_used"] = int(res_grp.nunique())
    info["n_res_outside_tls"] = int((res_grp == "").sum()) if ranges else 0

    # ENMs and WCN on CA
    ca = ca_table(a)
    xyz = ca.to_numpy(float)
    if enm is None:
        enm = {k: pd.Series(v, index=ca.index) for k, v in enm_all(xyz).items()}
    for k in ENM_BASELINES:
        out[k] = enm[k].reindex(out.index)
    out["neg_wcn"] = pd.Series(-wcn(xyz), index=ca.index).reindex(out.index)

    # surface, secondary structure
    out["rsasa"] = relative_sasa(a).reindex(out.index)
    out["loop"] = loop_indicator(a).reindex(out.index)

    # site ligand
    _pdb, chain, comp, seq = parse_unit_key(site_key)
    lig_xyz, lig_chain = find_site_ligand(ref.model, chain, comp, seq)
    out["neg_lig_dist"] = -min_distance_to(a, lig_xyz).reindex(out.index)
    info["ligand"] = f"{comp} {lig_chain} {seq} ({len(lig_xyz)} heavy atoms)"

    names = a.groupby("label_seq_id")["resname"].first()
    out["sidechain_size"] = names.map(SIDECHAIN_HEAVY).astype(float).reindex(out.index)
    out["neg_break_dist"] = [-float(break_distance(p, obs)) for p in out.index]

    # diagnostic: distance to the stable core
    core = set(int(u) for u in core_unp)
    unp_of_ca = a[(a["atom_name"] == "CA") & a["mapped"]].set_index("label_seq_id")["unp_num"].astype(int)
    core_seq = unp_of_ca.index[unp_of_ca.isin(core)]
    info["n_core"] = len(core)
    info["n_core_ca_in_reference"] = len(core_seq)
    out["core_dist"] = pd.Series(cdist(xyz, ca.loc[core_seq].to_numpy(float)).min(axis=1),
                                 index=ca.index).reindex(out.index)
    return out, info


def to_long(wide: pd.DataFrame, residue_map: pd.DataFrame, target: str) -> pd.DataFrame:
    """Long rows (:data:`LONG_COLUMNS`) of a wide baseline table (index label_seq_id) on the target's map rows."""
    m = residue_map[residue_map["observed"].astype(bool)].set_index("label_seq_id")
    w = wide.reindex(m.index)
    w.index.name = "label_seq_id"
    long = w.reset_index().melt(id_vars="label_seq_id", var_name="baseline", value_name="value")
    meta = m[["unp_num", "resname", "in_pocket", "observed"]].reset_index()
    long = long.merge(meta, on="label_seq_id", how="left", validate="many_to_one")
    long.insert(0, "target", target)
    return long[LONG_COLUMNS]


def flexpert_anm_rows(pred_long: pd.DataFrame) -> pd.DataFrame:
    """Baseline ``anm_flexpert`` from the W4 long prediction table (``flexpert_io.LONG_COLUMNS``).

    Placeholder for the orchestrator: the rows with ``model == 'flexpert_anm'`` (the official Flexpert ANM,
    ``--output_enm``, higher = more mobile), in :data:`LONG_COLUMNS` order. This module never reads a prediction
    file itself; the caller passes the table.
    """
    need = {"target", "model", "label_seq_id", "unp_num", "resname", "in_pocket", "observed", "value"}
    missing = need - set(pred_long.columns)
    if missing:
        raise ValueError(f"prediction table lacks columns {sorted(missing)}")
    p = pred_long[pred_long["model"] == "flexpert_anm"].copy()
    if p.duplicated(["target", "label_seq_id"]).any():
        raise ValueError("several flexpert_anm rows for one (target, label_seq_id); pass the reference rows only")
    p["baseline"] = "anm_flexpert"
    return p[LONG_COLUMNS].reset_index(drop=True)
