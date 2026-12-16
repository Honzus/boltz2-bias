"""Steps A–E for one target: from a UniProt accession and PDB IDs to pocket-shape metrics with a noise floor.

What happens, in order (see ``docs/PIPELINE_SPEC.md``)
-----------------------------------------------------
1. **Entries.** Download each PDBe updated mmCIF, clean it (``structure.load_structure``), cut out every protein
   chain of the target in UniProt numbering (``structure.extract_chains``) and list its candidate ligands
   (``ligands.find_ligands``). A ligand is a candidate for every target chain it touches.
2. **Provisional frame.** Every chain is superposed onto one frame chain (the best-resolution chain) on a
   pairwise stable core. This is only precise enough to say *where* each ligand sits.
3. **Reference site.** The site we study is fixed by one reference ligand instance: ``--ref-ligand PDB:COMP``
   (that ligand in that entry), ``--ref-mol2`` (a ligand pose in its entry's own frame, matched to the nearest
   ligand instance in that entry), or by default the most common site, the place where ligands of the most
   chains overlap. A ligand given by name can still have several copies (2HZ4 has 4ST in three chains, only one
   of them in the ATP site), so among the copies we also take the most common site.
4. **Units and the core frame.** Each chain keeps the candidate that sterically overlaps the reference ligand
   (an atom pair within ``site_overlap`` Å, see ``pocket.select_site_ligand``); chains without one are dropped.
   The pocket is the union of residues touching the site ligands; the stable core is then recomputed on the units *without* the pocket
   (``align.iterative_core``), and the site ligands are re-selected in that frame until nothing changes. This
   breaks the circularity "the frame needs the pocket, the pocket needs the site, the site needs the frame".
5. **Pockets and frames.** Pockets (union and intersection) at every cutoff. Two frames: the core frame (pocket
   motion relative to the rest of the protein) and the pocket frame (each unit fitted on pocket Cα: local
   shape change only).
6. **Metrics, noise, rarefaction** on the union pocket of each cutoff, in both frames, and the output files.

The reference *unit* (the frame everything is superposed onto) follows the spec: best resolution among units
whose pocket is fully observed, ties to the first key. If no unit is fully observed, the one with the fewest
missing pocket residues is used.

Everything dropped along the way (entries, chains, ligands, core residues) is logged with its reason; the
``run_target`` entry point writes this log to ``results/<name>/run.log``.
"""
from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import gemmi
import numpy as np
import pandas as pd
import requests
from scipy.spatial import cKDTree

from inducedfit import fetch, ligands, metrics, noise, rules, subsample
from inducedfit.align import CoreResult, CoreTooSmallError, Transform, apply, iterative_core, pocket_align
from inducedfit.ligands import Ligand
from inducedfit.pocket import define_pocket, select_site_ligand
from inducedfit.structure import ChainAtoms, extract_chains, load_structure

log = logging.getLogger(__name__)

FRAMES = ("core", "pocket")
SUBSETS = ("ca", "sidechain", "all")
POCKET_MODES = ("union", "intersection")
MAX_SITE_ROUNDS = 5
"""Rounds of "core frame -> re-select site ligands" before giving up on a stable unit set (normally 1-2)."""
CORE_DEVIATION_WARN = 0.8
"""Mean core deviation (Å) above which the core probably still mixes domains that move relative to each other."""
_IDENTITY: Transform = (np.eye(3), np.zeros(3))


# ----------------------------------------------------------------------------------------------
# Data model
# ----------------------------------------------------------------------------------------------

@dataclass(eq=False)  # holds structures and arrays: compare by identity
class Entry:
    """One PDB entry: cleaned structure, its target chains and its candidate ligands."""

    pdb_id: str
    st: gemmi.Structure
    chains: list[ChainAtoms]
    ligands: list[Ligand]
    resolution: float = math.nan
    space_group: str = ""
    method: str = ""


@dataclass(eq=False)
class ChainItem:
    """One target chain before a site ligand is chosen (what the provisional alignment works on)."""

    key: str  # f"{pdb_id}_{auth_chain}"
    chain: ChainAtoms
    entry: Entry
    candidates: list[Ligand]


@dataclass(eq=False)
class Unit:
    """The unit of analysis: one protein chain and its one site ligand instance."""

    key: str  # f"{pdb_id}_{auth_chain}_{lig_comp}_{lig_auth_seq}"
    chain: ChainAtoms
    ligand: Ligand
    entry: Entry


@dataclass(eq=False)
class Assembly:
    """The units of one target in their core frame, with the pockets and reference choices that define them.

    ``pockets[(mode, cutoff)]`` are sorted UniProt numbers. ``ref_idx`` indexes ``units`` (the frame reference).
    ``ref_site`` is the reference ligand instance that fixed the site, and ``dropped`` maps every chain that had
    a candidate ligand but did not become a unit to the reason.
    """

    unp_acc: str
    units: list[Unit]
    ref_idx: int
    core: CoreResult
    pockets: dict[tuple[str, float], list[int]]
    cutoffs: tuple[float, ...]
    ref_site: tuple[str, Ligand]  # (chain key, ligand)
    dropped: dict[str, str] = field(default_factory=dict)

    @property
    def max_cutoff(self) -> float:
        return max(self.cutoffs)

    def pocket(self, cutoff: float, mode: str = "union") -> list[int]:
        return self.pockets[(mode, cutoff)]


def unit_key(chain: ChainAtoms, lig: Ligand) -> str:
    return f"{chain.pdb_id}_{chain.auth_chain}_{lig.comp_id}_{lig.auth_seq}"


# ----------------------------------------------------------------------------------------------
# Step 1: entries
# ----------------------------------------------------------------------------------------------

def load_entry(path: str | Path, pdb_id: str, unp_acc: str, meta: dict | None = None,
               artifacts: set[str] | None = None) -> Entry | None:
    """Load one cached ``_updated.cif.gz`` into an :class:`Entry`; None (logged) if it holds no target chain.

    ``meta`` is a row of ``fetch.fetch_entry_metadata``; fields it lacks are read from the file itself, so the
    pipeline also works offline on cached files.
    """
    pdb_id = pdb_id.upper()
    st, sifts = load_structure(path)
    st.name = pdb_id
    chains = extract_chains(st, sifts, unp_acc)
    if not chains:
        log.info("DROP entry %s: no polymer chain maps (mostly) to %s", pdb_id, unp_acc)
        return None
    meta = meta or {}
    resolution = _float(meta.get("resolution"))
    if math.isnan(resolution) and st.resolution > 0:
        resolution = float(st.resolution)
    method = meta.get("method")
    if not isinstance(method, str) or not method:
        method = "; ".join(e.method for e in st.meta.experiments)
    space_group = meta.get("space_group")
    if not isinstance(space_group, str) or not space_group:
        space_group = st.spacegroup_hm
    found = ligands.find_ligands(st, pdb_id, artifacts)
    log.info("entry %s: target chains %s; candidate ligands %s", pdb_id, [c.auth_chain for c in chains],
             [f"{lig.comp_id}{lig.auth_chain}{lig.auth_seq}" for lig in found])
    return Entry(pdb_id, st, chains, found, resolution, space_group, method)


def _float(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def chain_items(entries: Sequence[Entry]) -> list[ChainItem]:
    """One :class:`ChainItem` per target chain that touches at least one candidate ligand, sorted by key."""
    items = []
    for e in entries:
        for c in e.chains:
            cands = [lig for lig in e.ligands if c.auth_chain in lig.contact_chains]
            key = f"{e.pdb_id}_{c.auth_chain}"
            if not cands:
                log.info("DROP chain %s: no candidate ligand touches it", key)
                continue
            items.append(ChainItem(key, c, e, cands))
    return sorted(items, key=lambda it: it.key)


# ----------------------------------------------------------------------------------------------
# Steps 2-4: provisional frame, reference site, units in the core frame
# ----------------------------------------------------------------------------------------------

def _resolution_key(item: ChainItem | Unit) -> float:
    r = item.entry.resolution
    return r if np.isfinite(r) else np.inf


def provisional_frame(items: list[ChainItem], dropped: dict[str, str],
                      ref_pdb: str | None = None) -> dict[str, Transform]:
    """Superpose every chain onto the best-resolution chain on a pairwise stable core (pocket not excluded).

    Pairwise, not ensemble-wide, so that one short construct cannot shrink everybody's common residue set.
    Chains sharing too few stable Cα with the frame chain (e.g. another domain of the protein) get no transform
    and are recorded in ``dropped``. When the site is fixed by a reference entry (``ref_pdb``, from
    ``--ref-ligand``/``--ref-mol2``), the frame chain is taken from that entry, so that the chains dropped are
    the ones that cannot be superposed on the *reference* (KAT2A: with the bromodomain 5MLJ as the
    best-resolution frame, the HAT-domain reference entry 5H84 itself was dropped).
    """
    pool = [it for it in items if it.entry.pdb_id == ref_pdb] or items
    frame = min(pool, key=lambda it: (_resolution_key(it), it.key))
    transforms = {frame.key: _IDENTITY}
    for it in items:
        if it is frame:
            continue
        try:
            transforms[it.key] = iterative_core([frame, it], exclude=set(), ref_idx=0).transforms[it.key]
        except CoreTooSmallError as exc:
            dropped[it.key] = f"cannot be superposed on frame chain {frame.key} ({exc})"
    return transforms


def reference_site(items: list[ChainItem], transforms: dict[str, Transform], overlap_dist: float,
                   ref_ligand: tuple[str, str] | None = None,
                   ref_mol2: str | Path | None = None) -> tuple[ChainItem, Ligand]:
    """Pick the ligand instance (and the chain it is assigned to) that defines the site; see the module doc.

    The *popularity* of a (chain, ligand) placement is the number of distinct chains with some candidate ligand
    overlapping it (an atom pair within ``overlap_dist`` Å, the rule of ``pocket.select_site_ligand``) in the
    provisional frame. The most popular placement among the allowed ones wins; ties go to better resolution,
    then to the first key.
    """
    positions = [(it, lig, apply(lig.coords, *transforms[it.key])) for it in items if it.key in transforms
                 for lig in it.candidates]
    if not positions:
        raise ValueError("no candidate ligand in any superposable chain")
    owner = np.repeat(np.arange(len(positions)), [len(p[2]) for p in positions])
    tree = cKDTree(np.vstack([p[2] for p in positions]))
    popularity = [len({positions[owner[i]][0].key for near in tree.query_ball_point(xyz, r=overlap_dist)
                       for i in near}) for _, _, xyz in positions]

    if ref_mol2 is not None:
        pdb_id, mol2_xyz = read_mol2_heavy(ref_mol2)
        in_entry = [k for k, p in enumerate(positions) if p[0].entry.pdb_id == pdb_id]
        if not in_entry:
            raise ValueError(f"--ref-mol2: entry {pdb_id} has no candidate ligand in a target chain")
        # The mol2 pose is in its entry's own frame, so compare with untransformed ligand coordinates.
        target = mol2_xyz.mean(axis=0)
        dist = {k: float(np.linalg.norm(positions[k][1].coords.mean(axis=0) - target)) for k in in_entry}
        match = positions[min(dist, key=dist.get)][1]
        best = min(dist.values())
        log.info("reference mol2 %s matched to %s %s%d of %s (centroids %.2f Å apart)", ref_mol2,
                 match.comp_id, match.auth_chain, match.auth_seq, pdb_id, best)
        if best > 2.0:
            log.warning("reference mol2 centroid is %.2f Å from the nearest ligand of %s", best, pdb_id)
        # The matched ligand appears once per target chain it touches; keep its most popular placement.
        options = [k for k in in_entry if positions[k][1] is match]
    elif ref_ligand is not None:
        pdb_id, comp = ref_ligand
        options = [k for k, (it, lig, _) in enumerate(positions) if it.entry.pdb_id == pdb_id and lig.comp_id == comp]
        if not options:
            raise ValueError(f"--ref-ligand: no candidate {comp} in a target chain of {pdb_id}")
    else:
        options = list(range(len(positions)))

    k = min(options, key=lambda k: (-popularity[k], _resolution_key(positions[k][0]), positions[k][0].key,
                                    positions[k][1].auth_chain, positions[k][1].auth_seq))
    it, lig, _ = positions[k]
    log.info("reference site: %s %s%d of %s, placed by chain %s (overlapped by ligands of %d chains)",
             lig.comp_id, lig.auth_chain, lig.auth_seq, lig.pdb_id, it.key, popularity[k])
    return it, lig


def read_mol2_heavy(path: str | Path) -> tuple[str, np.ndarray]:
    """PDB ID (from a file name such as ``3p0g_ligand.mol2``) and heavy-atom coordinates of a mol2 ligand."""
    path = Path(path)
    m = re.match(r"([0-9][A-Za-z0-9]{3})(?:_|\.|$)", path.name)
    if not m:
        raise ValueError(f"cannot read a PDB ID from the mol2 file name {path.name!r} (expected e.g. 3p0g_ligand.mol2)")
    xyz, in_atoms = [], False
    for line in path.read_text().splitlines():
        if line.startswith("@<TRIPOS>"):
            in_atoms = line.strip() == "@<TRIPOS>ATOM"
            continue
        parts = line.split()
        if in_atoms and len(parts) >= 6 and parts[5].split(".")[0] not in ("H", "D"):
            xyz.append([float(v) for v in parts[2:5]])
    if not xyz:
        raise ValueError(f"{path}: no heavy atoms in @<TRIPOS>ATOM")
    return m.group(1).upper(), np.array(xyz)


def _select_units(items: list[ChainItem], transforms: dict[str, Transform], ref_coords: np.ndarray,
                  overlap_dist: float, dropped: dict[str, str]) -> list[Unit]:
    """Each chain's site ligand (the candidate overlapping the reference ligand most) -> units."""
    units = []
    ref_tree = cKDTree(ref_coords)
    for it in items:
        if it.key not in transforms:
            continue
        lig = select_site_ligand(it.candidates, ref_coords, transforms[it.key], overlap_dist)
        if lig is None:
            d = min(float(ref_tree.query(apply(c.coords, *transforms[it.key]))[0].min()) for c in it.candidates)
            dropped[it.key] = f"no ligand overlaps the reference site (closest atom pair {d:.1f} Å)"
            continue
        dropped.pop(it.key, None)
        units.append(Unit(unit_key(it.chain, lig), it.chain, lig, it.entry))
    return units


def choose_reference_unit(units: Sequence[Unit], pocket: Sequence[int]) -> int:
    """Index of the frame reference: fewest missing pocket residues (0 = fully observed), best resolution, key."""
    pocket = set(pocket)
    return min(range(len(units)), key=lambda i: (len(pocket - units[i].chain.observed),
                                                 _resolution_key(units[i]), units[i].key))


def assemble(entries: Sequence[Entry], unp_acc: str, cutoffs: Sequence[float] = (4.0, 5.0, 6.0),
             ref_ligand: tuple[str, str] | None = None, ref_mol2: str | Path | None = None,
             site_overlap: float = 2.0) -> Assembly:
    """Steps 2-5 of the module docstring: units in the stable-core frame, with pockets at every cutoff."""
    cutoffs = tuple(sorted(float(c) for c in cutoffs))
    items = chain_items(entries)
    if not items:
        raise ValueError("no target chain with a candidate ligand")
    dropped: dict[str, str] = {}
    ref_pdb = ref_ligand[0].upper() if ref_ligand else read_mol2_heavy(ref_mol2)[0] if ref_mol2 else None
    t0 = provisional_frame(items, dropped, ref_pdb)
    try:
        ref_item, ref_lig = reference_site(items, t0, site_overlap, ref_ligand, ref_mol2)
    except ValueError as exc:
        for key, reason in sorted(dropped.items()):
            log.info("DROP chain %s: %s", key, reason)
        raise ValueError(f"{exc} (chains dropped so far: {dropped or 'none'})") from exc
    units = _select_units(items, t0, apply(ref_lig.coords, *t0[ref_item.key]), site_overlap, dropped)
    by_chain = {it.key: it for it in items}

    for round_ in range(1, MAX_SITE_ROUNDS + 1):
        pocket = define_pocket(units, cutoffs[-1], "union")
        ref_idx = choose_reference_unit(units, pocket)
        core = iterative_core(units, exclude=set(pocket), ref_idx=ref_idx)
        # The reference site, carried into the new frame by the transform of the chain that holds it.
        holder = next(u for u in units if u.chain is ref_item.chain)
        ref_xyz = apply(ref_lig.coords, *core.transforms[holder.key])
        chain_t = {f"{u.chain.pdb_id}_{u.chain.auth_chain}": core.transforms[u.key] for u in units}
        new = _select_units([by_chain[k] for k in chain_t], chain_t, ref_xyz, site_overlap, dropped)
        if [u.key for u in new] == [u.key for u in units]:
            break
        if round_ == MAX_SITE_ROUNDS:
            log.warning("site ligands still changing after %d rounds; keeping the last consistent set",
                        MAX_SITE_ROUNDS)
            break
        log.info("site ligands changed in the core frame (round %d); recomputing the core", round_)
        units = new

    log.info("core: %d residues after %d rounds (history %s), mean deviation %.2f Å, converged=%s",
             len(core.core_unp), core.n_iter, core.history, float(np.mean(core.deviation)), core.converged)
    if np.mean(core.deviation) > CORE_DEVIATION_WARN or not core.converged:
        log.warning("core frame may be unreliable (mean deviation %.2f Å, converged=%s); compare with the "
                    "pocket frame", float(np.mean(core.deviation)), core.converged)
    for key, reason in sorted(dropped.items()):
        log.info("DROP chain %s: %s", key, reason)

    pockets = {(mode, c): define_pocket(units, c, mode) for mode in POCKET_MODES for c in cutoffs}
    return Assembly(unp_acc, units, ref_idx, core, pockets, cutoffs, (ref_item.key, ref_lig), dropped)


# ----------------------------------------------------------------------------------------------
# Step 5: frames and ensembles
# ----------------------------------------------------------------------------------------------

def frame_transforms(asm: Assembly, cutoff: float, frame: str) -> dict[str, Transform]:
    """Per-unit transforms into the reference unit's frame: the stable core, or the union pocket's Cα.

    In the pocket frame a unit sharing fewer than 3 pocket Cα with the reference cannot be fitted; it gets an
    all-NaN transform (so its coordinates become NaN and it drops out of every pair), and this is logged.
    """
    if frame == "core":
        return asm.core.transforms
    if frame != "pocket":
        raise ValueError(f"unknown frame {frame!r}")
    pocket = set(asm.pocket(cutoff))
    ref_ca = _ca_residues(asm.units[asm.ref_idx].chain) & pocket
    fit, out = [], {}
    for u in asm.units:
        if len(ref_ca & _ca_residues(u.chain)) >= 3:
            fit.append(u)
        else:
            log.info("DROP %s from the pocket frame at %g Å: < 3 pocket Cα shared with the reference", u.key, cutoff)
            out[u.key] = (np.full((3, 3), np.nan), np.full(3, np.nan))
    ref_key = asm.units[asm.ref_idx].key
    ref_pos = next(i for i, u in enumerate(fit) if u.key == ref_key)
    out.update(pocket_align(fit, sorted(pocket), ref_pos))
    return out


def _ca_residues(chain: ChainAtoms) -> set[int]:
    return set(chain.atoms.loc[chain.atoms["atom_name"] == "CA", "unp_num"].tolist())


def ensemble(asm: Assembly, cutoff: float, frame: str = "core") -> metrics.Ensemble:
    """The union pocket at ``cutoff`` as an :class:`metrics.Ensemble` in ``frame``, symmetric names canonicalised."""
    ens = metrics.build_ensemble(asm.units, asm.pocket(cutoff), frame_transforms(asm, cutoff, frame))
    return metrics.canonicalise_symmetric(ens, asm.ref_idx)


# ----------------------------------------------------------------------------------------------
# Step 6: tables and statistics
# ----------------------------------------------------------------------------------------------

def units_table(asm: Assembly, scaffolds: dict[str, str | None], artifacts: set[str]) -> pd.DataFrame:
    """``units.csv``: one row per unit, in ensemble order (row i = row/column i of every N×N matrix).

    Pocket covariates refer to the union pocket at the largest cutoff. ``excipient_in_pocket`` is True when a
    crystallisation additive (artifact list, e.g. glycerol, sulfate, DMSO) touches the site ligand within 4 Å;
    the additives are listed in ``excipients``. ``scaffold`` is empty for acyclic ligands and for ligands
    without a usable SMILES (each then forms its own scaffold class in the noise model).
    """
    pocket = set(asm.pocket(asm.max_cutoff))
    rows = []
    for u in asm.units:
        atoms = u.chain.atoms
        in_pocket = atoms["unp_num"].isin(pocket)
        excipients = _excipients_near(u.entry.st, u.ligand, artifacts)
        rows.append({
            "key": u.key, "pdb_id": u.chain.pdb_id, "chain": u.chain.auth_chain, "comp_id": u.ligand.comp_id,
            "lig_auth_seq": u.ligand.auth_seq, "scaffold": scaffolds.get(u.ligand.comp_id),
            "resolution": u.entry.resolution, "space_group": u.entry.space_group, "method": u.entry.method,
            "is_covalent": u.ligand.is_covalent, "is_nucleotide": u.ligand.is_nucleotide,
            "metal_near_site": ligands.metal_near_site(u.entry.st, u.ligand),
            "excipient_in_pocket": bool(excipients), "excipients": ";".join(excipients),
            "n_mutations": len(u.chain.mutations),
            "pocket_mutations": ";".join(f"{wt}{n}{mt}" for n, wt, mt in u.chain.mutations if n in pocket),
            "construct_start": u.chain.seqres_range[0], "construct_end": u.chain.seqres_range[1],
            "altloc_pocket_residues": int(atoms.loc[in_pocket & atoms["had_altloc"], "unp_num"].nunique()),
            "missing_pocket_residues": len(pocket - u.chain.observed),
            "unp_isoform": u.chain.unp_isoform or "",
        })
    return pd.DataFrame(rows)


def _excipients_near(st: gemmi.Structure, lig: Ligand, artifacts: set[str], cutoff: float = 4.0) -> list[str]:
    """Sorted comp_ids of artifact-list residues with a heavy atom within ``cutoff`` Å of the ligand."""
    tree = cKDTree(lig.coords)
    found = set()
    for chain in st[0]:
        for res in chain:
            if res.name not in artifacts or res.is_water() or res.entity_type == gemmi.EntityType.Polymer:
                continue
            xyz = np.array([a.pos.tolist() for a in res if not a.is_hydrogen()]).reshape(-1, 3)
            if len(xyz) and np.isfinite(tree.query(xyz, k=1, distance_upper_bound=cutoff)[0]).any():
                found.add(res.name)
    return sorted(found)


def scaffolds_for(comp_ids: Sequence[str]) -> dict[str, str | None]:
    """comp_id -> Murcko scaffold via RCSB CCD SMILES. None (logged) when there is no usable SMILES."""
    try:
        smiles = fetch.fetch_ccd_smiles(list(comp_ids))
    except requests.RequestException as exc:
        log.warning("CCD SMILES unavailable (%s); every ligand is its own scaffold class", exc)
        smiles = {}
    out: dict[str, str | None] = {}
    for comp in comp_ids:
        try:
            out[comp] = ligands.murcko_scaffold(smiles[comp]) if comp in smiles else None
        except ValueError as exc:
            log.warning("no scaffold for %s: %s", comp, exc)
            out[comp] = None
    return out


def rarefied(units_df: pd.DataFrame, rmsd_all: np.ndarray, res_pair: np.ndarray, residues: list[int],
             n_sub: int, n_draws: int, seed: int, floor: np.ndarray | None = None,
             global_floor: float | None = None, min_excess: float = rules.MARGIN) -> dict:
    """Max-type statistics at a fixed ensemble size (``subsample.rarefy``), summarised over draws.

    Only the signal side is rarefied: ``n_moved`` in a draw uses ``floor`` (per residue, the full ensemble's
    ``floor_p95``) instead of re-estimating the floor from the draw. Undecidable draws (no signal pairs, or all
    ``moved`` values NA) return NaN rather than 0.0, and ``min_excess`` defaults to ``rules.MARGIN`` (1.0 Å).
    """
    def stat(sub: pd.DataFrame) -> dict[str, float]:
        idx = sub.index.to_numpy()
        pairs = noise.classify_pairs(sub)
        sig = pairs[pairs["pair_type"] == noise.SIGNAL]
        vals = rmsd_all[np.ix_(idx, idx)][sig["i"].to_numpy(int), sig["j"].to_numpy(int)]
        vals = vals[np.isfinite(vals)]
        moved = noise.moved_residues(res_pair[:, idx][:, :, idx], pairs, residues=residues, fixed_floor=floor,
                                     global_floor=global_floor, min_excess=min_excess)
        dec = moved["moved"].notna()
        n_mov = float(moved.loc[dec, "moved"].sum()) if dec.any() else np.nan
        return {"signal_max_rmsd_all": float(vals.max()) if len(vals) else np.nan, "n_moved": n_mov}

    draws = subsample.rarefy(stat, units_df, n_sub=n_sub, n_draws=n_draws, seed=seed)
    out = {"n_sub": int(draws["n_sub"].iloc[0]), "n_draws": len(draws),
           "undersampled": bool(draws["undersampled"].iloc[0])}
    for col in ("signal_max_rmsd_all", "n_moved"):
        v = draws[col].to_numpy(float)
        v = v[np.isfinite(v)]
        out[col] = {"mean": float(v.mean()), "median": float(np.median(v)),
                    "p05": float(np.quantile(v, 0.05)), "p95": float(np.quantile(v, 0.95))} if len(v) else None
    return out


_rarefied = rarefied
"""Old private name, kept for callers that already import it (``scripts/set_comparison.py``)."""


def jsonable(x):
    """Recursively turn numpy scalars and NaN into JSON-friendly values (NaN -> null)."""
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.integer, np.bool_)):
        return x.item()
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else float(x)
    return x


_jsonable = jsonable
"""Old private name, kept for callers that already import it (``scripts/pocket_extras.py``)."""

#: Cutoff as it appears in a file name (``per_residue_core_5.csv``): :func:`inducedfit.rules.cutoff_tag`, the one
#: definition. ``_tag`` is the old private name, which ``scripts/pocket_extras.py`` reaches for.
cutoff_tag = rules.cutoff_tag
_tag = cutoff_tag


def analyse_and_write(asm: Assembly, units_df: pd.DataFrame, out: Path, n_sub: int = 10,
                      n_draws: int = 200, seed: int = 0, global_floor: dict | None = None) -> dict:
    """Compute every metric of the spec and write the output files; returns the ``summary.json`` content.

    ``global_floor`` is the output of :func:`global_floor_from`: where the target has fewer than 3 noise values
    (per residue, or per pocket RMSD subset), its pooled cross-target floor at the same frame and cutoff is used
    and flagged (``floor_source = "global"``).
    """
    pairs = noise.classify_pairs(units_df)
    pairs.to_csv(out / "pairs.csv", index=False)
    for (mode, c), residues in asm.pockets.items():
        (out / f"pocket_{mode}_{cutoff_tag(c)}.json").write_text(json.dumps(
            {"mode": mode, "cutoff": c, "n": len(residues), "residues": residues}, indent=1))
    (out / "core.json").write_text(json.dumps(jsonable({
        "reference_unit": asm.units[asm.ref_idx].key, "core_unp": asm.core.core_unp,
        "n_core": len(asm.core.core_unp), "history": asm.core.history, "n_iter": asm.core.n_iter,
        "converged": asm.core.converged, "mean_deviation": float(np.mean(asm.core.deviation)),
        "max_deviation": float(np.max(asm.core.deviation)),
        "excluded_pocket": asm.pocket(asm.max_cutoff), "deviation": asm.core.deviation,
    }), indent=1))

    per_frame: dict = {}
    for frame in FRAMES:
        per_frame[frame] = {}
        for c in asm.cutoffs:
            ens = ensemble(asm, c, frame)
            stats: dict = {"n_residues": len(ens.residues), "floors": {}, "signal": {}, "signal_to_floor": {},
                           "signal_to_floor_source": {}}
            gf = ((global_floor or {}).get("metrics", {}).get(frame, {}).get(cutoff_tag(c))) or {}
            rmsd = {}
            for subset in SUBSETS:
                rmsd[subset] = metrics.pairwise_rmsd(ens, subset=subset, superpose="none")
                np.save(out / f"pairwise_rmsd_{frame}_{subset}_{cutoff_tag(c)}.npy", rmsd[subset])
                floors = noise.floor_summary(rmsd[subset], pairs)
                stats["floors"][subset] = floors
                stats["signal"][subset] = floors[noise.SIGNAL]
                g_med = gf.get("pocket_median", {}).get(subset)
                stats["signal_to_floor"][subset] = noise.signal_to_floor(rmsd[subset], pairs,
                                                                         global_noise_median=g_med)
                n_noise = len(noise.noise_values(rmsd[subset], pairs))
                stats["signal_to_floor_source"][subset] = ("target" if n_noise >= noise.MIN_NOISE_PAIRS else
                                                           "global" if g_med is not None else "none")
            res_pair = metrics.residue_pair_distance(ens, "all")
            np.save(out / f"residue_pair_{frame}_{cutoff_tag(c)}.npy", res_pair.astype(np.float32))
            g_res = gf.get("residue_p95")
            moved = noise.moved_residues(res_pair, pairs, residues=ens.residues, global_floor=g_res)
            per_res = metrics.per_residue_displacement(ens, "all").merge(moved, on="unp_num")
            per_res.to_csv(out / f"per_residue_{frame}_{cutoff_tag(c)}.csv", index=False)
            stats["n_moved"] = int(moved["moved"].sum())
            stats["n_moved_decidable"] = int(moved["moved"].notna().sum())
            stats["moved_residues"] = moved.loc[moved["moved"].fillna(False).astype(bool), "unp_num"].tolist()
            stats["floor_source_counts"] = moved["floor_source"].value_counts().to_dict()
            stats["global_floor"] = gf or None
            stats["rarefied"] = rarefied(units_df, rmsd["all"], res_pair, ens.residues, n_sub, n_draws, seed,
                                         floor=moved["floor_p95"].to_numpy(float), global_floor=g_res)
            per_frame[frame][cutoff_tag(c)] = stats

    chi_ens = ensemble(asm, asm.max_cutoff, "core")
    chi = metrics.chi1(chi_ens)
    chi.to_csv(out / "chi1.csv")
    metrics.chi1_stats(chi).to_csv(out / "chi1_stats.csv", index=False)

    summary = {
        "unp_acc": asm.unp_acc,
        "n_units": len(asm.units),
        "n_entries": int(units_df["pdb_id"].nunique()),
        "n_ligands": int(units_df["comp_id"].nunique()),
        "n_scaffolds": len({noise.scaffold_class(s, c) for s, c in zip(units_df["scaffold"], units_df["comp_id"])}),
        "pair_counts": pairs["pair_type"].value_counts().reindex(noise.PAIR_TYPES, fill_value=0).to_dict(),
        "reference_unit": asm.units[asm.ref_idx].key,
        "reference_site": f"{asm.ref_site[1].pdb_id}:{asm.ref_site[1].comp_id}:{asm.ref_site[1].auth_chain}"
                          f"{asm.ref_site[1].auth_seq}",
        "n_core": len(asm.core.core_unp),
        "core_mean_deviation": float(np.mean(asm.core.deviation)),
        "cutoffs": list(asm.cutoffs),
        "global_floor_contributors": (global_floor or {}).get("contributors"),
        "metrics": per_frame,
    }
    (out / "summary.json").write_text(json.dumps(jsonable(summary), indent=1))
    return summary


def global_floor_from(result_dirs: Sequence[str | Path], exclude: Sequence[str | Path] = (),
                      q: float = 0.95) -> dict:
    """The global (cross-target) noise floor of the spec, pooled from finished ``results/<name>/`` folders.

    Per protein (``unp_acc``) only the folder with the most pooled noise pairs counts (several folders of one
    protein share structures), and only if it has at least ``noise.MIN_NOISE_PAIRS`` of them. Folders without
    ``residue_pair_*.npy`` (written since the global floor exists) are skipped with a warning. Each protein gets
    equal weight (``noise.pooled_quantile``). Per frame and cutoff the result holds ``residue_p95`` (the
    ``q``-quantile of per-residue all-atom noise displacements, the floor of ``noise.moved_residues``) and
    ``pocket_median[subset]`` (median noise pocket RMSD, the denominator of ``noise.signal_to_floor``).
    """
    skip = {Path(p).resolve() for p in exclude}
    best: dict[str, tuple[int, Path, dict]] = {}
    for d in map(Path, result_dirs):
        if d.resolve() in skip or not (d / "summary.json").is_file():
            continue
        summ = json.loads((d / "summary.json").read_text())
        if not any(d.glob("residue_pair_*.npy")):
            log.warning("global floor: %s has no residue_pair_*.npy (re-run it); skipped", d)
            continue
        n = sum(summ["pair_counts"].get(t, 0) for t in noise.NOISE_TYPES)
        if n >= noise.MIN_NOISE_PAIRS and n > best.get(summ["unp_acc"], (-1,))[0]:
            best[summ["unp_acc"]] = (n, d, summ)
    contributors = [{"dir": str(d), "unp_acc": acc, "n_noise_pairs": n} for acc, (n, d, _) in sorted(best.items())]
    out: dict = {}
    for frame in FRAMES:
        tags = sorted({cutoff_tag(c) for _, _, s in best.values() for c in s["cutoffs"]}, key=float)
        for tag in tags:
            res_vals, pocket_vals = [], {s: [] for s in SUBSETS}
            for _, d, _ in best.values():
                f = d / f"residue_pair_{frame}_{tag}.npy"
                if not f.is_file():
                    continue
                pairs = pd.read_csv(d / "pairs.csv")
                res_vals.append(noise.noise_values(np.load(f), pairs))
                for subset in SUBSETS:
                    pocket_vals[subset].append(noise.noise_values(
                        np.load(d / f"pairwise_rmsd_{frame}_{subset}_{tag}.npy"), pairs))
            out.setdefault(frame, {})[tag] = {
                "residue_p95": noise.pooled_quantile(res_vals, q),
                "pocket_median": {s: noise.pooled_quantile(v, 0.5) for s, v in pocket_vals.items()},
                "n_targets": len(res_vals),
            }
    log.info("global floor from %d proteins: %s", len(contributors),
             ", ".join(f"{c['unp_acc']} ({Path(c['dir']).name}, {c['n_noise_pairs']} pairs)" for c in contributors))
    return {"contributors": contributors, "q": q, "metrics": out}


# ----------------------------------------------------------------------------------------------
# Optional: apo (ligand-free) chains measured against the holo ensemble
# ----------------------------------------------------------------------------------------------

APO_APO = "apo_apo"
APO_HOLO = "apo_holo"
APO_MIN_CORE = 20
"""Fewest core Cα an apo chain must share with the reference unit to be placed in the core frame (the
``CoreTooSmallError`` threshold of ``align.iterative_core``)."""


@dataclass(eq=False)
class ApoUnit:
    """A target chain without a site ligand, analysed only against the holo units (key ``PDB_CHAIN_APO``)."""

    key: str
    chain: ChainAtoms
    entry: Entry


def parse_apo_ids(tokens: Sequence[str]) -> list[tuple[str, str | None]]:
    """``["2GS2", "4ZJV:A"]`` -> ``[("2GS2", None), ("4ZJV", "A")]`` (None = every target chain of the entry)."""
    out = []
    for tok in tokens:
        pdb_id, _, chain = tok.partition(":")
        if len(pdb_id) != 4:
            raise ValueError(f"apo id {tok!r}: expected PDB or PDB:CHAIN")
        out.append((pdb_id.upper(), chain or None))
    return out


def apo_units_from(entries: dict[str, Entry], specs: Sequence[tuple[str, str | None]],
                   dropped: dict[str, str]) -> list[ApoUnit]:
    """Apo units for ``specs`` from loaded entries; unknown entries/chains go to ``dropped`` with the reason."""
    units, seen = [], set()
    for pdb_id, chain in specs:
        e = entries.get(pdb_id)
        if e is None:
            dropped[f"{pdb_id}_{chain or '*'}"] = "apo entry not loaded (see run.log)"
            continue
        chains = [c for c in e.chains if chain is None or c.auth_chain == chain]
        if not chains:
            dropped[f"{pdb_id}_{chain}"] = f"apo chain not a target chain (target chains {[c.auth_chain for c in e.chains]})"
        for c in chains:
            key = f"{pdb_id}_{c.auth_chain}_APO"
            if key not in seen:
                seen.add(key)
                units.append(ApoUnit(key, c, e))
    return units


def apo_transform(asm: Assembly, apo: ApoUnit, cutoff: float, frame: str) -> Transform | None:
    """Rigid transform of an apo chain into the holo frame, or None if it cannot be fitted.

    Core frame: fit on the holo stable core (``asm.core.core_unp``) Cα shared with the reference unit, onto the
    reference's core-frame coordinates; the holo core itself is not recomputed, so holo results are unaffected.
    Pocket frame: fit on the union-pocket Cα shared with the reference (as ``align.pocket_align`` does).
    """
    from inducedfit.align import _ca_table, kabsch
    ref = asm.units[asm.ref_idx]
    ref_tab, tab = _ca_table(ref), _ca_table(apo)
    cols = ["x", "y", "z"]
    if frame == "core":
        shared = sorted(set(asm.core.core_unp) & set(ref_tab.index) & set(tab.index))
        if len(shared) < APO_MIN_CORE:
            return None
        target = apply(ref_tab.loc[shared, cols].to_numpy(float), *asm.core.transforms[ref.key])
    elif frame == "pocket":
        shared = sorted(set(asm.pocket(cutoff)) & set(ref_tab.index) & set(tab.index))
        if len(shared) < 3:
            return None
        target = ref_tab.loc[shared, cols].to_numpy(float)
    else:
        raise ValueError(f"unknown frame {frame!r}")
    R, t, _ = kabsch(tab.loc[shared, cols].to_numpy(float), target)
    return R, t


def apo_pairs_table(holo_units_df: pd.DataFrame, apo_keys: Sequence[str]) -> pd.DataFrame:
    """Every pair of the combined ensemble (holo units first, in ``units.csv`` order, then apo units).

    Holo-holo pairs keep the pipeline's four pair types; pairs with an apo unit are ``apo_apo`` or ``apo_holo``.
    """
    holo = noise.classify_pairs(holo_units_df)
    n_h = len(holo_units_df)
    keys = list(holo_units_df["key"]) + list(apo_keys)
    i, j = np.triu_indices(len(keys), k=1)
    sel = j >= n_h
    extra = pd.DataFrame({"i": i[sel], "j": j[sel]})
    extra["key_i"] = [keys[k] for k in extra["i"]]
    extra["key_j"] = [keys[k] for k in extra["j"]]
    extra["pair_type"] = np.where(extra["i"] >= n_h, APO_APO, APO_HOLO)
    return pd.concat([holo, extra], ignore_index=True).sort_values(["i", "j"], ignore_index=True)


def _site_occupants(apo: ApoUnit, pocket: Sequence[int], cutoff: float = 4.0) -> list[str]:
    """Non-water, non-polymer residues (any size, ions included) within ``cutoff`` Å of the chain's pocket atoms."""
    atoms = apo.chain.atoms
    xyz = atoms.loc[atoms["unp_num"].isin(set(pocket)), ["x", "y", "z"]].to_numpy(float)
    if not len(xyz):
        return []
    tree = cKDTree(xyz)
    found = set()
    for ch in apo.entry.st[0]:
        for res in ch:
            if res.is_water() or res.entity_type == gemmi.EntityType.Polymer:
                continue
            pts = np.array([a.pos.tolist() for a in res if not a.is_hydrogen()]).reshape(-1, 3)
            if len(pts) and np.isfinite(tree.query(pts, k=1, distance_upper_bound=cutoff)[0]).any():
                found.add(res.name)
    return sorted(found)


def apo_analysis(asm: Assembly, apo_units: Sequence[ApoUnit], holo_units_df: pd.DataFrame, out: Path,
                 dropped: dict[str, str] | None = None) -> dict:
    """Measure apo chains against the holo ensemble and write the ``apo_*`` files; returns ``apo_summary.json``.

    The pocket is the holo union pocket (apo chains add no residues); the frames are the holo frames. Combined
    ensemble = holo units (``units.csv`` order) then apo units. Holo-holo values in the ``apo_*`` arrays can differ
    from the holo files only through symmetric-atom canonicalisation anchors; the holo files are untouched.
    """
    dropped = dict(dropped or {})
    fitted = []
    for a in apo_units:
        if apo_transform(asm, a, asm.max_cutoff, "core") is None:
            dropped[a.key] = f"fewer than {APO_MIN_CORE} holo core Cα shared with the reference unit"
            log.info("DROP apo %s: %s", a.key, dropped[a.key])
        else:
            fitted.append(a)
    apo_units = fitted
    pocket_max = asm.pocket(asm.max_cutoff)
    rows = []
    for a in apo_units:
        occ = _site_occupants(a, pocket_max)
        rows.append({"key": a.key, "pdb_id": a.chain.pdb_id, "chain": a.chain.auth_chain,
                     "resolution": a.entry.resolution, "space_group": a.entry.space_group, "method": a.entry.method,
                     "missing_pocket_residues": len(set(pocket_max) - a.chain.observed),
                     "n_mutations": len(a.chain.mutations),
                     "pocket_mutations": ";".join(f"{wt}{n}{mt}" for n, wt, mt in a.chain.mutations
                                                  if n in set(pocket_max)),
                     "site_occupant": bool(occ), "site_occupants": ";".join(occ),
                     "construct_start": a.chain.seqres_range[0], "construct_end": a.chain.seqres_range[1]})
    apo_df = pd.DataFrame(rows, columns=["key", "pdb_id", "chain", "resolution", "space_group", "method",
                                         "missing_pocket_residues", "n_mutations", "pocket_mutations",
                                         "site_occupant", "site_occupants", "construct_start", "construct_end"])
    apo_df.to_csv(out / "apo_units.csv", index=False)
    pairs = apo_pairs_table(holo_units_df, [a.key for a in apo_units])
    pairs.to_csv(out / "apo_pairs.csv", index=False)
    n_h = len(asm.units)
    holo_pairs = pairs[(pairs["i"] < n_h) & (pairs["j"] < n_h)]
    types = list(noise.PAIR_TYPES) + [APO_APO, APO_HOLO]

    def dist(vals, typ):
        sel = pairs[pairs["pair_type"] == typ]
        v = np.asarray(vals)[..., sel["i"].to_numpy(int), sel["j"].to_numpy(int)]
        return v

    per_frame: dict = {}
    for frame in FRAMES:
        per_frame[frame] = {}
        for c in asm.cutoffs:
            T = dict(frame_transforms(asm, c, frame))
            for a in apo_units:
                t = apo_transform(asm, a, c, frame)
                if t is None:
                    log.info("apo %s: not fittable in the %s frame at %g Å (NaN)", a.key, frame, c)
                    t = (np.full((3, 3), np.nan), np.full(3, np.nan))
                T[a.key] = t
            ens = metrics.build_ensemble(list(asm.units) + list(apo_units), asm.pocket(c), T)
            ens = metrics.canonicalise_symmetric(ens, asm.ref_idx)
            stats: dict = {"pair_stats": {}}
            for subset in SUBSETS:
                M = metrics.pairwise_rmsd(ens, subset=subset, superpose="none")
                np.save(out / f"apo_pairwise_rmsd_{frame}_{subset}_{cutoff_tag(c)}.npy", M)
                stats["pair_stats"][subset] = {t_: noise._summary(dist(M, t_)) for t_ in types}
                stats["pair_stats"][subset][noise.NOISE_POOLED] = noise._summary(
                    np.concatenate([dist(M, t_) for t_ in noise.NOISE_TYPES]))
            res_pair = metrics.residue_pair_distance(ens, "all")
            np.save(out / f"apo_residue_pair_{frame}_{cutoff_tag(c)}.npy", res_pair.astype(np.float32))
            holo_rp = res_pair[:, :n_h][:, :, :n_h]
            moved = noise.moved_residues(holo_rp, holo_pairs.reset_index(drop=True), residues=ens.residues)
            ah, aa = dist(res_pair, APO_HOLO), dist(res_pair, APO_APO)

            def q(v, p):
                v = v[np.isfinite(v)]
                return float(np.quantile(v, p)) if len(v) else np.nan
            apo_rows = np.arange(n_h, n_h + len(apo_units))
            obs = np.isfinite(ens.X[apo_rows]).any(axis=2) if len(apo_rows) else np.zeros((0, len(ens.atom_ids)), bool)
            res_of_atom = np.array([r for r, _ in ens.atom_ids])
            per = pd.DataFrame({
                "unp_num": ens.residues,
                "resname": [ens.resnames[r] for r in ens.residues],
                "apo_n_obs": [int(obs[:, res_of_atom == r].any(axis=1).sum()) for r in ens.residues],
                "apo_holo_n": [int(np.isfinite(ah[k]).sum()) for k in range(len(ens.residues))],
                "apo_holo_median": [q(ah[k], 0.5) for k in range(len(ens.residues))],
                "apo_holo_p90": [q(ah[k], 0.9) for k in range(len(ens.residues))],
                "apo_apo_n": [int(np.isfinite(aa[k]).sum()) for k in range(len(ens.residues))],
                "apo_apo_median": [q(aa[k], 0.5) for k in range(len(ens.residues))],
                "apo_apo_max": [float(np.nanmax(aa[k])) if np.isfinite(aa[k]).any() else np.nan
                                for k in range(len(ens.residues))],
            })
            per = per.merge(moved[["unp_num", "n_noise", "floor_p95", "signal_median", "signal_p90", "excess",
                                   "moved"]].rename(columns={"signal_median": "holo_signal_median",
                                                             "signal_p90": "holo_signal_p90",
                                                             "excess": "holo_excess", "moved": "holo_moved"}),
                            on="unp_num")
            per["apo_holo_excess"] = per["apo_holo_p90"] - per["floor_p95"]
            per.to_csv(out / f"apo_per_residue_{frame}_{cutoff_tag(c)}.csv", index=False)
            per_frame[frame][cutoff_tag(c)] = stats

    summary = {
        "n_holo_units": n_h, "n_apo_units": len(apo_units), "apo_units": [a.key for a in apo_units],
        "apo_dropped": dropped, "reference_unit": asm.units[asm.ref_idx].key,
        "pair_counts": pairs["pair_type"].value_counts().reindex(types, fill_value=0).to_dict(),
        "cutoffs": list(asm.cutoffs), "metrics": per_frame,
    }
    (out / "apo_summary.json").write_text(json.dumps(jsonable(summary), indent=1))
    log.info("apo: %d apo chains vs %d holo units (dropped: %s)", len(apo_units), n_h, dropped or "none")
    return summary


# ----------------------------------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------------------------------

def run_target(name: str, unp_acc: str, pdb_ids: Sequence[str] | None = None, *,
               ref_ligand: tuple[str, str] | None = None, ref_mol2: str | Path | None = None,
               cutoffs: Sequence[float] = (4.0, 5.0, 6.0), site_overlap: float = 2.0,
               n_sub: int = 10, n_draws: int = 200, seed: int = 0,
               out_root: str | Path = "results", cache_dir: str | Path = "data/raw",
               global_floor_dirs: Sequence[str | Path] | None = None,
               apo_pdb_ids: Sequence[str] | None = None) -> dict:
    """Run the whole pipeline for one target and write ``<out_root>/<name>/``; returns the summary.

    ``pdb_ids=None`` searches RCSB for every X-ray entry of ``unp_acc`` with a non-polymer entity. The entry of
    ``ref_ligand`` / ``ref_mol2`` is added to the analysed entries if missing (the site is defined in it).
    Every log record of the run, down to DEBUG (e.g. each rejected ligand), also goes to ``run.log``.
    ``global_floor_dirs`` are finished result folders pooled by :func:`global_floor_from` (this run's own
    folder excluded) into the fallback floor for residues and subsets with fewer than 3 noise values.
    ``apo_pdb_ids`` (opt-in, ``PDB`` or ``PDB:CHAIN``): after the holo analysis, which is unchanged, these
    ligand-free chains are placed in the holo frames and measured on the holo union pocket (:func:`apo_analysis`,
    files ``apo_*``). Apo entries never enter the holo assembly.
    """
    out = Path(out_root) / name
    out.mkdir(parents=True, exist_ok=True)
    pkg_log = logging.getLogger("inducedfit")
    handler = logging.FileHandler(out / "run.log", mode="w")
    handler.setLevel(logging.DEBUG)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    old_level = pkg_log.level
    pkg_log.addHandler(handler)
    pkg_log.setLevel(logging.DEBUG)
    try:
        log.info("run %s: %s, cutoffs %s, ref_ligand=%s, ref_mol2=%s", name, unp_acc, list(cutoffs),
                 ref_ligand, ref_mol2)
        ids = sorted({p.upper() for p in pdb_ids}) if pdb_ids else fetch.search_pdb_by_uniprot(unp_acc)
        if ref_ligand and ref_ligand[0] not in ids:
            ids.append(ref_ligand[0])
        if ref_mol2:
            mol2_id = read_mol2_heavy(ref_mol2)[0]
            if mol2_id not in ids:
                ids.append(mol2_id)
        meta = fetch.fetch_entry_metadata(ids).set_index("pdb_id")
        artifacts = ligands.load_artifact_set()
        entries = []
        for pid in ids:
            method = meta.at[pid, "method"] if pid in meta.index else np.nan
            if isinstance(method, str) and "X-RAY" not in method.upper():
                log.info("DROP entry %s: method %s (X-ray only)", pid, method)
                continue
            try:
                path = fetch.download_updated_cif(pid, cache_dir)
                entry = load_entry(path, pid, unp_acc, meta.loc[pid].to_dict() if pid in meta.index else None,
                                   artifacts)
            except (requests.RequestException, ValueError, RuntimeError) as exc:
                log.warning("DROP entry %s: %s", pid, exc)
                continue
            if entry is not None:
                entries.append(entry)
        log.info("%d of %d entries loaded", len(entries), len(ids))

        asm = assemble(entries, unp_acc, cutoffs, ref_ligand, ref_mol2, site_overlap)
        scaffolds = scaffolds_for(sorted({u.ligand.comp_id for u in asm.units}))
        units_df = units_table(asm, scaffolds, artifacts)
        units_df.to_csv(out / "units.csv", index=False)
        gfloor = global_floor_from(global_floor_dirs, exclude=[out]) if global_floor_dirs else None
        summary = analyse_and_write(asm, units_df, out, n_sub=n_sub, n_draws=n_draws, seed=seed,
                                    global_floor=gfloor)
        log.info("done: %d units, %d scaffolds -> %s", summary["n_units"], summary["n_scaffolds"], out)
        if apo_pdb_ids:
            specs = parse_apo_ids(apo_pdb_ids)
            apo_ids = sorted({p for p, _ in specs})
            apo_meta = fetch.fetch_entry_metadata(apo_ids).set_index("pdb_id")
            apo_entries: dict[str, Entry] = {}
            for pid in apo_ids:
                method = apo_meta.at[pid, "method"] if pid in apo_meta.index else np.nan
                if isinstance(method, str) and "X-RAY" not in method.upper():
                    log.info("DROP apo entry %s: method %s (X-ray only)", pid, method)
                    continue
                try:
                    path = fetch.download_updated_cif(pid, cache_dir)
                    e = load_entry(path, pid, unp_acc,
                                   apo_meta.loc[pid].to_dict() if pid in apo_meta.index else None, artifacts)
                except (requests.RequestException, ValueError, RuntimeError) as exc:
                    log.warning("DROP apo entry %s: %s", pid, exc)
                    continue
                if e is not None:
                    apo_entries[pid] = e
            apo_dropped: dict[str, str] = {}
            apo = apo_units_from(apo_entries, specs, apo_dropped)
            for key, reason in sorted(apo_dropped.items()):
                log.info("DROP apo %s: %s", key, reason)
            apo_analysis(asm, apo, units_df, out, apo_dropped)
        return summary
    finally:
        pkg_log.removeHandler(handler)
        pkg_log.setLevel(old_level)
        handler.close()
