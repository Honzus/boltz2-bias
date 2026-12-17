"""One reader for a finished Stage 1 run folder, shared by every later stage.

Stage 1 wrote one folder per run and every stage since reads it (Stage 2 labels, inputs, baselines and figures;
Stage 3 co-folding next). This module is the only place that knows the layout, so no caller has to re-derive a
file name, a dtype or an NA rule:

    command.txt                               the ``run_target.py`` command line (and the UniProt accession)
    units.csv                                 the ensemble, one row per unit            (:func:`read_units`)
    pairs.csv                                 every unordered pair of units, with its pair type (:func:`read_pairs`)
    summary.json                              run metadata, reference unit and site, per-frame statistics
    core.json                                 reference unit, stable core, excluded pocket     (:func:`load_core`)
    pocket_{union,intersection}_{4,5,6}.json  pocket residues per cutoff                (:func:`load_pocket`)
    per_residue_{core,pocket}_{4,5,6}.csv     per-residue displacement and Stage 1 labels (:func:`per_residue`)
    residue_pair_{core,pocket}_{4,5,6}.npy    (R, N, N) per-residue distances, float32 (:func:`residue_pair`)
    pairwise_rmsd_<frame>_<subset>_<c>.npy    (N, N) pocket RMSD per atom subset       (:func:`pairwise_rmsd`)
    chi1.csv, chi1_stats.csv, run.log         side tables and the run log
    volume.csv, contacts*.csv, disorder_<c>.csv    post-hoc extras (``scripts/pocket_extras.py``)

:func:`load_run` (re-exported from :mod:`inducedfit.stage2_labels`, which the frozen Stage 2 label code imports)
loads the whole folder at one cutoff; the single-file readers are for callers that need one table.

Nothing here knows where a run folder lives: the caller resolves the folder and the mmCIF cache (see
:mod:`inducedfit.config`) and passes them in. :func:`load_unit` rebuilds the :class:`inducedfit.pipeline.Unit`
behind a row of ``units.csv`` from that cache, so a new stage can work on the very structures Stage 1 measured.

:class:`Result`, :func:`views`, :func:`masks` and :func:`sf_block` are the crystal-form S/F statistics of
``scripts/expansion_compare.py``, ported with the same arithmetic and the same constants, so scripts can import
them from the package instead of inserting ``scripts/`` into ``sys.path``.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from inducedfit import fetch, floors, noise, pipeline, rules, stage2_labels, unitpdb

UNITS = "units.csv"
PAIRS = "pairs.csv"
FRAMES = pipeline.FRAMES
MODES = pipeline.POCKET_MODES
SUBSETS = pipeline.SUBSETS
CUTOFF = stage2_labels.CUTOFF
UNIPROT_ARG = re.compile(r"--uniprot\s+(\S+)")

# Constants of the ported expansion statistics (``scripts/expansion_compare.py``); they fix the numbers in
# results/tables/exp_crystal_form.csv and the same-form columns of the verdict tables, so they do not change.
# They are the Stage 1 values of :mod:`inducedfit.rules`, named here so a reader of a statistic sees them, and
# taken from there so that there is one definition: SEED is rules.STAGE1_SEED (0), *not* the Stage 2 rules.SEED.
N_BOOT = rules.N_BOOT
SEED = rules.STAGE1_SEED
MAX_RES = rules.MAX_RES
MARGINS = (0.5, 1.0)

# Re-exported unchanged, so that one import serves a caller and there is still only one implementation.
Run = stage2_labels.Run
load_run = stage2_labels.load_run
check_pairs = stage2_labels.check_pairs
reference_entry = stage2_labels.reference_entry

# Cutoff as it appears in a file name: ``5`` for 5.0 (``pocket_union_5.json``, ``per_residue_core_5.csv``).
tag = rules.cutoff_tag


# ----------------------------------------------------------------------------------------------- tables
def read_units(folder: str | Path, name: str = UNITS) -> pd.DataFrame:
    """``units.csv`` of a run folder, with the one dtype/NA policy of :func:`stage2_labels.read_units`: IDs as
    strings, and only an empty field missing.

    pandas' own defaults corrupt this table: ``pdb_id`` 1E10 becomes the float 1e10, ``comp_id`` 892 becomes the
    integer 892, and the ligand NA (sodium), a chain named NA or an excipient NA all become NaN. A NaN
    ``comp_id`` then makes :func:`noise.classify_pairs` call two units of the same ligand -- a noise pair -- a
    signal pair, because NaN != NaN. Some readers were robust and some were not
    (``scripts/expansion_compare.py`` read it bare, which is how EXP_MAPK1's excipient NA was lost), hence this
    one reader; `name` also serves ``apo_units.csv``.
    """
    return stage2_labels.read_units(Path(folder) / name)


def read_pairs(folder: str | Path, name: str = PAIRS) -> pd.DataFrame:
    """``pairs.csv``: ``i, j`` (row positions in ``units.csv``) and ``key_i, key_j, pair_type`` as strings.

    The same call :func:`load_run` makes. Unit keys hold underscores and pair types letters, so unlike
    ``units.csv`` no cell here can be mistaken for a number or for a missing value.
    """
    return pd.read_csv(Path(folder) / name, dtype={"key_i": str, "key_j": str, "pair_type": str})


def per_residue(folder: str | Path, frame: str = "core", cutoff: float = CUTOFF) -> pd.DataFrame:
    """``per_residue_<frame>_<cutoff>.csv``: one row per pocket residue, as :func:`load_run` reads it."""
    return pd.read_csv(Path(folder) / f"per_residue_{frame}_{tag(cutoff)}.csv", dtype={"resname": str})


def residue_pair(folder: str | Path, frame: str = "core", cutoff: float = CUTOFF) -> np.ndarray:
    """``residue_pair_<frame>_<cutoff>.npy`` as float64: (R, N, N) per-residue distances, residues in the order
    of :func:`per_residue`. The file holds float32 (Stage 1 computed in float64 and stored float32), so anything
    recomputed from it reproduces the ``per_residue`` CSV only up to that storage precision."""
    return np.load(Path(folder) / f"residue_pair_{frame}_{tag(cutoff)}.npy").astype(float)


def pairwise_rmsd(folder: str | Path, frame: str = "core", subset: str = "all",
                  cutoff: float = CUTOFF) -> np.ndarray:
    """``pairwise_rmsd_<frame>_<subset>_<cutoff>.npy``: the (N, N) pocket RMSD of `subset` in :data:`SUBSETS`."""
    if subset not in SUBSETS:
        raise ValueError(f"subset must be one of {SUBSETS}")
    return np.load(Path(folder) / f"pairwise_rmsd_{frame}_{subset}_{tag(cutoff)}.npy")


def load_summary(folder: str | Path) -> dict:
    """``summary.json``: ``unp_acc``, unit/entry/ligand counts, ``reference_unit``, ``reference_site``, ``n_core``,
    ``cutoffs`` and ``metrics[frame][cutoff]`` (floors, signal, S/F, moved counts, rarefaction, global floor)."""
    return json.loads((Path(folder) / "summary.json").read_text())


def load_core(folder: str | Path) -> dict:
    """``core.json``: ``reference_unit`` (the frame), ``core_unp`` (the stable core the units were fitted on),
    ``excluded_pocket`` (the largest-cutoff pocket, kept out of the core) and the iteration record
    (``n_core, n_iter, converged, history, mean_deviation, max_deviation, deviation``)."""
    return json.loads((Path(folder) / "core.json").read_text())


def load_pocket(folder: str | Path, cutoff: float = CUTOFF, mode: str = "union") -> list[int]:
    """UniProt residue numbers of ``pocket_<mode>_<cutoff>.json`` (its ``residues``), sorted as Stage 1 wrote them.

    `mode` is "union" (any unit's ligand touches the residue; the pre-registered pocket) or "intersection".
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    doc = json.loads((Path(folder) / f"pocket_{mode}_{tag(cutoff)}.json").read_text())
    return [int(r) for r in doc["residues"]]


def unp_acc(folder: str | Path) -> str:
    """UniProt accession of the run: ``summary.json`` ``unp_acc``, else the ``--uniprot`` of ``command.txt``.

    Merges ``scripts/stage2_inputs.py`` ``unp_acc_of``; the fallback keeps the oldest runs readable, which were
    written before ``summary.json`` carried the accession.
    """
    folder = Path(folder)
    summary = folder / "summary.json"
    if summary.is_file():
        acc = load_summary(folder).get("unp_acc")
        if acc:
            return str(acc)
    hit = UNIPROT_ARG.search((folder / "command.txt").read_text())
    if not hit:
        raise ValueError(f"{folder}: no UniProt accession in summary.json or command.txt")
    return hit.group(1)


# ----------------------------------------------------------------------------------------------- the reference
def reference_unit(folder: str | Path) -> str:
    """Key of the unit everything is superposed onto, whose structure also defines the pocket.

    ``summary.json`` and ``core.json`` both name it (``pipeline.analyse_and_write`` writes both from the same
    unit); they are cross-checked here, which is why callers need only one of the two. This merges
    ``scripts/stage2_inputs.py`` ``reference_of`` and ``scripts/stage2_mapping_gate.py`` ``reference_chain``,
    which each read a different one of the two files.
    """
    folder = Path(folder)
    ref = str(load_summary(folder)["reference_unit"])
    core = folder / "core.json"
    if core.is_file():
        in_core = str(load_core(folder)["reference_unit"])
        if in_core != ref:
            raise ValueError(f"{folder}: summary.json reference_unit {ref!r} != core.json {in_core!r}")
    return ref


def reference_site(folder: str | Path) -> str:
    """``summary.json`` ``reference_site``: the ligand instance that fixed the site, ``PDB:COMP:<chain><auth_seq>``
    (e.g. ``3PYY:STI:A3``). It is a ligand copy of any entry, *not* a unit key, and usually not in the reference
    unit's entry: the site was chosen before the frame was (``pipeline.reference_site``)."""
    return str(load_summary(folder)["reference_site"])


def reference_row(folder: str | Path, units: pd.DataFrame | None = None) -> pd.Series:
    """The ``units.csv`` row of :func:`reference_unit` (``scripts/stage2_inputs.py`` ``reference_of``)."""
    units = read_units(folder) if units is None else units
    return unit_row(units, reference_unit(folder), folder)


def reference_chain(folder: str | Path) -> tuple[str, str]:
    """``(pdb_id, auth_chain)`` of the reference unit, PDB ID upper-cased
    (``scripts/stage2_mapping_gate.py`` ``reference_chain``)."""
    row = reference_row(folder)
    return str(row["pdb_id"]).upper(), str(row["chain"])


# ----------------------------------------------------------------------------------------------- unit keys
def parse_unit_key(key: str) -> tuple[str, str, str, int]:
    """'5HU9_A_66K_601' -> ('5HU9', 'A', '66K', 601): PDB id, protein auth chain, ligand comp id, ligand auth seq.

    The behaviour of :func:`inducedfit.stage2_baselines.parse_unit_key`: exactly four underscore-separated
    fields, nothing case-folded, and only the last field converted. A comp id may hold digits (``892``) or be
    longer than three characters (``A1JED``), and a chain may be ``BBB``; a comp id holding an underscore has no
    unambiguous key and raises ``ValueError``, as does any key that is not four fields or whose last is not an int.
    """
    parts = key.split("_")
    if len(parts) != 4:
        raise ValueError(f"unit key {key!r} is not PDB_CHAIN_COMP_SEQ")
    return parts[0], parts[1], parts[2], int(parts[3])


def unit_key(pdb_id: str, chain: str, comp_id: str, auth_seq: int) -> str:
    """The inverse of :func:`parse_unit_key`, from fields of ``units.csv`` (``pipeline.unit_key`` from objects)."""
    return f"{pdb_id}_{chain}_{comp_id}_{auth_seq}"


def unit_row(units: pd.DataFrame, key: str, folder: str | Path = "") -> pd.Series:
    """The one row of `units` with this ``key`` (``ValueError`` if it is absent or repeated)."""
    hit = units.loc[units["key"].astype(str) == str(key)]
    if len(hit) != 1:
        raise ValueError(f"unit key {key!r} found {len(hit)} times in {Path(folder) / UNITS}")
    return hit.iloc[0]


# ----------------------------------------------------------------------------------------------- structures
def load_entry(folder: str | Path, pdb_id: str, cache_dir: str | Path, *, download: bool = True) -> pipeline.Entry:
    """One PDB entry of a run, reloaded from the mmCIF cache exactly as Stage 1 loaded it.

    ``pipeline.load_entry`` (``structure.load_structure`` + ``extract_chains``, the pipeline altloc policy) on
    ``<cache_dir>/<pdb>_updated.cif.gz``. With ``download=True`` a cache miss is fetched from PDBe
    (``fetch.download_updated_cif``, which reuses an existing file without any network access); with
    ``download=False`` only the cached file is accepted, as the Cα reload of ``scripts/stage2_label_ca.py`` does
    on compute nodes. Several units of one entry should share one call (``scripts/pocket_extras.py`` loads per
    entry): pass the result to :func:`load_unit` as `entry`.
    """
    acc = unp_acc(folder)
    path = (fetch.download_updated_cif(pdb_id, cache_dir) if download
            else Path(cache_dir) / f"{str(pdb_id).lower()}_updated.cif.gz")
    entry = pipeline.load_entry(path, pdb_id, acc)
    if entry is None:
        raise RuntimeError(f"{pdb_id}: no chain maps to {acc}")
    return entry


def load_unit(folder: str | Path, key: str, cache_dir: str | Path, *, units: pd.DataFrame | None = None,
              entry: pipeline.Entry | None = None, with_ligand: bool = True, keep_entry: bool = True,
              download: bool = True) -> pipeline.Unit:
    """Rebuild the :class:`pipeline.Unit` of one ``units.csv`` row: its chain, its site ligand and its entry.

    The chain is the one whose ``auth_chain`` is the row's ``chain``; the ligand is located by
    ``unitpdb.find_site_ligand`` from ``comp_id`` and ``lig_auth_seq`` among the entry's candidates, preferring
    the copy that touches this chain (what ``pipeline`` did when it named the unit). This reproduces
    ``scripts/stage1_gallery.py`` ``load_unit``; it is the union of the four script copies, whose four
    differences are resolved as follows:

    * where the file comes from: `download` (above). ``scripts/stage1_gallery.py`` downloads a cache miss,
      ``scripts/stage2_label_ca.py`` reads the cached path only.
    * whether the site ligand is reloaded: `with_ligand`. The Cα reload sets it aside (``Unit.ligand = None``),
      since no frame or Cα distance uses it; the gallery and ``scripts/pocket_extras.py`` need it.
    * whether the ``Entry`` (a gemmi structure) stays on the unit: `keep_entry`. The Cα reload drops it so that
      units cross a process boundary cheaply; ``unitpdb.ligand_elements`` needs it, so extras keep it.
    * how a missing chain or ligand is reported: ``StopIteration`` in the gallery, ``RuntimeError`` in the Cα
      reload, a per-unit status string in ``scripts/pocket_extras.py`` (which never raises). This raises
      ``RuntimeError``; a caller that wants a status column catches it.

    No superposition happens here, and none of the fits in the scripts is touched: in particular
    ``scripts/check_memory_residues.py`` ``residue_displacement`` keeps running its own iterative Cα fit (4
    rounds, keeping residues whose deviation is below ``max(2.0, median)``) instead of ``align.iterative_core``,
    so its published numbers stand.
    """
    units = read_units(folder) if units is None else units
    row = unit_row(units, key, folder)
    pdb_id = str(row["pdb_id"])
    if entry is None:
        entry = load_entry(folder, pdb_id, cache_dir, download=download)
    chain = next((c for c in entry.chains if c.auth_chain == str(row["chain"])), None)
    if chain is None:
        raise RuntimeError(f"{key}: chain {row['chain']!r} not extracted from {pdb_id}")
    ligand = None
    if with_ligand:
        ligand = unitpdb.find_site_ligand(entry.ligands, str(row["chain"]), str(row["comp_id"]),
                                          int(row["lig_auth_seq"]), chain.atoms[["x", "y", "z"]].to_numpy())
        if ligand is None:
            raise RuntimeError(f"{key}: site ligand not found")
    return pipeline.Unit(key, chain, ligand, entry if keep_entry else None)


# ----------------------------------------------------------------------------------------------- expansion S/F
class Result:
    """One run folder at one frame and cutoff, as the crystal-form analysis reads it, optionally restricted to a
    subset of units (:meth:`subset`). Default setting: core frame, 5 Å union pocket, all-atom pocket RMSD.

    ``M`` is the (N, N) pocket RMSD, ``RP`` the (R, N, N) per-residue distances, ``residues`` their UniProt
    numbers and ``v`` the pocket RMSD of every row of ``pairs``. A subset keeps the full ``residues`` and
    ``summary`` but has no ``per_res`` (the stored per-residue table belongs to the full ensemble) and
    ``is_full = False``, which is how callers know to recompute instead of reading Stage 1's own numbers.
    """

    def __init__(self, folder: str | Path, cutoff: float = CUTOFF, frame: str = "core"):
        self.folder = Path(folder)
        self.cutoff, self.frame = cutoff, frame
        self.units = read_units(self.folder)
        self.pairs = read_pairs(self.folder)
        self.M = pairwise_rmsd(self.folder, frame, "all", cutoff)
        self.RP = residue_pair(self.folder, frame, cutoff)
        self.per_res = per_residue(self.folder, frame, cutoff)
        self.residues = self.per_res["unp_num"].astype(int).tolist()
        self.summary = load_summary(self.folder)
        self.is_full = True

    def subset(self, idx: np.ndarray) -> "Result":
        r = object.__new__(Result)
        r.folder, r.cutoff, r.frame = self.folder, self.cutoff, self.frame
        r.per_res, r.residues, r.summary = None, self.residues, self.summary
        r.units, r.pairs, r.M, r.RP = floors.subset_units(idx, self.units, self.M, self.RP)
        r.is_full = False
        return r

    @property
    def v(self) -> np.ndarray:
        return self.M[self.pairs["i"].to_numpy(int), self.pairs["j"].to_numpy(int)]


def views(res: Result, max_res: float = MAX_RES) -> dict[str, Result]:
    """The two analysis views: every unit, and the units of resolution <= `max_res` Å (unknown resolution out)."""
    hi = np.flatnonzero(res.units["resolution"].to_numpy(float) <= max_res)
    return {"all": res, f"res_le_{max_res:g}": res.subset(hi)}


def masks(res: Result) -> dict[str, np.ndarray]:
    """Boolean pair masks over ``res.pairs``, plus ``comp`` (:func:`floors.pair_components`, one label per pair).

    The noise floor is split by crystal form: ``noise_same_entry`` (chain copies of one crystal),
    ``noise_same_ligand_same_sg``, ``noise_same_ligand_cross_sg`` (the cross-crystal-form floor) and
    ``noise_same_sg`` (the first two together), against ``noise_pooled`` (the pipeline's floor). Signal pairs are
    split the same way: ``signal_all``, ``signal_same_sg``, ``signal_cross_sg`` (pairs whose space group is
    unknown on either side are in neither).
    """
    comp = floors.pair_components(res.units, res.pairs).to_numpy(object)
    same_sg = floors.same_space_group(res.units, res.pairs)
    known = same_sg.notna().to_numpy()
    ss = same_sg.fillna(False).to_numpy(bool)
    t = res.pairs["pair_type"].to_numpy(object)
    sig = t == noise.SIGNAL
    return {
        "noise_pooled": np.isin(t, noise.NOISE_TYPES),
        "noise_same_entry": comp == floors.C_SAME_ENTRY,
        "noise_same_ligand_same_sg": comp == floors.C_SAME_LIGAND_SAME_SG,
        "noise_same_ligand_cross_sg": comp == floors.C_SAME_LIGAND_CROSS_SG,
        "noise_same_sg": (comp == floors.C_SAME_ENTRY) | (comp == floors.C_SAME_LIGAND_SAME_SG),
        "signal_all": sig,
        "signal_same_sg": sig & known & ss,
        "signal_cross_sg": sig & known & ~ss,
        "comp": comp,
    }


def sf_block(res: Result, noise_mask, signal_mask, *, use_pipeline_moved: bool = False) -> dict:
    """S/F of one floor against one signal subset, with its entry-cluster bootstrap and its moved counts.

    :func:`floors.entry_bootstrap_sf` on the two masks (``N_BOOT`` draws, ``SEED``), plus ``n_moved_0p5`` and
    ``n_moved_1``: residues whose excess (signal p90 - floor p95) reaches each of :data:`MARGINS`. The counts come
    from :func:`floors.moved_counts` on the same masks, or, with ``use_pipeline_moved``, from the stored
    ``per_residue`` excess, which is what Stage 1 published (it includes the global-floor fallback the baseline
    runs used); only a full ensemble has that table.
    """
    out = floors.entry_bootstrap_sf(res.units["pdb_id"].to_numpy(object), res.pairs["i"].to_numpy(int),
                                    res.pairs["j"].to_numpy(int), res.v, noise_mask, signal_mask,
                                    n_boot=N_BOOT, seed=SEED)
    if use_pipeline_moved:
        ex = res.per_res["excess"].to_numpy(float)
        counts = {m: int((ex[np.isfinite(ex)] >= m).sum()) for m in MARGINS}
    else:
        _, counts = floors.moved_counts(res.RP, res.pairs, res.residues, noise_mask=noise_mask,
                                        signal_mask=signal_mask, margins=MARGINS)
    out.update({f"n_moved_{m:g}".replace(".", "p"): counts[m] for m in MARGINS})
    out["n_pocket"] = len(res.residues)
    return out
