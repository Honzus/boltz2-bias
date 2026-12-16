"""Stage 2 per-residue labels, recomputed from a finished Stage 1 ``results/<name>/`` folder.

A residue's label is Stage 1's ``excess = signal_p90 - floor_p95`` (Å) from :func:`noise.moved_residues`, with
``moved_1p0 = excess >= 1.0`` (NA where the excess is undecidable). Stage 1 called ``moved_residues(res_pair,
pairs, residues=..., global_floor=g)`` with every other argument at its default, where ``g`` is the run's
``summary.json`` ``metrics[frame][cutoff].global_floor.residue_p95`` (None when the run pooled no global floor);
:func:`recompute` makes exactly that call, so on the unmodified pairs it reproduces ``per_residue_<frame>_<c>.csv``
up to the storage precision of ``residue_pair_<frame>_<c>.npy`` (float32; the CSV was written from float64).

The leak-free primary label L0 ("ref-entry-out") is the same recompute after removing every pair that touches the
**reference entry**: the PDB entry of ``core.json``'s ``reference_unit``, whose structure defines the pocket and the
superposition frame. A pair is removed when either of its units belongs to that entry (all its chains, whatever the
ligand). The units stay in the arrays; only their pairs stop counting towards floor and signal.

The W6 helpers at the end (label variants and reliability, ``scripts/stage2_label_variants.py`` and
``scripts/stage2_label_ca.py``) only select or re-weight pairs before the same :func:`recompute`: same crystal form
(:func:`same_form_pairs`), units of resolution <= 2.5 Å (:func:`resolution_mask`, :func:`pairs_within_units`),
leave-unit-entry-out (:func:`drop_entries_pairs`) and the entry-level bootstrap (:func:`entry_draws`,
:func:`bootstrap_pair_weights`, :func:`expand_pairs`).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from inducedfit import noise

FRAMES = ("core", "pocket")
CUTOFF = 5
MARGIN = 1.0
VARIANT_STAGE1 = "stage1"
VARIANT_REF_OUT = "ref_entry_out"

# Columns of noise.moved_residues compared by the reproduction gate.
NUMERIC_COLS = ("n_noise", "n_signal", "floor_p95", "floor_p95_same_entry", "floor_p95_same_ligand", "signal_max",
                "signal_median", "signal_p90", "excess", "frac_signal_above_floor")
BOOL_COLS = ("moved", "moved_max_rule")
# String-valued unit columns: read as str so that IDs such as "1E10" or comp_id "892" are not parsed as numbers.
UNIT_STR_COLS = {"key": str, "pdb_id": str, "chain": str, "comp_id": str, "scaffold": str, "space_group": str}


def _tag(cutoff: float) -> str:
    return f"{cutoff:g}"


@dataclass
class Run:
    """A Stage 1 result folder at one pocket cutoff: units, pairs, reference unit and per-frame arrays."""

    folder: Path
    units: pd.DataFrame
    pairs: pd.DataFrame
    core: dict
    summary: dict
    cutoff: float = CUTOFF
    per_res: dict[str, pd.DataFrame] = field(default_factory=dict)
    res_pair: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def reference_unit(self) -> str:
        return str(self.core["reference_unit"])

    @property
    def reference_pdb(self) -> str:
        return reference_entry(self.units, self.reference_unit)

    def global_floor(self, frame: str) -> float | None:
        return stage1_global_floor(self.summary, frame, self.cutoff)

    def residues(self, frame: str) -> list[int]:
        return self.per_res[frame]["unp_num"].astype(int).tolist()


def read_units(path: Path) -> pd.DataFrame:
    """``units.csv`` with string IDs; only empty fields are missing (so a comp_id or chain "NA" stays a string)."""
    return pd.read_csv(path, dtype=UNIT_STR_COLS, keep_default_na=False, na_values=[""])


def check_pairs(units: pd.DataFrame, pairs: pd.DataFrame) -> None:
    """``pairs.csv`` must index ``units.csv`` rows: ``key_i/key_j`` equal ``units.key`` at ``i/j``."""
    keys = units["key"].to_numpy(object)
    i, j = pairs["i"].to_numpy(int), pairs["j"].to_numpy(int)
    if len(i) and (i.min() < 0 or max(i.max(), j.max()) >= len(units)):
        raise ValueError("pairs index outside units")
    if "key_i" in pairs and not ((keys[i] == pairs["key_i"].astype(str).to_numpy(object)).all()
                                 and (keys[j] == pairs["key_j"].astype(str).to_numpy(object)).all()):
        raise ValueError("pairs.csv key_i/key_j do not match units.csv row order")


def load_run(folder: str | Path, frames=FRAMES, cutoff: float = CUTOFF) -> Run:
    """Load ``units.csv`` (string IDs), ``pairs.csv``, ``core.json``, ``summary.json`` and, per frame,
    ``per_residue_<frame>_<c>.csv`` and ``residue_pair_<frame>_<c>.npy`` (as float64), with consistency checks."""
    folder = Path(folder)
    units = read_units(folder / "units.csv")
    pairs = pd.read_csv(folder / "pairs.csv", dtype={"key_i": str, "key_j": str, "pair_type": str})
    check_pairs(units, pairs)
    run = Run(folder=folder, units=units, pairs=pairs, core=json.loads((folder / "core.json").read_text()),
              summary=json.loads((folder / "summary.json").read_text()), cutoff=cutoff)
    for fr in frames:
        per = pd.read_csv(folder / f"per_residue_{fr}_{_tag(cutoff)}.csv", dtype={"resname": str})
        rp = np.load(folder / f"residue_pair_{fr}_{_tag(cutoff)}.npy").astype(float)
        if rp.shape != (len(per), len(units), len(units)):
            raise ValueError(f"{folder.name} {fr}: residue_pair shape {rp.shape} vs {len(per)} residues, "
                             f"{len(units)} units")
        run.per_res[fr], run.res_pair[fr] = per, rp
    return run


def stage1_global_floor(summary: dict, frame: str, cutoff: float = CUTOFF) -> float | None:
    """The ``global_floor`` Stage 1 passed to ``moved_residues`` (``pipeline.analyse_and_write``): the pooled
    cross-target ``residue_p95`` at this frame and cutoff, or None when the run used no global floor."""
    gf = summary.get("metrics", {}).get(frame, {}).get(_tag(cutoff), {}).get("global_floor") or {}
    g = gf.get("residue_p95")
    return None if g is None else float(g)


def reference_entry(units: pd.DataFrame, reference_unit: str) -> str:
    """PDB ID of the reference unit (looked up in ``units.csv``; must agree with the key's first field)."""
    hit = units.loc[units["key"] == reference_unit, "pdb_id"]
    if len(hit) != 1:
        raise ValueError(f"reference unit {reference_unit!r} found {len(hit)} times in units")
    pdb = str(hit.iloc[0])
    if pdb != reference_unit.split("_")[0]:
        raise ValueError(f"reference unit {reference_unit!r} has pdb_id {pdb!r}")
    return pdb


def pairs_touching_entry(units: pd.DataFrame, pairs: pd.DataFrame, pdb_id: str) -> np.ndarray:
    """Boolean mask over ``pairs``: either unit belongs to entry ``pdb_id``."""
    in_entry = units["pdb_id"].astype(str).to_numpy(object) == pdb_id
    return in_entry[pairs["i"].to_numpy(int)] | in_entry[pairs["j"].to_numpy(int)]


def drop_entry_pairs(units: pd.DataFrame, pairs: pd.DataFrame, pdb_id: str) -> pd.DataFrame:
    """``pairs`` without every pair touching entry ``pdb_id`` (unit indices unchanged)."""
    return pairs.loc[~pairs_touching_entry(units, pairs, pdb_id)].reset_index(drop=True)


def recompute(res_pair: np.ndarray, pairs: pd.DataFrame, residues: list[int],
              global_floor: float | None = None) -> pd.DataFrame:
    """``noise.moved_residues`` called exactly as ``pipeline.analyse_and_write`` calls it."""
    return noise.moved_residues(res_pair, pairs, residues=residues, global_floor=global_floor)


def moved_flag(excess, margin: float = MARGIN) -> pd.Series:
    """``excess >= margin`` as a nullable boolean; NaN excess (undecidable residue) gives NA, not False."""
    ex = pd.Series(excess, dtype=float).reset_index(drop=True)
    out = pd.Series(ex.to_numpy() >= margin, dtype="boolean")
    out[ex.isna().to_numpy()] = pd.NA
    return out


def as_boolean(s: pd.Series) -> pd.Series:
    """A CSV-read True/False/empty column as nullable boolean."""
    if s.dtype == bool or str(s.dtype) == "boolean":
        return s.astype("boolean").reset_index(drop=True)
    m = {"True": True, "False": False, "true": True, "false": False, True: True, False: False}
    return pd.Series([pd.NA if pd.isna(v) else m[v] for v in s], dtype="boolean")


def compare(recomputed: pd.DataFrame, stored: pd.DataFrame) -> dict:
    """Reproduction check of ``recompute`` against a stored ``per_residue`` CSV.

    ``max_abs_diff``: over ``NUMERIC_COLS`` and residues; a NaN in one table but not the other counts as inf.
    ``max_rel_diff``: ``|a - b| / scale`` over finite entries, scale ``|b|`` (``|signal_p90| + |floor_p95|`` for
        ``excess``, a difference). Rounding the inputs to float32 (as the .npy stores them) moves an order
        statistic or a linear quantile interpolation by at most 2**-24 of its magnitude.
    ``signal_max_f32_identical``: the stored float64 ``signal_max`` rounded to float32 equals the recomputed one
        (a maximum commutes with monotone rounding, so this holds exactly when only float32 storage differs).
    ``same_*``: residue order, ``floor_source``, ``moved``, ``moved_max_rule`` and ``moved_1p0`` identical
        (NA-aware); ``n_moved_1p0_flips``: residues whose ``excess >= 1.0`` call (True / False / NA) differs.
    """
    a, b = recomputed.reset_index(drop=True), stored.reset_index(drop=True)
    out: dict = {"same_residues": bool(len(a) == len(b)
                                       and (a["unp_num"].to_numpy(int) == b["unp_num"].to_numpy(int)).all())}
    if not out["same_residues"]:
        return {**out, "max_abs_diff": np.inf, "max_rel_diff": np.inf, "worst_col": None,
                "signal_max_f32_identical": False, "same_floor_source": False, "same_moved": False,
                "same_moved_max_rule": False, "same_moved_1p0": False, "n_moved_1p0_flips": -1}
    worst, worst_col, worst_rel = 0.0, None, 0.0
    for c in NUMERIC_COLS:
        x, y = a[c].to_numpy(float), b[c].to_numpy(float)
        nx, ny = np.isnan(x), np.isnan(y)
        d = np.inf if (nx != ny).any() else float(np.max(np.abs(x - y)[~nx], initial=0.0))
        scale = (np.abs(b["signal_p90"].to_numpy(float)) + np.abs(b["floor_p95"].to_numpy(float))
                 if c == "excess" else np.abs(y))
        ok = ~nx & ~ny & (scale > 0)
        worst_rel = max(worst_rel, float(np.max(np.abs(x - y)[ok] / scale[ok], initial=0.0)))
        if worst_col is None or d > worst:
            worst, worst_col = d, c
    sx, sy = a["signal_max"].to_numpy(float), b["signal_max"].to_numpy(float)
    fin = np.isfinite(sy)
    out.update(max_abs_diff=worst, max_rel_diff=worst_rel, worst_col=worst_col,
               signal_max_f32_identical=bool((np.isfinite(sx) == fin).all()
                                             and (sx[fin].astype(np.float32) == sy[fin].astype(np.float32)).all()),
               same_floor_source=bool((a["floor_source"].astype(str).to_numpy()
                                       == b["floor_source"].astype(str).to_numpy()).all()))
    for c in BOOL_COLS:
        out[f"same_{c}"] = bool(as_boolean(a[c]).equals(as_boolean(b[c])))
    m1, m2 = moved_flag(a["excess"]), moved_flag(b["excess"])
    out["same_moved_1p0"] = bool(m1.equals(m2))
    na1, na2 = m1.isna().to_numpy(), m2.isna().to_numpy()
    out["n_moved_1p0_flips"] = int(((na1 != na2) | (m1.fillna(False).to_numpy(bool)
                                                     != m2.fillna(False).to_numpy(bool))).sum())
    return out


LABEL_COLS = ["target", "folder", "final_class", "frame", "unp_num", "resname", "n_obs", "missing_frac", "variant",
              "n_noise", "n_signal", "floor_p95", "floor_source", "signal_p90", "excess", "moved_1p0",
              "reference_unit", "reference_pdb"]


def label_rows(per_res: pd.DataFrame, moved: pd.DataFrame, *, variant: str, frame: str, target: str, folder: str,
               final_class: str, reference_unit: str, reference_pdb: str) -> pd.DataFrame:
    """Long-format label rows. ``per_res`` (the Stage 1 CSV) supplies the residue descriptors ``resname, n_obs,
    missing_frac`` (over all units, not re-counted per variant); ``moved`` (a ``moved_residues`` table, or the CSV
    itself for the Stage 1 variant) supplies counts, floor, signal and excess."""
    p, m = per_res.reset_index(drop=True), moved.reset_index(drop=True)
    if not (p["unp_num"].to_numpy(int) == m["unp_num"].to_numpy(int)).all():
        raise ValueError("residue order differs")
    out = pd.DataFrame({
        "target": target, "folder": folder, "final_class": final_class, "frame": frame,
        "unp_num": p["unp_num"].astype(int), "resname": p["resname"], "n_obs": p["n_obs"].astype(int),
        "missing_frac": p["missing_frac"].astype(float), "variant": variant,
        "n_noise": m["n_noise"].astype(int), "n_signal": m["n_signal"].astype(int),
        "floor_p95": m["floor_p95"].astype(float), "floor_source": m["floor_source"].astype(str),
        "signal_p90": m["signal_p90"].astype(float), "excess": m["excess"].astype(float),
        "moved_1p0": moved_flag(m["excess"]), "reference_unit": reference_unit, "reference_pdb": reference_pdb,
    })
    return out[LABEL_COLS]


# ----------------------------------------------------------------------------------------------------------------
# W6: label variants and reliability (reports/stage2_preregistration.md §2 and §6). Every function below only
# selects or re-weights pairs and then calls ``recompute``; none changes how a label is computed.
# ----------------------------------------------------------------------------------------------------------------
SEED = 20261118
N_BOOT = 200
UNIT_SAMPLE_N = 200
RES_MAX = 2.5
VARIANT_SAME_FORM = "same_form"                      # same-crystal-form pairs, nothing removed (the Stage 1 gate)
VARIANT_SAME_FORM_REF_OUT = "same_form_ref_entry_out"
VARIANT_RES_REF_OUT = "res_le_2p5_ref_entry_out"
VARIANT_UNIT_OUT = "ref_entry_out_unit_entry_out"
VARIANT_CA = "ca"                                    # Cα-only, nothing removed
VARIANT_CA_REF_OUT = "ca_ref_entry_out"


def cutoff_variant(cutoff: float) -> str:
    """Variant name of the ref-entry-out label at another pocket cutoff, e.g. ``cutoff4_ref_entry_out``."""
    return f"cutoff{_tag(cutoff)}_ref_entry_out"


def variant_rows(per_res: pd.DataFrame, moved: pd.DataFrame, **kw) -> pd.DataFrame:
    """:func:`label_rows` plus ``frac_signal_above_floor`` of ``moved`` (same residue order)."""
    out = label_rows(per_res, moved, **kw)
    out["frac_signal_above_floor"] = moved["frac_signal_above_floor"].astype(float).to_numpy()
    return out


def same_form_pairs(units: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """The like-for-like same-crystal-form pairs of Stage 1 (``scripts/final_verdicts.py same_form_moved``:
    ``expansion_compare.masks`` ``noise_same_sg`` and ``signal_same_sg`` through ``floors.moved_counts``).

    Noise: same entry (one crystal, hence one space group) or the same ligand in another entry of the same space
    group. Signal: different scaffold, both space groups known and equal. Same-scaffold pairs are not used by
    ``moved_residues`` and are dropped too. Pairs with an unknown space group on either side are dropped. Returns
    the kept rows of ``pairs`` (unit indices unchanged)."""
    from inducedfit import floors
    comp = floors.pair_components(units, pairs).to_numpy(object)
    same_sg = floors.same_space_group(units, pairs)
    known = same_sg.notna().to_numpy()
    ss = same_sg.fillna(False).to_numpy(bool)
    t = pairs["pair_type"].to_numpy(object)
    keep = ((comp == floors.C_SAME_ENTRY) | (comp == floors.C_SAME_LIGAND_SAME_SG)
            | ((t == noise.SIGNAL) & known & ss))
    return pairs.loc[keep].reset_index(drop=True)


def pairs_within_units(pairs: pd.DataFrame, unit_mask) -> pd.DataFrame:
    """Rows of ``pairs`` whose two units are both selected by the boolean ``unit_mask`` (one entry per unit)."""
    m = np.asarray(unit_mask, bool)
    keep = m[pairs["i"].to_numpy(int)] & m[pairs["j"].to_numpy(int)]
    return pairs.loc[keep].reset_index(drop=True)


def resolution_mask(units: pd.DataFrame, max_res: float = RES_MAX) -> np.ndarray:
    """Units with a finite resolution <= ``max_res`` Å (missing resolution excluded)."""
    r = pd.to_numeric(units["resolution"], errors="coerce").to_numpy(float)
    return np.isfinite(r) & (r <= max_res)


def drop_entries_pairs(units: pd.DataFrame, pairs: pd.DataFrame, pdb_ids) -> pd.DataFrame:
    """``pairs`` without every pair touching any entry of ``pdb_ids`` (unit indices unchanged)."""
    mask = np.zeros(len(pairs), bool)
    for p in sorted(set(pdb_ids)):
        mask |= pairs_touching_entry(units, pairs, p)
    return pairs.loc[~mask].reset_index(drop=True)


def unit_sample(keys, n: int = UNIT_SAMPLE_N, seed: int = SEED) -> list[str]:
    """The pre-registered unit subset (BACE1): ``default_rng(seed).choice(sorted(keys), n, replace=False)``."""
    rng = np.random.default_rng(seed)
    return [str(k) for k in rng.choice(sorted(str(k) for k in keys), n, replace=False)]


def entry_draws(entries, n_rep: int = N_BOOT, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """Entry-level bootstrap draws: ``(uniq, counts)`` where ``uniq`` are the sorted distinct entries and
    ``counts[b, e]`` the multiplicity of ``uniq[e]`` in replicate ``b``. One ``default_rng(seed)`` is created here
    (once per target); replicate ``b`` is ``rng.choice(uniq, len(uniq), replace=True)``, the b-th call."""
    uniq = np.unique(np.asarray(entries, dtype=object).astype(str))
    rng = np.random.default_rng(seed)
    pos = {e: k for k, e in enumerate(uniq)}
    counts = np.zeros((n_rep, len(uniq)), dtype=int)
    for b in range(n_rep):
        for e in rng.choice(uniq, size=len(uniq), replace=True):
            counts[b, pos[str(e)]] += 1
    return uniq, counts


def bootstrap_pair_weights(unit_entry, pairs: pd.DataFrame, uniq, counts) -> np.ndarray:
    """How often each pair counts in one entry-bootstrap replicate (§2).

    ``unit_entry`` is the entry (PDB ID) of every unit (``units.csv`` row order), ``uniq`` / ``counts`` one row of
    :func:`entry_draws`. A pair of units from two different entries counts once per combination of their draws:
    ``c(e_i) * c(e_j)``. A pair inside one entry keeps its Stage 1 type and counts once per draw of that entry,
    ``c(e)``; the pairs between two copies of the same drawn entry (a unit with its own copy, or with the copy of a
    chain mate) are dropped. Units of entries not in ``uniq`` get multiplicity 0."""
    pos = {str(e): k for k, e in enumerate(uniq)}
    c = np.asarray(counts, int)
    ue = np.asarray(unit_entry, dtype=object).astype(str)
    mult = np.array([c[pos[e]] if e in pos else 0 for e in ue], dtype=int)
    i, j = pairs["i"].to_numpy(int), pairs["j"].to_numpy(int)
    same = ue[i] == ue[j]
    return np.where(same, mult[i], mult[i] * mult[j])


def expand_pairs(pairs: pd.DataFrame, weights) -> pd.DataFrame:
    """``pairs`` with row k repeated ``weights[k]`` times (0 drops it), so that ``moved_residues`` counts and
    takes quantiles over the replicate's pairs exactly as over a real ensemble with those pairs."""
    w = np.asarray(weights, int)
    return pairs.iloc[np.repeat(np.arange(len(pairs)), w)].reset_index(drop=True)


def split_half_draws(clusters, n_rep: int = N_BOOT, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """Disjoint 50/50 split-half partitions over unique clusters (PDB entries or deposition groups).

    Returns ``(uniq, in_a)`` where ``in_a[b]`` is a boolean mask of length ``len(uniq)`` with
    ``len(uniq) // 2`` True entries (Half A) and the remainder False (Half B). Half A and Half B share zero
    clusters and zero pairs, avoiding the ~1/sqrt(2) shared-sample noise inflation of bootstrap-vs-full correlation.
    """
    uniq = np.unique(np.asarray(clusters, dtype=object).astype(str))
    m = len(uniq)
    half = m // 2
    rng = np.random.default_rng(seed)
    in_a = np.zeros((n_rep, m), dtype=bool)
    if half == 0:
        return uniq, in_a
    for b in range(n_rep):
        idx = rng.choice(m, size=half, replace=False)
        in_a[b, idx] = True
    return uniq, in_a


def split_half_pairs(unit_cluster, pairs: pd.DataFrame, keep_clusters: set[str]) -> pd.DataFrame:
    """Restrict ``pairs`` to pairs whose endpoints both lie in ``keep_clusters`` (disjoint half)."""
    uc = np.asarray(unit_cluster, dtype=object).astype(str)
    i, j = pairs["i"].to_numpy(int), pairs["j"].to_numpy(int)
    in_k = np.array([e in keep_clusters for e in uc], dtype=bool)
    return pairs.loc[in_k[i] & in_k[j]].reset_index(drop=True)


def spearman_brown(r_half: float) -> float:
    """Full-sample test–retest reliability R_SB = max(0, 2 r_half / (1 + r_half)) from disjoint split-half r."""
    if not np.isfinite(r_half):
        return float("nan")
    if r_half <= 0.0:
        return 0.0
    return float((2.0 * r_half) / (1.0 + r_half))


def reliability_ceiling(r_half: float) -> float:
    """Attenuation ceiling sqrt(R_SB) for correlating a predictor against a noisy full-sample label."""
    rsb = spearman_brown(r_half)
    return float(np.sqrt(rsb)) if np.isfinite(rsb) else float("nan")
