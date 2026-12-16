"""Pocket volume around the site ligand, measured on the protein alone, and its noise floor.

How the volume is measured
--------------------------
pyKVFinder fills the protein's surroundings with a 0.6 Å grid and marks as "cavity" the grid points that a small probe
(1.4 Å, a water molecule) can reach but a large probe (4.0 Å) cannot, i.e. space that is enclosed by the protein.
We run it on the protein WITHOUT its ligand (the ligand would fill the pocket) and use pyKVFinder's ligand mode
(``latomic``, ``ligand_cutoff=4``): only cavity points within 4 Å of a ligand heavy atom are kept. The volume is the
number of kept points times 0.6³ Å³. So the number is "how much enclosed empty space the protein leaves where this
ligand sits", in Å³.

A volume of 0 is a real outcome, not an error: the ligand sits on a shallow or open surface that the 4 Å probe does
not count as enclosed (for example a ligand bound between two crystal copies, of which only one chain is analysed).

Noise floor
-----------
Volume change between two units is ``|V_i - V_j|``. It is summarised per pair type exactly like pocket RMSD
(``noise.floor_summary``): same-ligand pairs give the noise floor, different-scaffold pairs the signal.
"""
from __future__ import annotations

import logging
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

from inducedfit import noise

STEP = 0.6
PROBE_IN = 1.4
PROBE_OUT = 4.0
REMOVAL_DISTANCE = 2.4
VOLUME_CUTOFF = 5.0
LIGAND_CUTOFF = 4.0


@contextmanager
def _quiet():
    """pyKVFinder logs one warning per atom it has no radius for (modified residues); silence them."""
    prev = logging.root.manager.disable
    logging.disable(max(prev, logging.WARNING))
    try:
        yield
    finally:
        logging.disable(prev)


def _detect(protein_pdb: str | Path, ligand_xyz: np.ndarray, step: float, ligand_cutoff: float, nthreads: int):
    """pyKVFinder ligand-mode detection; returns (cavity grid, vertices). Grid labels: >= 2 = kept cavity point."""
    import pyKVFinder

    with _quiet():
        atomic = pyKVFinder.read_pdb(str(protein_pdb))
    lig = np.asarray(ligand_xyz, dtype=float).reshape(-1, 3)
    # Same layout as pyKVFinder.read_pdb: resnum, chain, resname, atom name, x, y, z, radius (only x, y, z are used).
    latomic = np.array([["1", "L", "LIG", f"X{i}", *map(str, xyz), "1.7"] for i, xyz in enumerate(lig)])
    vertices = pyKVFinder.get_vertices(atomic, probe_out=PROBE_OUT, step=step)
    with _quiet():
        ncav, cavities = pyKVFinder.detect(
            atomic, vertices, step=step, probe_in=PROBE_IN, probe_out=PROBE_OUT, removal_distance=REMOVAL_DISTANCE,
            volume_cutoff=VOLUME_CUTOFF, latomic=latomic, ligand_cutoff=ligand_cutoff, nthreads=nthreads)
    return int(ncav), cavities, vertices


def pocket_volume(protein_pdb: str | Path, ligand_xyz: np.ndarray, *, step: float = STEP,
                  ligand_cutoff: float = LIGAND_CUTOFF, nthreads: int = 1) -> dict:
    """Enclosed empty volume (Å³) of a protein-only PDB within ``ligand_cutoff`` Å of the ligand heavy atoms.

    Returns ``{"volume_A3", "n_cavity_points", "n_cavities"}``.
    """
    ncav, cavities, _ = _detect(protein_pdb, ligand_xyz, step, ligand_cutoff, nthreads)
    n_points = int((cavities >= 2).sum())  # pyKVFinder labels: -1 protein, 0 bulk solvent, 1 empty, >=2 cavity id
    return {"volume_A3": n_points * step ** 3, "n_cavity_points": n_points, "n_cavities": ncav}


def cavity_points(protein_pdb: str | Path, ligand_xyz: np.ndarray, *, step: float = STEP,
                  ligand_cutoff: float = LIGAND_CUTOFF, nthreads: int = 1) -> dict:
    """``pocket_volume`` plus the coordinates of the counted cavity grid points (``"points"``, (n, 3) Å), for drawing.

    The points are pyKVFinder's own export of the same grid, in the coordinates of ``protein_pdb``; their number is
    ``n_cavity_points``, so ``volume_A3 = len(points) * step**3``.
    """
    import pyKVFinder

    ncav, cavities, vertices = _detect(protein_pdb, ligand_xyz, step, ligand_cutoff, nthreads)
    n_points = int((cavities >= 2).sum())
    pts = np.zeros((0, 3))
    if ncav > 0 and n_points:
        text = pyKVFinder.export(None, cavities, None, vertices, step=step)
        pts = np.array([[float(ln[30:38]), float(ln[38:46]), float(ln[46:54])] for ln in text.splitlines()
                        if ln.startswith(("ATOM", "HETATM"))]).reshape(-1, 3)
    if len(pts) != n_points:
        raise RuntimeError(f"pyKVFinder exported {len(pts)} cavity points, grid has {n_points}")
    return {"volume_A3": n_points * step ** 3, "n_cavity_points": n_points, "n_cavities": ncav, "points": pts}


def abs_difference_matrix(values: np.ndarray) -> np.ndarray:
    """(N, N) matrix of ``|v_i - v_j|``; NaN wherever either value is missing."""
    v = np.asarray(values, dtype=float)
    return np.abs(v[:, None] - v[None, :])


def volume_summary(volumes: pd.Series, pairs: pd.DataFrame) -> dict:
    """Spread of the volumes and of ``|dV|`` per pair type (noise vs signal).

    ``volumes`` is in ``units.csv`` row order (NaN = not measured), ``pairs`` is ``pairs.csv``. Besides the
    ``floor_summary`` per pair type (n, median, p95) the result has ``signal_p90`` (90th percentile of diff-scaffold
    ``|dV|``), ``noise_p95`` (95th percentile of pooled noise) and their difference ``excess`` (the same statistic as
    the per-residue "moved" rule, here for volume).
    """
    v = np.asarray(volumes, dtype=float)
    ok = v[np.isfinite(v)]
    dv = abs_difference_matrix(v)
    floors = noise.floor_summary(dv, pairs)
    sig = noise._pair_values(dv, pairs, [noise.SIGNAL])
    sig = sig[np.isfinite(sig)]
    signal_p90 = float(np.quantile(sig, noise.SIGNAL_Q)) if len(sig) else np.nan
    noise_p95 = floors[noise.NOISE_POOLED]["p95"]
    return {
        "n_units": int(len(v)),
        "n_measured": int(len(ok)),
        "n_zero_volume": int((ok == 0).sum()),
        "median_A3": float(np.median(ok)) if len(ok) else np.nan,
        "q25_A3": float(np.quantile(ok, 0.25)) if len(ok) else np.nan,
        "q75_A3": float(np.quantile(ok, 0.75)) if len(ok) else np.nan,
        "iqr_A3": float(np.quantile(ok, 0.75) - np.quantile(ok, 0.25)) if len(ok) else np.nan,
        "abs_dV_by_pair_type": floors,
        "signal_p90": signal_p90,
        "noise_p95": noise_p95,
        "excess": signal_p90 - noise_p95 if np.isfinite(signal_p90) and np.isfinite(noise_p95) else np.nan,
    }
