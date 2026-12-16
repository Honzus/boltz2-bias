"""Pocket residues that are ordered in some structures and disordered (not modelled) in others.

Why this matters
----------------
Displacement metrics can only use residues that have coordinates. A loop that becomes disordered when one chemotype
binds and ordered when another binds is an induced-fit effect that RMSD never sees. This module counts, for every
union-pocket residue, in how many units it is modelled.

Three states per (unit, residue):

* ``observed``: the residue has at least one modelled atom (``ChainAtoms.observed``);
* ``missing``: it is inside the crystallised construct (``ChainAtoms.seqres_range``) but not modelled, i.e. disordered;
* ``outside``: it is not in the construct at all. That says nothing about disorder, so these units are left out.

Per residue we report:

* ``disorder_switch``: observed in at least one unit and missing in at least one;
* ``ligand_linked``: some scaffold class with at least ``MIN_CLASS_UNITS`` units ALWAYS misses it while another class
  with at least ``MIN_CLASS_UNITS`` units ALWAYS has it, i.e. the order/disorder follows the chemotype;
* ``missing_classes``: the scaffold classes (``noise.scaffold_class``) in which it is missing in at least one unit.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

import pandas as pd

OBSERVED, MISSING, OUTSIDE = "observed", "missing", "outside"
MIN_CLASS_UNITS = 2

DISORDER_COLUMNS = ["unp_num", "n_units", "n_obs", "n_missing", "n_outside_construct", "frac_missing",
                    "disorder_switch", "ligand_linked", "n_missing_classes", "missing_classes",
                    "always_missing_classes", "missing_comp_ids"]


def residue_states(observed: set[int], seqres_range: tuple[int, int], residues: Iterable[int],
                   seqres_unp: set[int] | frozenset[int] | None = None) -> dict[int, str]:
    """State of each residue in one unit (see module docstring).

    When ``seqres_unp`` (the SIFTS-mapped SEQRES UniProt set) is provided, membership in ``seqres_unp`` decides
    ``MISSING`` vs ``OUTSIDE`` so internal construct deletions are never misclassified as disordered. Falls back to
    ``seqres_range`` only when ``seqres_unp`` is not supplied.
    """
    if seqres_unp:
        return {r: OBSERVED if r in observed else (MISSING if r in seqres_unp else OUTSIDE) for r in residues}
    lo, hi = seqres_range
    return {r: OBSERVED if r in observed else (MISSING if lo <= r <= hi else OUTSIDE) for r in residues}


def disorder_table(states: Mapping[str, Mapping[int, str]], classes: Mapping[str, str],
                   residues: Sequence[int], comp_ids: Mapping[str, str] | None = None) -> pd.DataFrame:
    """One row per residue in ``residues`` (``DISORDER_COLUMNS``).

    ``states[key][residue]`` is the state of the residue in that unit, ``classes[key]`` the unit's scaffold class and
    ``comp_ids[key]`` (optional) its ligand code, used only for the readable ``missing_comp_ids`` column.
    ``frac_missing`` = n_missing / (n_obs + n_missing).
    """
    comp_ids = comp_ids or {}
    rows = []
    for r in residues:
        per_class: dict[str, list[str]] = {}
        missing_comp: set[str] = set()
        counts = {OBSERVED: 0, MISSING: 0, OUTSIDE: 0}
        for key, st in states.items():
            s = st.get(r, OUTSIDE)
            counts[s] += 1
            if s == OUTSIDE:
                continue
            per_class.setdefault(classes[key], []).append(s)
            if s == MISSING and key in comp_ids:
                missing_comp.add(comp_ids[key])
        big = {c: v for c, v in per_class.items() if len(v) >= MIN_CLASS_UNITS}
        always_missing = sorted(c for c, v in big.items() if all(s == MISSING for s in v))
        always_observed = [c for c, v in big.items() if all(s == OBSERVED for s in v)]
        missing_classes = sorted(c for c, v in per_class.items() if MISSING in v)
        n_known = counts[OBSERVED] + counts[MISSING]
        rows.append({
            "unp_num": int(r), "n_units": len(states), "n_obs": counts[OBSERVED], "n_missing": counts[MISSING],
            "n_outside_construct": counts[OUTSIDE],
            "frac_missing": counts[MISSING] / n_known if n_known else float("nan"),
            "disorder_switch": counts[OBSERVED] > 0 and counts[MISSING] > 0,
            "ligand_linked": bool(always_missing) and bool(always_observed),
            "n_missing_classes": len(missing_classes),
            "missing_classes": ";".join(missing_classes),
            "always_missing_classes": ";".join(always_missing),
            "missing_comp_ids": ";".join(sorted(missing_comp)),
        })
    return pd.DataFrame(rows, columns=DISORDER_COLUMNS)
