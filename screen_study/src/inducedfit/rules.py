"""The benchmark's decision constants and its one pass rule, in one place.

Why this module exists
----------------------
Stage 1 fixed two thresholds, a diversity filter and a default setting, and seven files then re-declared them,
each with its own spelling: ``SF_LOWER, MIN_MOVED_1A`` (``scripts/expansion_compare.py``,
``scripts/set_comparison.py``), ``SF_LOWER, MOVED_MARGIN, MIN_MOVED`` (``scripts/set2_literature_table.py``),
``MOVED_MARGIN`` (``scripts/set1_litpcba_table.py``), ``SF_LOWER, MIN_MOVED_1A, MARGIN``
(``scripts/final_verdicts.py``), ``MARGIN, MIN_MOVED`` (``scripts/stage1_supplement.py``) and ``CUTOFF, MARGIN,
RES_MAX`` (:mod:`inducedfit.stage2_labels`); the pocket cutoff appears as ``"5"``, ``5`` and ``5.0``. Stage 3 adds
co-folding predictors on the same benchmark targets, so the constants and the rule live here and a caller imports
them instead of restating them.

Nothing here computes a statistic. :func:`go_rule` and :func:`diversity_ok` only compare numbers that
:func:`inducedfit.floors.entry_bootstrap_sf` and :func:`inducedfit.noise.moved_residues` have already produced,
so importing this module cannot change a published number.

The rule (reports/stage1_report.md, TL;DR "Two rules", applied in §7 "Final verdicts")
--------------------------------------------------------------------------------------
(a) the entry-bootstrap 2.5th percentile of S/F is above 1, and (b) at least 3 pocket residues move at least
1.0 Å more than their own noise floor (``excess = signal_p90 - floor_p95``). Both must hold. The rule is post
hoc; its thresholds were fixed in the PoC (commit ``bf20d54``) before the literature targets were run.

Four copies of that rule return four different shapes, so each gets a thin wrapper over one boolean primitive
(:func:`go_rule`), down to the wording of the failure text: :func:`verdict_flags` for
``stage1_supplement.rule``, :func:`verdict_reason` for ``final_verdicts.rule``, :func:`verdict_label` for
``expansion_compare.verdict``, and :func:`go_rule` itself for ``set2_literature_table.go_rule`` and the inline
``d["go"] = ...`` of ``set_comparison.target_row``. A caller that swaps its local copy for its wrapper keeps
every value it writes, byte for byte.
"""
from __future__ import annotations

import numpy as np

# Rule (a): the entry-bootstrap 2.5th percentile of S/F must be strictly above this (stage1_report.md TL;DR
# "Two rules"; spelled SF_LOWER in expansion_compare.py, set_comparison.py and set2_literature_table.py, and as
# the literal 1.0 inside stage1_supplement.rule).
SF_LOWER = 1.0
# Rule (b): how many pocket residues must move by at least MARGIN Å (stage1_report.md TL;DR "Two rules";
# MIN_MOVED_1A in expansion_compare.py, set_comparison.py and final_verdicts.py, MIN_MOVED in
# set2_literature_table.py and stage1_supplement.py).
MIN_MOVED_1A = 3
# Rule (b): how much more than its own noise floor a residue must move, in Å (stage1_report.md TL;DR "Two rules";
# MOVED_MARGIN in the two set tables, MARGIN in final_verdicts.py, stage1_supplement.py and stage2_labels.py,
# where it is the moved_1p0 label of stage2_preregistration.md §2).
MARGIN = 1.0
# Diversity filter: scaffold classes a target needs to be analysable (stage1_report.md §4, "Eight fail the
# diversity filter"; MIN_SCAFFOLDS in set1_litpcba_table.py, set2_literature_table.py and set_comparison.py).
MIN_SCAFFOLDS = 5
# Diversity filter: own noise pairs a target needs (same section). The same number is noise.MIN_NOISE_PAIRS,
# where it is instead the point below which a residue falls back to the pooled cross-target floor.
MIN_NOISE_PAIRS = 3
# Pocket cutoff of the default setting, in Å (stage1_report.md preamble "Default setting", and
# stage2_preregistration.md §2; the run folders also hold 4 and 6). Spelled "5" (CUT) in expansion_compare.py,
# set_comparison.py and set2_literature_table.py, 5 in stage2_labels.CUTOFF, 5.0 in pipeline.assemble's
# ``cutoffs``; cutoff_tag() gives the filename form whichever spelling a caller holds.
CUTOFF = 5
# Resolution ceiling of the high-resolution view, in Å (stage1_report.md §7 "Robustness of the 8 clear passes",
# the hires_rule column; stage2_preregistration.md §2 label variants). MAX_RES in expansion_compare.py and
# set_comparison.py, RES_MAX in stage2_labels.py.
MAX_RES = 2.5
# Seed of every Stage 2 draw (stage2_preregistration.md §6, "one np.random.default_rng(20261118) created anew
# per target"; stage2_labels.SEED, stage2_inputs.UNIT_SUBSET_SEED, stage2_power.py, stage2_sec_baselines.py).
# Stage 1 drew with seed 0 instead, kept below as STAGE1_SEED: the two are not interchangeable.
SEED = 20261118
# Seed of every Stage 1 bootstrap and rarefaction (expansion_compare.py, set_comparison.py,
# set2_literature_table.py, stage1_supplement.py, and the defaults of floors.entry_bootstrap_sf and
# pipeline.analyse_and_write), so that re-running a Stage 1 table reproduces reports/tables/ exactly.
STAGE1_SEED = 0
# Bootstrap draws: the entry bootstrap of Stage 1 (floors.entry_bootstrap_sf default, used by the four Stage 1
# scripts above) and the paired cluster bootstrap of stage2_preregistration.md §6. Outlier: stage2_labels.N_BOOT
# is 200, the entry-level reliability bootstrap of §2 ("200 replicates"), a different estimator with its own count.
N_BOOT = 2000


def cutoff_tag(cutoff: float | str = CUTOFF) -> str:
    """Filename tag of a pocket cutoff: ``cutoff_tag(5) == cutoff_tag(5.0) == cutoff_tag("5") == "5"``.

    A run folder names its files ``per_residue_core_5.csv``, ``residue_pair_core_4.npy``,
    ``pairwise_rmsd_core_all_5.npy``, and ``summary.json`` keys ``metrics[frame]`` by the same tag. This is
    ``pipeline._tag`` and ``stage2_labels._tag`` (both ``f"{cutoff:g}"``); a string is accepted so that a caller
    holding a ``CUT = "5"`` literal can drop it without a conversion.
    """
    return f"{float(cutoff):g}"


def rule_a(sf_ci_lo: float) -> bool:
    """Rule (a): the entry-bootstrap 2.5th percentile of S/F is above :data:`SF_LOWER`.

    An undefined CI (NaN, as ``floors.entry_bootstrap_sf`` returns when too few draws are defined) fails.
    """
    return bool(np.isfinite(sf_ci_lo) and sf_ci_lo > SF_LOWER)


def rule_b(n_moved_1p0: float) -> bool:
    """Rule (b): at least :data:`MIN_MOVED_1A` pocket residues have ``excess >= MARGIN`` Å.

    A missing count (NaN, e.g. a target whose residues are all undecidable) fails.
    """
    return bool(np.isfinite(n_moved_1p0) and n_moved_1p0 >= MIN_MOVED_1A)


def go_rule(sf_ci_lo: float, n_moved_1p0: float) -> bool:
    """The go/no-go rule: rule (a) and rule (b) both hold.

    Replaces ``set2_literature_table.go_rule`` (column ``go``) and the inline copy in
    ``set_comparison.target_row`` (``d["go"] = bool(np.isfinite(...) and ... >= MIN_MOVED_1A)``, column ``go``).
    """
    return rule_a(sf_ci_lo) and rule_b(n_moved_1p0)


def verdict_flags(sf_ci_lo: float, n_moved_1p0: float) -> tuple[bool, bool, bool]:
    """``(rule a, rule b, both)``.

    Replaces ``stage1_supplement.rule`` (columns ``rule_a``, ``rule_b``, ``rule_pass`` of
    ``reports/tables/s1sup_robustness.csv``).
    """
    a, b = rule_a(sf_ci_lo), rule_b(n_moved_1p0)
    return a, b, a and b


def verdict_reason(sf_ci_lo: float, n_moved_1p0: float) -> tuple[bool, str]:
    """``(pass, why it failed)``, the reason empty on a pass.

    Replaces ``final_verdicts.rule`` (columns ``poc_rule`` / ``poc_rule_why`` and ``same_form_rule`` /
    ``same_form_rule_why`` of ``reports/tables/stage1_verdicts.csv``), whose wording this keeps: an undefined CI
    reads "CI undefined", and a missing moved count is reported as 0.
    """
    a, b = rule_a(sf_ci_lo), rule_b(n_moved_1p0)
    why = []
    if not a:
        why.append(f"CI lower bound {sf_ci_lo:.2f} <= {SF_LOWER:g}" if np.isfinite(sf_ci_lo) else "CI undefined")
    if not b:
        n = int(n_moved_1p0) if np.isfinite(n_moved_1p0) else 0
        why.append(f"{n} moved at {MARGIN:g} Å < {MIN_MOVED_1A}")
    return a and b, "; ".join(why)


def verdict_label(sf_ci_lo: float, n_moved_1p0: float) -> tuple[bool, bool, bool, str]:
    """``(rule a, rule b, both, verdict text)``.

    Replaces ``expansion_compare.verdict``, whose wording this keeps, including the "≤" of the CI message and the
    unrounded moved count. Only element ``[2]`` is published: it is the ``rule_met`` column of
    ``reports/tables/exp_crystal_form.csv``. The other three go into ``expansion_compare.summary_rows``' first
    return value (as ``rule_a_ci_lower_gt_1``, ``rule_b_moved_1A_ge_3``, ``above_floor`` and ``verdict``), which
    ``expansion_compare.main`` discards, so no committed file carries them and the "≤" wording is unreachable
    today. Keeping it costs nothing and a caller that writes those rows gets the old text back.
    """
    a, b = rule_a(sf_ci_lo), rule_b(n_moved_1p0)
    why = []
    if not a:
        why.append(f"CI lower bound {sf_ci_lo:.2f} ≤ {SF_LOWER:g}" if np.isfinite(sf_ci_lo) else "CI undefined")
    if not b:
        why.append(f"{n_moved_1p0} moved at {MARGIN} Å")
    return a, b, a and b, "above floor" if a and b else "not above floor: " + "; ".join(why)


def diversity_ok(n_scaffolds, n_noise_pairs) -> bool:
    """The analysable filter: at least :data:`MIN_SCAFFOLDS` scaffold classes and :data:`MIN_NOISE_PAIRS` own
    noise pairs.

    A count that is ``None`` (what the set tables pass for a run with no ``summary.json``) or NaN fails. This is
    the boolean half of ``set1_litpcba_table.diversity``, ``set2_literature_table.analysable`` and the
    ``analysable`` key of ``set_comparison.target_row``; the two set tables word their reason text differently
    ("own noise pairs" vs "noise pairs"), so each keeps its own text next to this call.
    """
    return bool(n_scaffolds is not None and n_scaffolds >= MIN_SCAFFOLDS
                and n_noise_pairs is not None and n_noise_pairs >= MIN_NOISE_PAIRS)
