"""Crystal-form-matched floors for the three full-PDB runs first made in the pre-meeting extras (EXP_MAPK1, EXP_ESR1,
EXP_ABL1; commit b790736).

The shared helpers this script used to define (`Result`, `views`, `masks`, `sf_block`) now live in
`inducedfit.runs`, ported unchanged, and are re-exported below; a caller imports them from the package instead of
inserting `scripts/` into `sys.path`.

Reads finished result folders only. Setting throughout: core frame, 5 Å union pocket, all-atom pocket RMSD. The noise
floor is split by crystal form (space group): same entry (chain copies), same ligand in another entry of the same space
group, same ligand in another entry of a different space group (the cross-crystal-form floor). Each run is analysed on
all entries and on entries with resolution <= 2.5 Å.

Writes results/tables/exp_crystal_form.csv (S/F against crystal-form-matched floors, with CIs and moved counts), which
final_verdicts.py uses as a self-check.

Run: uv run python scripts/expansion_compare.py [--exp-root <results dir>]
     (--exp-root defaults to inducedfit.config.PATHS.results, i.e. $IFIT/results when IFIT is set)
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from inducedfit import floors, noise, rules, runs  # noqa: E402
from inducedfit.config import PATHS, require  # noqa: E402

TAB = PATHS.root / "results" / "tables"
CUT = rules.cutoff_tag()                   # "5": the pocket cutoff as summary.json and the file names spell it
MARGINS = runs.MARGINS                     # the 0.5 and 1.0 Å moved margins of the ported statistics

# target -> expansion folder. Spelled out, not taken from inducedfit.targets: this script is step 3 of the Stage 1
# regeneration order and the registry's verdicts file is written by step 4 (scripts/final_verdicts.py), so reading
# it here would be a backwards dependency.
TARGETS = {"MAPK1": "EXP_MAPK1", "ESR1": "EXP_ESR1", "ABL1": "EXP_ABL1"}

INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"
C1, C2 = "#2a78d6", "#eb6834"   # reference categorical slots 1-2 (validated adjacent pair)

log = logging.getLogger("expansion_compare")


# ------------------------------------------------------------------- loading, statistics and the pass rule
# All four were defined here and are now the library's, ported with the same arithmetic and the same constants
# (inducedfit.runs, inducedfit.rules): one result folder at the default setting (core frame, 5 Å union pocket,
# all-atom pocket RMSD), its two resolution views, the crystal-form pair masks, and S/F of one floor against one
# signal subset with its entry bootstrap and moved counts. They are re-exported under their old names so that a
# caller can import either this module or the package and get the same objects.
Result = runs.Result
views = runs.views
masks = runs.masks
sf_block = runs.sf_block
# (rule a, rule b, both, verdict text); the wording of the verdict column is kept in inducedfit.rules.
verdict = rules.verdict_label


def counts(res: Result, mk: dict) -> dict:
    sc = {noise.scaffold_class(s, c) for s, c in zip(res.units["scaffold"], res.units["comp_id"])}
    d = {"n_units": len(res.units), "n_entries": res.units["pdb_id"].nunique(), "n_scaffolds": len(sc),
         "n_space_groups": res.units["space_group"].nunique()}
    for k in ("noise_pooled", "noise_same_entry", "noise_same_ligand_same_sg", "noise_same_ligand_cross_sg",
              "signal_all", "signal_same_sg", "signal_cross_sg"):
        d[f"n_{k}"] = int((mk[k] & np.isfinite(res.v)).sum())
    return d


# ----------------------------------------------------------------------------- tables
def summary_rows(target: str, run: str, res_views: dict[str, Result], poc: pd.Series | None) -> tuple[list, list, list]:
    """``(per-view summary rows, per-comparison rows, per-noise-component rows)``.

    Only the second list is written (to ``results/tables/exp_crystal_form.csv``); :func:`main` discards the other
    two, so the ``rule_a_ci_lower_gt_1`` / ``rule_b_moved_1A_ge_3`` / ``above_floor`` / ``verdict`` columns and the
    noise-component medians below exist in memory only. The first list still carries the self-checks against the
    run's own ``summary.json``, which is why it is built at all.
    """
    srows, xrows, crows = [], [], []
    for vname, res in res_views.items():
        mk = masks(res)
        base = {"target": target, "run": run, "view": vname, **counts(res, mk)}
        # Standard floor. The pipeline's own moved calls are used on the full ensemble (they include the global-floor
        # fallback the baseline runs were made with); subsets are recomputed with the target's own floor only.
        std = sf_block(res, mk["noise_pooled"], mk["signal_all"], use_pipeline_moved=res.is_full)
        a, b, above, why = verdict(std["sf_boot_p025"], std["n_moved_1"])
        row = {**base, "noise_median": std["floor"], "signal_median": std["signal_median"], "sf": std["sf"],
               "sf_boot_p025": std["sf_boot_p025"], "sf_boot_p975": std["sf_boot_p975"],
               "frac_boot_undefined": std["frac_boot_undefined"], "n_noise_entries": std["n_noise_entries"],
               "n_pocket": std["n_pocket"], "n_moved_0p5": std["n_moved_0p5"], "n_moved_1p0": std["n_moved_1"],
               "rule_a_ci_lower_gt_1": a, "rule_b_moved_1A_ge_3": b, "above_floor": above, "verdict": why}
        if poc is not None:
            row.update({"poc_sf": poc.sf, "poc_sf_boot_p025": poc.sf_boot_p025, "poc_n_moved_1p0": poc.n_moved_1p0,
                        "poc_above_floor": bool(poc.above_floor), "poc_verdict": poc.verdict,
                        "verdict_changed": bool(poc.above_floor) != above})
        if res.is_full:   # self-check against the pipeline's summary.json
            s = res.summary["metrics"]["core"][CUT]
            if s["signal_to_floor_source"]["all"] == "target":
                assert abs(s["signal_to_floor"]["all"] - std["sf"]) < 1e-9, (target, run, s["signal_to_floor"]["all"])
            if not any(src == "global" for src in s["floor_source_counts"]):
                _, re = floors.moved_counts(res.RP, res.pairs, res.residues, margins=MARGINS)
                assert re[1.0] == std["n_moved_1"] and re[0.5] == std["n_moved_0p5"], (target, run, re)
        srows.append(row)

        comps = [
            ("standard", "pooled noise (same entry + same ligand)", "noise_pooled", "all", "signal_all"),
            ("standard_vs_same_sg_signal", "pooled noise", "noise_pooled", "same space group", "signal_same_sg"),
            ("cross_form_floor_all_signal", "same ligand, other entry, other space group", "noise_same_ligand_cross_sg",
             "all", "signal_all"),
            ("cross_form_floor_same_sg_signal", "same ligand, other space group", "noise_same_ligand_cross_sg",
             "same space group", "signal_same_sg"),
            ("like_for_like_cross_form", "same ligand, other space group", "noise_same_ligand_cross_sg",
             "other space group", "signal_cross_sg"),
            ("like_for_like_same_form", "same entry + same ligand same space group", "noise_same_sg",
             "same space group", "signal_same_sg"),
        ]
        for key, fdef, fm, sdef, sm in comps:
            r = sf_block(res, mk[fm], mk[sm])
            xrows.append({"target": target, "run": run, "view": vname, "comparison": key, "floor_def": fdef,
                          "signal_def": sdef, "n_noise_pairs": r["n_noise_pairs"],
                          "n_noise_entries": r["n_noise_entries"], "floor_median": r["floor"],
                          "n_signal_pairs": r["n_signal_pairs"], "signal_median": r["signal_median"], "sf": r["sf"],
                          "sf_boot_p025": r["sf_boot_p025"], "sf_boot_p975": r["sf_boot_p975"],
                          "frac_boot_undefined": r["frac_boot_undefined"], "n_moved_0p5": r["n_moved_0p5"],
                          "n_moved_1p0": r["n_moved_1"], "n_pocket": r["n_pocket"],
                          "rule_met": verdict(r["sf_boot_p025"], r["n_moved_1"])[2]})

        v = res.v
        ent = res.units["pdb_id"].to_numpy(object)
        pi, pj = res.pairs["i"].to_numpy(int), res.pairs["j"].to_numpy(int)
        for comp in ("noise_same_entry", "noise_same_ligand_same_sg", "noise_same_ligand_cross_sg",
                     "signal_same_sg", "signal_cross_sg"):
            m = mk[comp] & np.isfinite(v)
            crows.append({"target": target, "run": run, "view": vname, "component": comp, "n_pairs": int(m.sum()),
                          "n_entries": len(set(ent[pi[m]]) | set(ent[pj[m]])),
                          "median": float(np.median(v[m])) if m.any() else np.nan,
                          "p95": float(np.percentile(v[m], 95)) if m.sum() >= 3 else np.nan})
    return srows, xrows, crows


# ----------------------------------------------------------------------------- figures
def _style():
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9.5, "axes.edgecolor": AXIS,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK,
                         "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE})


# ----------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp-root", type=Path, default=PATHS.results, help=f"default: {PATHS.results}")
    ap.add_argument("--out", type=Path, default=TAB / "exp_crystal_form.csv")
    args = ap.parse_args(argv)
    require(args.exp_root, "exp_root")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    xrows = []
    for t, exp_name in TARGETS.items():
        folder = args.exp_root / exp_name
        if not (folder / "summary.json").is_file():
            log.warning("%s: %s missing, skipped", t, folder)
            continue
        _, x, _ = summary_rows(t, "expansion", views(Result(folder)), None)
        xrows += x
    xf = pd.DataFrame(xrows)
    if len(xf):
        xf.to_csv(args.out, index=False, float_format="%.4g")
        log.info("wrote %s (%d rows)", args.out, len(xf))
        with pd.option_context("display.width", 250, "display.max_columns", 40):
            print(xf[["target", "view", "comparison", "n_noise_pairs", "n_signal_pairs", "sf", "sf_boot_p025",
                      "sf_boot_p975", "n_moved_1p0", "rule_met"]].to_string(index=False))


if __name__ == "__main__":
    main()
