"""Stage 1 final verdicts: one row per analysable target of both sets (Phase 5).

Two rules, one confound flag, one final class per target. Setting for every number: core frame, 5 Å union pocket,
all-atom pocket RMSD.

* **PoC rule** (post hoc, unchanged since the PoC, commit bf20d54): (a) entry-bootstrap 2.5th percentile of S/F > 1 and
  (b) >= 3 pocket residues moved at a 1.0 Å margin (excess = signal p90 - floor p95 >= 1.0 Å). Pooled floor
  (same entry + same ligand), all different-scaffold signal pairs. Numbers are read from cmp_targets.csv.
* **Same-crystal-form rule**: the same two conditions on the like-for-like same-form comparison, i.e. floor = same
  entry + same ligand in the same space group, signal = different scaffold in the same space group. The S/F and its
  CI are read from cmp_targets.csv (sf_same_form*); the moved count is recomputed here from the result folder with
  floors.moved_counts on the same two pair masks (the like_for_like_same_form comparison of expansion_compare.py;
  self-checked against exp_crystal_form.csv for MAPK1, ESR1, ABL1).
* **Confound flag**: "yes" if annotation_check.csv calls the target confounded ("yes ..."), or if an earlier report
  documents a confound for a target the annotation check did not cover (KNOWN_CONFOUNDS, cited). Also flagged:
  a thin floor (< 10 pooled noise pairs, or < 10 same-form noise pairs).
* Context only (no rule): how many floor pairs are chain copies of one entry vs the same ligand in different entries,
  and S/F against the different-entry same-ligand floor alone (no CI; NaN if < 3 such pairs).
* **Final class**: "clear pass" (both rules pass, no flag), "pass, flagged" (PoC rule passes, but the same-form rule
  fails or a flag is set), "not above floor" (PoC rule fails).

Writes reports/tables/stage1_verdicts.csv and reports/fig/stage1_verdicts.png.

Run: uv run python scripts/final_verdicts.py [--results $IFIT/results]
     (every path defaults to inducedfit.config.PATHS, i.e. $IFIT when it is set)
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd

from inducedfit import floors, noise, rules, runs
from inducedfit.config import PATHS, require

ROOT = PATHS.root
TAB = ROOT / "results" / "tables"
THIN_FLOOR = 10  # noise pairs

CLEAR, FLAGGED, NOT_ABOVE = "clear pass", "pass, flagged", "not above floor"

# Confounds documented in earlier reports for targets the annotation check did not cover (no literature residue
# list), and the context notes: curated in data/ref/curation/ (provenance in data/ref/SOURCES.md), cited and not
# re-measured. Targets in neither file and not in annotation_check.csv carry no known confound, but were checked less.
CONFOUNDS_CSV = ROOT / "data" / "ref" / "curation" / "verdict_confounds.csv"
NOTES_CSV = ROOT / "data" / "ref" / "curation" / "verdict_notes.csv"


def load_curation(path: Path, column: str) -> dict[str, str]:
    """``{target: text}`` of a curation table, in its row order (read as text, so no cell becomes NaN)."""
    with open(path, newline="") as fh:
        return {r["target"]: r[column] for r in csv.DictReader(fh)}


KNOWN_CONFOUNDS = load_curation(CONFOUNDS_CSV, "confound")
# Context notes (not flags): things the reader should know when reading the verdict.
NOTES = load_curation(NOTES_CSV, "note")

# The go/no-go rule on one comparison: (pass, reason if it fails). The one definition is inducedfit.rules, which
# keeps this wording ("CI lower bound ... <= 1", "... moved at 1 Å < 3", "CI undefined").
rule = rules.verdict_reason


def confound_from_annotation(text) -> bool:
    """annotation_check.csv `confounded` column: only a "yes ..." verdict counts as a confound."""
    return isinstance(text, str) and text.strip().lower().startswith("yes")


def final_class(poc_pass: bool, same_form_pass: bool, confounded: bool, thin_floor: bool) -> str:
    if not poc_pass:
        return NOT_ABOVE
    if same_form_pass and not confounded and not thin_floor:
        return CLEAR
    return FLAGGED


def same_form_moved(folder: Path) -> dict:
    """Like-for-like same-form moved counts (same-SG floor vs same-SG signal) at 0.5 and 1.0 Å."""
    res = runs.Result(folder)
    mk = runs.masks(res)
    _, counts = floors.moved_counts(res.RP, res.pairs, res.residues, noise_mask=mk["noise_same_sg"],
                                    signal_mask=mk["signal_same_sg"], margins=(0.5, 1.0))
    # context (not a rule): floor composition, and the floor from same-ligand pairs in different entries only
    t = res.pairs["pair_type"].to_numpy(object)
    v = res.v
    ok = np.isfinite(v)
    cross = (t == noise.SAME_LIGAND) & ok
    sig = (t == noise.SIGNAL) & ok
    f_cross = float(np.median(v[cross])) if cross.sum() >= noise.MIN_NOISE_PAIRS else np.nan
    return {"n_pocket": len(res.residues), "n_moved_0p5_same_form": counts[0.5],
            "n_moved_1p0_same_form": counts[1.0],
            "n_floor_same_entry": int(((t == noise.SAME_ENTRY) & ok).sum()), "n_floor_cross_entry": int(cross.sum()),
            "floor_median_cross_entry": f_cross,
            "sf_cross_entry_floor": float(np.median(v[sig])) / f_cross if np.isfinite(f_cross) and f_cross > 0
            else np.nan}


def build(cmp: pd.DataFrame, ann: pd.DataFrame, moved_sf: dict[str, dict]) -> pd.DataFrame:
    ann = ann.set_index("target")
    rows = []
    for r in cmp.itertuples(index=False):
        t = r.target
        m = moved_sf[t]
        poc_pass, poc_why = rule(r.sf_boot_p025, r.n_moved_1p0)
        sf_pass, sf_why = rule(r.sf_same_form_p025, m["n_moved_1p0_same_form"])
        if t in ann.index:
            conf_text = str(ann.at[t, "confounded"])
            conf = confound_from_annotation(conf_text)
            conf_src = "annotation_check.csv"
            recall = ann.at[t, "recall"]
            moved_sg_fullfloor = ann.at[t, "pocket_moved_same_sg"]
        else:
            conf = t in KNOWN_CONFOUNDS
            conf_text = ("yes: " + KNOWN_CONFOUNDS[t]) if conf else "none known (no annotation check)"
            conf_src = "earlier report" if conf else "none"
            recall, moved_sg_fullfloor = np.nan, np.nan
        thin = []
        if r.n_noise_pairs < THIN_FLOOR:
            thin.append(f"{r.n_noise_pairs} pooled noise pairs")
        if r.n_noise_same_form < THIN_FLOOR:
            thin.append(f"{r.n_noise_same_form} same-form noise pairs")
        cls = final_class(poc_pass, sf_pass, conf, bool(thin))
        why = []
        if not poc_pass:
            why.append("PoC rule: " + poc_why)
            if sf_pass:
                why.append("passes the same-form rule only")
        else:
            if not sf_pass:
                why.append("same-form rule: " + sf_why)
            if conf:
                why.append("confound: " + conf_text)
            if thin:
                why.append("thin floor: " + ", ".join(thin))
        role = "kinase reference" if r.set_role == "kinase_reference" else ""
        rows.append({
            "set": "LIT-PCBA" if r.set == "litpcba" else "literature", "set_role": r.set_role, "target": t,
            "folder": r.folder, "family": r.family_group, "n_units": r.n_units, "n_entries": r.n_entries,
            "n_scaffolds": r.n_scaffolds, "n_space_groups": r.n_space_groups, "n_pocket": m["n_pocket"],
            "n_noise_pairs": r.n_noise_pairs, "floor_median": r.noise_median, "signal_median": r.signal_median,
            "signal_minus_floor": r.signal_median - r.noise_median,
            "sf": r.sf, "sf_ci_lo": r.sf_boot_p025, "sf_ci_hi": r.sf_boot_p975,
            "n_moved_0p5": r.n_moved_0p5, "n_moved_1p0": r.n_moved_1p0,
            "poc_rule": "pass" if poc_pass else "fail", "poc_rule_why": poc_why,
            "n_noise_same_form": r.n_noise_same_form, "n_signal_same_form": r.n_signal_same_form,
            "floor_same_form": r.floor_same_form, "signal_same_form": r.signal_same_form,
            "sf_same_form": r.sf_same_form, "sf_same_form_ci_lo": r.sf_same_form_p025,
            "sf_same_form_ci_hi": r.sf_same_form_p975,
            "n_moved_0p5_same_form": m["n_moved_0p5_same_form"], "n_moved_1p0_same_form": m["n_moved_1p0_same_form"],
            "same_form_rule": "pass" if sf_pass else "fail", "same_form_rule_why": sf_why,
            "n_floor_same_entry": m.get("n_floor_same_entry", np.nan),
            "n_floor_cross_entry": m.get("n_floor_cross_entry", np.nan),
            "floor_median_cross_entry": m.get("floor_median_cross_entry", np.nan),
            "sf_cross_entry_floor": m.get("sf_cross_entry_floor", np.nan),
            "pocket_moved_same_sg_fullfloor": moved_sg_fullfloor, "annotation_recall": recall,
            "confounded": conf, "confound_source": conf_src, "confound_detail": conf_text,
            "thin_floor": bool(thin), "hires_rule": ("pass" if r.hires_go else "fail") if r.hires_analysable
            else "not analysable",
            "final_class": cls, "final_why": "; ".join(why), "note": "; ".join(x for x in (role, NOTES.get(t, "")) if x),
        })
    order = {CLEAR: 0, FLAGGED: 1, NOT_ABOVE: 2}
    out = pd.DataFrame(rows)
    out["_o"] = out["final_class"].map(order)
    return out.sort_values(["_o", "sf_ci_lo"], ascending=[True, False]).drop(columns="_o").reset_index(drop=True)


# status colours, always with a text label
C_CLASS = {CLEAR: "#0ca30c", FLAGGED: "#fab219", NOT_ABOVE: "#898781"}
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e1e0d9", "#fcfcfb"
XLIM = (0.4, 20.0)


def figure(t: pd.DataFrame, out: Path) -> None:
    """Per target: pooled S/F with CI (dot) and same-form S/F with CI (open diamond), coloured by final class."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(t)
    fig, ax = plt.subplots(figsize=(9.5, 0.36 * n + 1.6), facecolor=SURFACE)
    ax.set_clip_on(False)
    ax.set_facecolor(SURFACE)
    ys = np.arange(n)[::-1]
    for y, r in zip(ys, t.itertuples()):
        c = C_CLASS[r.final_class]
        for dy, lo, hi, est, mk, fill in ((0.14, r.sf_ci_lo, r.sf_ci_hi, r.sf, "o", c),
                                          (-0.14, r.sf_same_form_ci_lo, r.sf_same_form_ci_hi, r.sf_same_form, "D",
                                           SURFACE)):
            if not np.isfinite(est):
                continue
            ax.plot([max(lo, XLIM[0]), min(hi, XLIM[1])], [y + dy] * 2, color=c, lw=2, solid_capstyle="round",
                    zorder=2)
            ax.plot([min(est, XLIM[1])], [y + dy], mk, ms=7, mfc=fill, mec=c, mew=1.6, zorder=3)
        lab = f"{r.target}" + (" (kin.)" if r.set_role == "kinase_reference" else "")
        ax.text(XLIM[0] * 0.93, y, lab, ha="right", va="center", fontsize=9, color=INK)
        ax.text(XLIM[1] * 1.08, y, f"{r.final_class}  ·  {int(r.n_moved_1p0)} / {int(r.n_moved_1p0_same_form)} moved",
                ha="left", va="center", fontsize=8.5, color=INK2)
    ax.axvline(1.0, color=INK2, lw=1, zorder=1)
    ax.set_xscale("log")
    ax.set_xlim(*XLIM)
    ax.set_xticks([0.5, 1, 2, 5, 10, 20])
    ax.set_xticklabels(["0.5", "1", "2", "5", "10", "20"])
    ax.set_yticks([])
    ax.set_ylim(-0.7, n - 0.3)
    ax.grid(axis="x", color=GRID, lw=0.8)
    for sp in ("left", "right", "top"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.set_xlabel("S/F = median signal pocket RMSD / median noise pocket RMSD (log scale; 1 = no effect)",
                  color=INK2, fontsize=9)
    h = 0.36 * n + 1.6
    fig.text(0.02, 1 - 0.25 / h, "Stage 1 verdicts: S/F with 95% entry-bootstrap CI, pooled floor (dot) and "
             "same-crystal-form floor (diamond)", ha="left", va="top", fontsize=10.5, color=INK)
    handles = [plt.Line2D([], [], color=C_CLASS[k], marker="o", lw=2, label=k) for k in (CLEAR, FLAGGED, NOT_ABOVE)]
    handles += [plt.Line2D([], [], color=INK2, marker="o", lw=0, label="pooled floor"),
                plt.Line2D([], [], color=INK2, marker="D", mfc=SURFACE, lw=0, label="same-crystal-form floor")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.02, 1 - 0.55 / h), ncol=5, frameon=False,
               fontsize=8.5)
    ax.text(XLIM[1] * 1.08, n - 0.35, "final class · moved at 1 Å (pooled / same-form)", ha="left", va="bottom",
            fontsize=8, color=INK2)
    fig.subplots_adjust(left=0.16, right=0.66, top=1 - 1.15 / h, bottom=0.55 / h)
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", type=Path, default=PATHS.results, help=f"default: {PATHS.results}")
    ap.add_argument("--tables", type=Path, default=TAB, help=f"input tables read here; default: {TAB}")
    ap.add_argument("--out", type=Path, default=TAB / "stage1_verdicts.csv")
    ap.add_argument("--fig", type=Path, default=ROOT / "results" / "fig" / "stage1_verdicts.png")
    a = ap.parse_args()
    require(a.results, "results")
    cmp = pd.read_csv(a.tables / "cmp_targets.csv")
    cmp = cmp[cmp["analysable"].astype(bool)].reset_index(drop=True)
    ann = pd.read_csv(a.tables / "annotation_check.csv")
    moved_sf = {}
    for t, folder in zip(cmp["target"], cmp["folder"]):
        moved_sf[t] = same_form_moved(a.results / folder)
        print(f"{t:11s} same-form moved 0.5/1.0 Å: {moved_sf[t]['n_moved_0p5_same_form']}/"
              f"{moved_sf[t]['n_moved_1p0_same_form']}", flush=True)
    # self-check against the expansion analysis (same masks, same function)
    xf = pd.read_csv(a.tables / "exp_crystal_form.csv")
    xf = xf[(xf["run"] == "expansion") & (xf["view"] == "all") & (xf["comparison"] == "like_for_like_same_form")]
    for row in xf.itertuples():
        got = moved_sf[row.target]["n_moved_1p0_same_form"]
        assert got == row.n_moved_1p0, (row.target, got, row.n_moved_1p0)
    out = build(cmp, ann, moved_sf)
    out.to_csv(a.out, index=False)
    figure(out, a.fig)
    print(out[["set", "target", "sf", "sf_ci_lo", "n_moved_1p0", "poc_rule", "sf_same_form", "sf_same_form_ci_lo",
               "n_moved_1p0_same_form", "same_form_rule", "confounded", "thin_floor", "final_class"]].to_string())
    print(out["final_class"].value_counts().to_string())
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
