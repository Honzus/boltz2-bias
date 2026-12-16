"""Compare the two target sets: literature-mined (+ kinase references) vs LIT-PCBA (Phase 4, Part 4 of the plan).

Every analysable target of both sets is measured the same way, from its finished result folder only. Setting for
every number: core frame, 5 Å union pocket, all-atom pocket RMSD.

Per target (reports/tables/cmp_targets.csv):
  * S/F = median signal / median pooled noise, with the entry-bootstrap 95% CI (floors.entry_bootstrap_sf, 2000 draws,
    seed 0); signal and floor medians; the pocket-level floor p95.
  * same-crystal-form S/F: floor = same entry + same ligand in the same space group; signal = different scaffold in
    the same space group (the like_for_like_same_form comparison of scripts/expansion_compare.py).
  * moved residues at a 0.5 and 1.0 Å margin (excess = signal_p90 - floor_p95, per_residue_core_5.csv), go/no-go.
  * rarefied stats at n_sub = 10 (summary.json metrics.core["5"].rarefied: median over 200 draws of the number of
    moved residues, 0.5 Å rule against the full-ensemble floor, and of the largest signal pocket RMSD).
  * volume |dV| and contact Jaccard distance, signal (different scaffold) vs noise (pooled), from pocket_extras.
  * share of pocket residues with disorder_switch / ligand_linked (disorder_5.csv); median resolution; family; set.
  * the same S/F, same-form S/F, moved counts and rarefied stats on units with resolution <= 2.5 Å only (hires_*).
Self-checks: S/F equals summary.json signal_to_floor["all"] (all targets here use their own floor); the re-computed
rarefied stats on the full ensemble are compared with summary.json (difference stored, warned if non-zero).

Set tests (reports/tables/cmp_tests.csv): literature (a) vs LIT-PCBA (b), Mann-Whitney U (two-sided) and Cliff's delta
with a bootstrap CI over targets (2000 draws, seed 0), for: main (all analysable targets), control_ensemble_size,
control_res_le_2.5, control_no_kinase_ref, control_one_per_family; plus context rows.

Figures: reports/fig/cmp_sf_forest.png, cmp_metrics.png, cmp_controls.png. Section (written by hand from these tables): reports/sections/set_comparison.md.

Run: uv run python scripts/set_comparison.py [--results $IFIT/results] [--tables reports/tables] [--from-table]
     (--results defaults to inducedfit.config.PATHS.results, i.e. $IFIT/results when IFIT is set;
      --from-table re-uses reports/tables/cmp_targets.csv and only redoes tests, figures and the section)
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from inducedfit import floors, noise, rules, runs, setcompare  # noqa: E402
from inducedfit.config import PATHS, require  # noqa: E402
from inducedfit.pipeline import _rarefied  # noqa: E402

ROOT = PATHS.root
TAB, FIG = ROOT / "results" / "tables", ROOT / "results" / "fig"
CUT, N_BOOT, SEED, MAX_RES = rules.cutoff_tag(), rules.N_BOOT, rules.STAGE1_SEED, rules.MAX_RES
N_SUB, N_DRAWS = 10, 200
MIN_SCAFFOLDS, MIN_NOISE_PAIRS = rules.MIN_SCAFFOLDS, rules.MIN_NOISE_PAIRS
# Plot style, as in scripts/expansion_compare.py and scripts/stage1_supplement.py (each figure script holds it).
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"
C1, C2 = "#2a78d6", "#eb6834"   # reference categorical slots 1-2 (validated adjacent pair)
SET_COLOR = {"litpcba": C1, "literature": C2}
SET_LABEL = {"litpcba": "LIT-PCBA", "literature": "Literature"}

# LIT-PCBA targets have no family column anywhere; family groups use the literature table's vocabulary. Curated in
# data/ref/curation/litpcba_family.csv (provenance in data/ref/SOURCES.md), and not read from inducedfit.targets:
# that registry's family column comes from cmp_targets.csv, which this script writes.
LITPCBA_FAMILY_CSV = ROOT / "data" / "ref" / "curation" / "litpcba_family.csv"


def load_litpcba_family(path: Path = LITPCBA_FAMILY_CSV) -> dict[str, str]:
    """``{target: family group}`` for the LIT-PCBA target sites."""
    with open(path, newline="") as fh:
        return {r["target"]: r["family_group"] for r in csv.DictReader(fh)}


LITPCBA_FAMILY = load_litpcba_family()

# (metric column, plain label, floor shown as) for the set tests
MAIN_METRICS = [("sf", "S/F (pooled floor)"), ("sf_same_form", "S/F (same-crystal-form floor)"),
                ("rar_n_moved", "moved residues, rarefied to 10 units"),
                ("rar_signal_max", "largest signal pocket RMSD (Å), rarefied to 10 units")]
CONTEXT_METRICS = [("n_units", "units (chains with a ligand at the site)"),
                   ("median_resolution", "median resolution (Å)"),
                   ("n_moved_1p0", "moved residues at 1.0 Å, full ensemble"),
                   ("vol_ratio", "pocket volume |dV| median, signal / noise"),
                   ("jac_ratio", "contact Jaccard distance median, signal / noise"),
                   ("frac_disorder_switch", "share of pocket residues that switch order/disorder"),
                   ("frac_ligand_linked", "share of pocket residues whose disorder follows the chemotype")]

SHORT = {"sf": "S/F, pooled floor", "sf_same_form": "S/F, same-crystal-form floor",
         "rar_n_moved": "moved residues\n(rarefied to 10 units)",
         "rar_signal_max": "largest signal RMSD, Å\n(rarefied to 10 units)"}

log = logging.getLogger("set_comparison")


# ----------------------------------------------------------------------------- per target
def target_list(tab: Path) -> pd.DataFrame:
    """Analysable targets of both sets with set, role and family group."""
    s1 = pd.read_csv(tab / "set1_litpcba_runs.csv")
    s2 = pd.read_csv(tab / "set2_literature_runs.csv")
    lit = pd.read_csv(ROOT / "data" / "ref" / "literature_targets.csv").set_index("name")
    a = s1[s1["analysable"].astype(bool)][["target", "folder", "uniprot"]].copy()
    a["set"], a["set_role"] = "litpcba", "litpcba"
    a["family_group"] = a["target"].map(LITPCBA_FAMILY)
    b = s2[s2["analysable"].astype(bool)][["target", "folder", "uniprot", "set_role"]].copy()
    b["set"] = "literature"
    b["family_group"] = [lit.loc[t, "family_group"] if t in lit.index else "protein kinase" for t in b["target"]]
    out = pd.concat([a, b], ignore_index=True)
    assert out["family_group"].notna().all(), out[out["family_group"].isna()]
    return out


def bootstrap_block(res: "runs.Result", nm: np.ndarray, sm: np.ndarray) -> dict:
    return floors.entry_bootstrap_sf(res.units["pdb_id"].to_numpy(object), res.pairs["i"].to_numpy(int),
                                     res.pairs["j"].to_numpy(int), res.v, nm, sm, n_boot=N_BOOT, seed=SEED)


def rarefied(res: "runs.Result", floor_p95: np.ndarray) -> dict:
    """``pipeline._rarefied`` on this (possibly subset) result, own floor only (no global fallback)."""
    r = _rarefied(res.units, res.M, res.RP, res.residues, N_SUB, N_DRAWS, SEED, floor=floor_p95)
    get = lambda k, q: (r[k] or {}).get(q, np.nan)  # noqa: E731
    return {"rar_n_sub": r["n_sub"], "rar_undersampled": r["undersampled"],
            "rar_n_moved": get("n_moved", "median"), "rar_n_moved_p05": get("n_moved", "p05"),
            "rar_n_moved_p95": get("n_moved", "p95"), "rar_signal_max": get("signal_max_rmsd_all", "median"),
            "rar_signal_max_p05": get("signal_max_rmsd_all", "p05"),
            "rar_signal_max_p95": get("signal_max_rmsd_all", "p95")}


def view_stats(res: "runs.Result", *, full: bool) -> dict:
    """S/F + CI, same-form S/F + CI, moved counts, pocket floor p95 and rarefied stats of one view."""
    mk = runs.masks(res)
    v = res.v
    ok = np.isfinite(v)
    sc = {noise.scaffold_class(s, c) for s, c in zip(res.units["scaffold"], res.units["comp_id"])}
    n_noise = int((mk["noise_pooled"] & ok).sum())
    std = bootstrap_block(res, mk["noise_pooled"], mk["signal_all"])
    sf_ = bootstrap_block(res, mk["noise_same_sg"], mk["signal_same_sg"])
    if full:   # the pipeline's own per-residue calls
        per_res = res.per_res
    else:
        per_res, _ = floors.moved_counts(res.RP, res.pairs, res.residues)
    ex = per_res["excess"].to_numpy(float)
    ex = ex[np.isfinite(ex)]
    noise_v = v[mk["noise_pooled"] & ok]
    d = {"n_units": len(res.units), "n_entries": res.units["pdb_id"].nunique(), "n_scaffolds": len(sc),
         "n_space_groups": res.units["space_group"].nunique(), "n_noise_pairs": n_noise,
         "analysable": rules.diversity_ok(len(sc), n_noise),
         "noise_median": std["floor"], "floor_p95": float(np.percentile(noise_v, 95)) if len(noise_v) >= 3 else np.nan,
         "signal_median": std["signal_median"], "sf": std["sf"], "sf_boot_p025": std["sf_boot_p025"],
         "sf_boot_p975": std["sf_boot_p975"],
         "n_noise_same_form": sf_["n_noise_pairs"], "n_signal_same_form": sf_["n_signal_pairs"],
         "floor_same_form": sf_["floor"], "signal_same_form": sf_["signal_median"], "sf_same_form": sf_["sf"],
         "sf_same_form_p025": sf_["sf_boot_p025"], "sf_same_form_p975": sf_["sf_boot_p975"],
         "n_moved_0p5": int((ex >= 0.5).sum()), "n_moved_1p0": int((ex >= 1.0).sum())}
    d["go"] = rules.go_rule(d["sf_boot_p025"], d["n_moved_1p0"])
    d.update(rarefied(res, per_res["floor_p95"].to_numpy(float)))
    return d


def extras(folder: Path) -> dict:
    """Volume, contact and disorder summaries written by scripts/pocket_extras.py."""
    d: dict = {}
    vs = folder / "volume_summary.json"
    if vs.is_file():
        j = json.loads(vs.read_text())["abs_dV_by_pair_type"]
        d.update({"vol_noise_median": j["noise_pooled"]["median"], "vol_signal_median": j["diff_scaffold"]["median"],
                  "vol_noise_p95": j["noise_pooled"]["p95"], "vol_signal_p95": j["diff_scaffold"]["p95"]})
        d["vol_ratio"] = d["vol_signal_median"] / d["vol_noise_median"] if d["vol_noise_median"] else np.nan
    cs = folder / "contacts_summary.json"
    if cs.is_file():
        j = json.loads(cs.read_text())["jaccard_residue"]
        d.update({"jac_noise_median": j["noise_median"], "jac_signal_median": j["signal_median"],
                  "jac_noise_p95": j["noise_p95"], "jac_signal_p90": j["signal_p90"]})
        d["jac_ratio"] = d["jac_signal_median"] / d["jac_noise_median"] if d["jac_noise_median"] else np.nan
    ds = folder / f"disorder_{CUT}.csv"
    if ds.is_file():
        t = pd.read_csv(ds)
        d.update({"n_disorder_residues": len(t),
                  "frac_disorder_switch": float(t["disorder_switch"].astype(bool).mean()) if len(t) else np.nan,
                  "frac_ligand_linked": float(t["ligand_linked"].astype(bool).mean()) if len(t) else np.nan})
    return d


def target_row(meta: pd.Series, results: Path) -> dict:
    folder = results / meta["folder"]
    res = runs.Result(folder)
    s = res.summary["metrics"]["core"][CUT]
    row = {**meta.to_dict()}
    full = view_stats(res, full=True)
    # self-check 1: S/F equals the pipeline's signal_to_floor for own-floor targets
    assert s["signal_to_floor_source"]["all"] == "target", (meta["target"], s["signal_to_floor_source"])
    assert abs(s["signal_to_floor"]["all"] - full["sf"]) < 1e-9, (meta["target"], s["signal_to_floor"]["all"])
    # self-check 2: re-computed rarefied stats vs summary.json
    rs = s["rarefied"]
    diff_moved = abs(full["rar_n_moved"] - rs["n_moved"]["median"])
    diff_max = abs(full["rar_signal_max"] - rs["signal_max_rmsd_all"]["median"])
    if diff_moved > 0 or diff_max > 1e-6:
        log.warning("%s: re-computed rarefied stats differ from summary.json (n_moved %.2f, max %.2g)",
                    meta["target"], diff_moved, diff_max)
    # the table reports the pipeline's own numbers
    full.update({"rar_n_moved": rs["n_moved"]["median"], "rar_n_moved_p05": rs["n_moved"]["p05"],
                 "rar_n_moved_p95": rs["n_moved"]["p95"], "rar_signal_max": rs["signal_max_rmsd_all"]["median"],
                 "rar_signal_max_p05": rs["signal_max_rmsd_all"]["p05"],
                 "rar_signal_max_p95": rs["signal_max_rmsd_all"]["p95"], "rar_n_sub": rs["n_sub"],
                 "rar_undersampled": rs["undersampled"]})
    row.update(full)
    row["rar_selfcheck_diff_n_moved"], row["rar_selfcheck_diff_signal_max"] = diff_moved, diff_max
    resol = res.units["resolution"].to_numpy(float)
    row["median_resolution"] = float(np.nanmedian(resol))
    row["frac_units_le_2p5"] = float(np.mean(resol <= MAX_RES))
    hi = np.flatnonzero(resol <= MAX_RES)
    if len(hi) >= 2:
        h = view_stats(res.subset(hi), full=False)
        row.update({f"hires_{k}": v for k, v in h.items()})
    else:
        row["hires_n_units"], row["hires_analysable"] = len(hi), False
    row.update(extras(folder))
    log.info("%s: S/F %.2f [%.2f, %.2f], floor %.2f Å; same-form %.2f; moved@1 %d; hires units %s",
             meta["target"], row["sf"], row["sf_boot_p025"], row["sf_boot_p975"], row["noise_median"],
             row["sf_same_form"], row["n_moved_1p0"], row.get("hires_n_units"))
    return row


# ----------------------------------------------------------------------------- set tests
def tests_table(t: pd.DataFrame) -> pd.DataFrame:
    rows = []

    def add(analysis: str, desc: str, df: pd.DataFrame, metric: str, label: str, col: str | None = None):
        col = col or metric
        a = df.loc[df["set"] == "literature", col]
        b = df.loc[df["set"] == "litpcba", col]
        r = setcompare.compare(a, b, n_boot=N_BOOT, seed=SEED)
        sep = setcompare.separation(r["delta_ci_lo"], r["delta_ci_hi"])
        sep = {"a higher": "literature higher", "b higher": "LIT-PCBA higher"}.get(sep, sep)
        rows.append({"analysis": analysis, "subset": desc, "metric": metric, "metric_label": label,
                     "n_literature": r["n_a"], "n_litpcba": r["n_b"], "median_literature": r["median_a"],
                     "median_litpcba": r["median_b"], "mw_u": r["mw_u"], "mw_p": r["mw_p"],
                     "cliffs_delta": r["cliffs_delta"], "delta_ci_lo": r["delta_ci_lo"],
                     "delta_ci_hi": r["delta_ci_hi"], "separation": sep,
                     "literature_targets": ";".join(df.loc[(df["set"] == "literature") & df[col].notna(), "target"]),
                     "litpcba_targets": ";".join(df.loc[(df["set"] == "litpcba") & df[col].notna(), "target"])})

    for m, lab in MAIN_METRICS:
        add("main", "all analysable targets", t, m, lab)
    add("control_ensemble_size", "all analysable targets; full ensemble (not rarefied), for contrast",
        t, "n_moved_0p5", "moved residues at 0.5 Å, full ensemble (same rule as the rarefied count)")
    add("control_ensemble_size", "all analysable targets", t, "n_units", "units")
    for m, lab in (("rar_n_moved", MAIN_METRICS[2][1]), ("rar_signal_max", MAIN_METRICS[3][1])):
        add("control_ensemble_size", "all analysable targets; rarefied to 10 units", t, m, lab)
    hi = t[t["hires_analysable"].fillna(False).astype(bool)]
    for m, lab in MAIN_METRICS:
        add(f"control_res_le_{MAX_RES:g}", f"units <= {MAX_RES:g} Å; targets still analysable", hi, m, lab,
            col=f"hires_{m}")
    nk = t[t["set_role"] != "kinase_reference"]
    for m, lab in MAIN_METRICS:
        add("control_no_kinase_ref", "without KREF_EGFR, KREF_MK14, EXP_ABL1", nk, m, lab)
    one = setcompare.one_per_family(t)
    for m, lab in MAIN_METRICS:
        add("control_one_per_family", "one target per family group and set (most units)", one, m, lab)
    for m, lab in CONTEXT_METRICS:
        add("context", "all analysable targets", t, m, lab)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- figures
def _style():
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9.5, "axes.edgecolor": AXIS,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK,
                         "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE})


def _ordered(t: pd.DataFrame) -> pd.DataFrame:
    t = t.copy()
    t["_s"] = t["set"].map({"litpcba": 0, "literature": 1})
    t["_k"] = (t["set_role"] == "kinase_reference").astype(int)
    return t.sort_values(["_s", "_k", "sf"], ascending=[True, True, False]).reset_index(drop=True)


def forest(t: pd.DataFrame, out: Path):
    _style()
    t = _ordered(t)
    n = len(t)
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 1.8 + 0.3 * n), sharey=True)
    xmax = 6.0
    panels = [("sf", "sf_boot_p025", "sf_boot_p975", "noise_median", "n_noise_pairs",
               "Pooled floor (same entry + same ligand)\nvs all different-scaffold pairs"),
              ("sf_same_form", "sf_same_form_p025", "sf_same_form_p975", "floor_same_form", "n_noise_same_form",
               "Same-crystal-form floor\nvs different-scaffold pairs in the same space group")]
    ys = np.arange(n)[::-1].astype(float)
    # gap between the two sets
    ys[t["set"].to_numpy() == "litpcba"] += 1.3
    for ax, (c, lo, hi, fl, nf, title) in zip(axes, panels):
        for y, (_, r) in zip(ys, t.iterrows()):
            col = SET_COLOR[r["set"]]
            mk = "s" if r["set_role"] == "kinase_reference" else "o"
            if np.isfinite(r[lo]):
                ax.plot([r[lo], min(r[hi], xmax)], [y, y], color=col, lw=2, solid_capstyle="round", zorder=2)
                if r[hi] > xmax:
                    ax.annotate("", xy=(xmax, y), xytext=(xmax - 0.15, y),
                                arrowprops=dict(arrowstyle="->", color=col, lw=1.5))
            if np.isfinite(r[c]):
                ax.plot(min(r[c], xmax), y, mk, ms=7.5, mfc=col, mec=SURFACE, mew=1.8, zorder=3)
                txt = f"S/F {r[c]:.2f}; floor {r[fl]:.2f} Å, {int(r[nf])} pairs"
            else:
                txt = f"undefined ({int(r[nf])} floor pairs)"
            ax.text(xmax + 0.1, y, txt, ha="left", va="center", color=INK2, fontsize=7.5)
        ax.axvline(1.0, color=INK2, lw=1.2, zorder=1)
        ax.text(1.0, 0.0, " floor (S/F = 1)", transform=ax.get_xaxis_transform(), ha="left", va="bottom",
                color=INK2, fontsize=8)
        ax.set_xlim(0, xmax)
        ax.set_ylim(-0.7, ys.max() + 1.3)
        ax.grid(axis="x", color=GRID, lw=0.8)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.set_title(title, loc="left", fontsize=9.5, color=INK)
        ax.set_xlabel("S/F with 95% entry-bootstrap CI")
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([f"{r.target}" for r in t.itertuples()], fontsize=8.5)
    for ax in axes:
        ax.tick_params(axis="y", length=0)
    for lab, ypos, s in (("LIT-PCBA", ys[t["set"] == "litpcba"].max(), "litpcba"),
                         ("Literature (squares = kinase references)", ys[t["set"] == "literature"].max(), "literature")):
        axes[0].text(0.01, ypos + 0.55, lab, transform=axes[0].get_yaxis_transform(), ha="left", va="bottom",
                     color=SET_COLOR[s], fontsize=9, fontweight="bold")
    fig.suptitle("Per-target signal / noise floor, by target set (core frame, 5 Å union pocket, all-atom)",
                 x=0.02, ha="left", fontsize=10.5, color=INK)
    fig.subplots_adjust(left=0.1, right=0.84, wspace=0.5, top=1 - 0.9 / fig.get_figheight(),
                        bottom=0.6 / fig.get_figheight())
    fig.savefig(out, dpi=170)
    plt.close(fig)


def metrics_fig(t: pd.DataFrame, tests: pd.DataFrame, out: Path):
    _style()
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 4.0))
    rng = np.random.default_rng(0)
    main = tests[tests["analysis"] == "main"].set_index("metric")
    for ax, (m, lab) in zip(axes, MAIN_METRICS):
        for k, s in enumerate(("litpcba", "literature")):
            d = t[t["set"] == s]
            v = d[m].to_numpy(float)
            ok = np.isfinite(v)
            x = k + rng.uniform(-0.13, 0.13, len(v))
            mks = np.where(d["set_role"] == "kinase_reference", "s", "o")
            if m == "rar_signal_max":   # the floor next to the signal: each target's pocket floor p95
                fp = d["floor_p95"].to_numpy(float)
                ax.scatter(x[ok] + 0.28, fp[ok], marker="_", s=90, color=MUTED, lw=1.6, zorder=2,
                           label="pocket floor p95" if k == 0 else None)
            for mk in ("o", "s"):
                sel = ok & (mks == mk)
                ax.scatter(x[sel], v[sel], marker=mk, s=42, color=SET_COLOR[s], edgecolor=SURFACE, lw=1.2,
                           zorder=3)
            if ok.any():
                med = np.median(v[ok])
                ax.plot([k - 0.25, k + 0.25], [med, med], color=INK, lw=2, zorder=4)
        if m in ("sf", "sf_same_form"):
            ax.axhline(1.0, color=INK2, lw=1.0, zorder=1)
            ax.text(1.45, 1.0, "floor", ha="right", va="bottom", fontsize=7.5, color=INK2)
        if m == "rar_signal_max":
            ax.legend(loc="upper left", frameon=False, fontsize=7.5)
        r = main.loc[m]
        ax.set_title(f"{SHORT[m]}\nCliff's δ {r.cliffs_delta:+.2f} [{r.delta_ci_lo:+.2f}, {r.delta_ci_hi:+.2f}], "
                     f"p={r.mw_p:.2g}", loc="left", fontsize=8.5, color=INK)
        ax.set_xticks([0, 1])
        ax.set_xticklabels([f"{SET_LABEL[s]}\nn={int(np.isfinite(t.loc[t['set'] == s, m].to_numpy(float)).sum())}"
                            for s in ("litpcba", "literature")])
        ax.set_xlim(-0.5, 1.5)
        ax.grid(axis="y", color=GRID, lw=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.suptitle("Main per-target metrics by set (black bar = median; squares = kinase references; "
                 "δ > 0 means literature higher)", x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, dpi=170)
    plt.close(fig)


def controls_fig(tests: pd.DataFrame, out: Path):
    _style()
    order = ["main", "control_ensemble_size", f"control_res_le_{MAX_RES:g}", "control_no_kinase_ref",
             "control_one_per_family"]
    names = {"main": "all targets", "control_ensemble_size": "all targets", f"control_res_le_{MAX_RES:g}":
             f"units ≤ {MAX_RES:g} Å", "control_no_kinase_ref": "no kinase references",
             "control_one_per_family": "one per family"}
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.3), sharey=True)
    for ax, (m, lab) in zip(axes, MAIN_METRICS):
        sub = tests[(tests["metric"] == m) & tests["analysis"].isin(order)]
        sub = sub.drop_duplicates("analysis").set_index("analysis")
        keep = [a for a in order if a in sub.index and not (a == "control_ensemble_size" and "main" in sub.index)]
        for y, a in enumerate(keep[::-1]):
            r = sub.loc[a]
            ax.plot([r.delta_ci_lo, r.delta_ci_hi], [y, y], color=INK2, lw=2, solid_capstyle="round")
            ax.plot(r.cliffs_delta, y, "o", ms=7, mfc=INK, mec=SURFACE, mew=1.5)
            ax.text(1.08, y, f"n {int(r.n_literature)} vs {int(r.n_litpcba)}", ha="left", va="center", fontsize=7.5,
                    color=INK2)
        ax.set_yticks(range(len(keep)))
        ax.set_yticklabels([names[a] for a in keep[::-1]])
        ax.axvline(0, color=INK2, lw=1.0)
        ax.set_xlim(-1.05, 1.45)
        ax.set_xticks([-1, -0.5, 0, 0.5, 1])
        ax.grid(axis="x", color=GRID, lw=0.8)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.set_title(SHORT[m], loc="left", fontsize=8.5, color=INK)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Cliff's δ, 95% CI")
    fig.suptitle("Literature vs LIT-PCBA under each control: Cliff's δ > 0 means literature targets score higher "
                 "(n literature vs n LIT-PCBA on the right)",
                 x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out, dpi=170)
    plt.close(fig)


# ----------------------------------------------------------------------------- main


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=PATHS.results, help=f"default: {PATHS.results}")
    ap.add_argument("--tables", type=Path, default=TAB, help=f"run tables read and written here; default: {TAB}")
    ap.add_argument("--from-table", action="store_true")
    args = ap.parse_args(argv)
    if not args.from_table:
        require(args.results, "results")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    tab = args.tables
    tpath = tab / "cmp_targets.csv"
    if args.from_table:
        t = pd.read_csv(tpath)
    else:
        meta = target_list(tab)
        t = pd.DataFrame([target_row(m, args.results) for _, m in meta.iterrows()])
        t.to_csv(tpath, index=False, float_format="%.4g")
        log.info("wrote %s (%d targets)", tpath, len(t))
    tests = tests_table(t)
    tests.to_csv(tab / "cmp_tests.csv", index=False, float_format="%.4g")
    log.info("wrote %s (%d rows)", tab / "cmp_tests.csv", len(tests))
    forest(t, FIG / "cmp_sf_forest.png")
    metrics_fig(t, tests, FIG / "cmp_metrics.png")
    controls_fig(tests, FIG / "cmp_controls.png")
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(tests[["analysis", "metric", "n_literature", "n_litpcba", "median_literature", "median_litpcba",
                     "mw_p", "cliffs_delta", "delta_ci_lo", "delta_ci_hi", "separation"]].to_string(index=False))


if __name__ == "__main__":
    main()
