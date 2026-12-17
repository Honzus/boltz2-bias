"""Stage 1 supplement: computes robustness variants, pocket-intersection checks, chi1 switches, and per-residue
profiles from the finished result folders (no pipeline re-runs).

Targets: the 25 analysable targets of results/tables/stage1_verdicts.csv (column ``folder`` under --results).
The go/no-go rule is the PoC rule: (a) entry-bootstrap 2.5th percentile of S/F > 1, (b) >= 3 pocket residues with
excess (signal p90 - floor p95) >= 1.0 Å. Default setting: core frame, 5 Å union pocket, all-atom.

Writes
  results/tables/s1sup_robustness.csv     per target x variant: units, pairs, floor/signal medians, S/F + CI, moved
                                          at 1.0 Å, rule (a), (b), pass. Variants:
                                            core_5            the default (self-check against stage1_verdicts.csv)
                                            pocket_5          pocket-alignment frame            (checklist B1)
                                            core_4, core_6    pocket cutoff 4 and 6 Å           (checklist C2)
                                            core_5_noncov     covalent-ligand units removed     (checklist A4)
                                            core_5_nonuc      nucleotide units (ATP/GTP analogues) removed
                                            core_5_rare10     rule (b) at a fixed ensemble size: moved at 1.0 Å in
                                                              200 draws of 10 units, full-ensemble floor per residue
                                                              (as pipeline._rarefied); S/F columns repeat core_5
                                                                                                (checklist E4)
  results/tables/s1sup_intersection.csv   per target and cutoff: union / intersection pocket size, moved at 1.0 Å
                                          among intersection residues                          (checklist C1)
  results/tables/s1sup_chi1.csv           per target x residue: |Δχ1| noise floor p95, signal p90, excess (degrees)
  results/tables/s1sup_chi1_summary.csv   per target: residues with a chi1 switch (excess >= 60°)  (checklist D3)
  results/tables/stage1_per_residue_profiles.csv  every target's per-residue profile with its floor, moved flags and
                                          disorder flags                                       (deliverable)
  results/fig/stage1_per_residue_profiles.png     the same as small multiples, floor drawn in every panel

Run: uv run python scripts/stage1_supplement.py [--results $IFIT/results]
     (--results defaults to inducedfit.config.PATHS.results, i.e. $IFIT/results when IFIT is set)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from inducedfit import floors, noise, rules, subsample  # noqa: E402
from inducedfit.config import PATHS, require  # noqa: E402

ROOT = PATHS.root
TAB, FIG = ROOT / "results" / "tables", ROOT / "results" / "fig"
N_BOOT, SEED, N_SUB, N_DRAWS = rules.N_BOOT, rules.STAGE1_SEED, 10, 200
MARGIN, MIN_MOVED, CHI_SWITCH = rules.MARGIN, rules.MIN_MOVED_1A, 60.0
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"
C1, C2 = "#2a78d6", "#eb6834"

# (rule a, rule b, both) of the PoC go/no-go rule; the one definition is inducedfit.rules.
rule = rules.verdict_flags


def n_moved_1(per_res: pd.DataFrame) -> int:
    ex = per_res["excess"].to_numpy(float)
    return int((ex[np.isfinite(ex)] >= MARGIN).sum())


def global_residue_floor(summary: dict, frame: str, cut: str):
    gf = summary["metrics"][frame][cut].get("global_floor") or {}
    return gf.get("residue_p95")


def sf_row(units, pairs, M) -> dict:
    t = pairs["pair_type"].to_numpy(object)
    v = M[pairs["i"].to_numpy(int), pairs["j"].to_numpy(int)]
    return floors.entry_bootstrap_sf(units["pdb_id"].to_numpy(object), pairs["i"].to_numpy(int),
                                     pairs["j"].to_numpy(int), v, np.isin(t, noise.NOISE_TYPES),
                                     t == noise.SIGNAL, n_boot=N_BOOT, seed=SEED)


def row(target, variant, units, pairs, sf, moved, **extra) -> dict:
    a, b, ok = rule(sf["sf_boot_p025"], moved)
    return {"target": target, "variant": variant, "n_units": len(units), "n_entries": units["pdb_id"].nunique(),
            "n_noise_pairs": sf["n_noise_pairs"], "n_signal_pairs": sf["n_signal_pairs"],
            "floor_median": sf["floor"], "signal_median": sf["signal_median"], "sf": sf["sf"],
            "sf_ci_lo": sf["sf_boot_p025"], "sf_ci_hi": sf["sf_boot_p975"], "n_moved_1p0": moved,
            "rule_a": a, "rule_b": b, "rule_pass": ok, **extra}


def rarefied_moved(units, RP, residues, floor_p95, g_res) -> dict:
    """pipeline._rarefied with the 1.0 Å margin: only the signal side is rarefied."""
    def stat(sub: pd.DataFrame) -> dict:
        idx = sub.index.to_numpy()
        pairs = noise.classify_pairs(sub)
        m = noise.moved_residues(RP[:, idx][:, :, idx], pairs, residues=residues, fixed_floor=floor_p95,
                                 global_floor=g_res, min_excess=MARGIN)
        return {"n_moved": float(m["moved"].sum())}
    d = subsample.rarefy(stat, units, n_sub=N_SUB, n_draws=N_DRAWS, seed=SEED)["n_moved"].to_numpy(float)
    return {"median": float(np.median(d)), "p05": float(np.quantile(d, 0.05)), "frac_ge3": float((d >= 3).mean())}


def removed_variant(t, variant, count_col, drop, units, pairs, M, RP, residues, g_res):
    """Robustness row with the units flagged in ``drop`` removed (None if nothing is flagged): S/F with its
    entry-bootstrap CI and the moved count at 1 Å, recomputed on the remaining units and their own pairs."""
    if not drop.any():
        return None
    keep = np.flatnonzero(~drop)
    u2, p2, M2, RP2 = floors.subset_units(keep, units, M, RP)
    per2 = noise.moved_residues(RP2, p2, residues=residues, global_floor=g_res)
    return row(t, variant, u2, p2, sf_row(u2, p2, M2), n_moved_1(per2), **{count_col: int(drop.sum())})


def chi1_table(target, d: Path, units, pairs) -> pd.DataFrame:
    chi = pd.read_csv(d / "chi1.csv").set_index("key").reindex(units["key"])
    A = chi.to_numpy(float)
    pi, pj = pairs["i"].to_numpy(int), pairs["j"].to_numpy(int)
    diff = np.abs((A[pi] - A[pj] + 180.0) % 360.0 - 180.0)          # (P, R) circular |Δχ1| in degrees
    t = pairs["pair_type"].to_numpy(object)
    nm, sm = np.isin(t, noise.NOISE_TYPES), t == noise.SIGNAL
    rows = []
    for k, r in enumerate(chi.columns):
        nz, sg = diff[nm, k], diff[sm, k]
        nz, sg = nz[np.isfinite(nz)], sg[np.isfinite(sg)]
        fl = float(np.quantile(nz, 0.95)) if len(nz) >= noise.MIN_NOISE_PAIRS else np.nan
        s90 = float(np.quantile(sg, 0.9)) if len(sg) >= noise.MIN_SIGNAL_PAIRS else np.nan
        ex = s90 - fl
        rows.append({"target": target, "unp_num": int(r), "n_noise": len(nz), "n_signal": len(sg),
                     "floor_p95_deg": fl, "signal_p90_deg": s90, "excess_deg": ex,
                     "chi1_switch": bool(np.isfinite(ex) and ex >= CHI_SWITCH)})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=PATHS.results, help=f"default: {PATHS.results}")
    ap.add_argument("--figure-only", action="store_true", help="redraw the profile figure from the written CSV")
    args = ap.parse_args(argv)
    if not args.figure_only:
        require(args.results, "results")
    ver = pd.read_csv(TAB / "stage1_verdicts.csv")
    if args.figure_only:
        figure(pd.read_csv(TAB / "stage1_per_residue_profiles.csv"), ver)
        return
    rob, inter, chis, profs = [], [], [], []
    for _, v in ver.iterrows():
        t, d = v["target"], args.results / v["folder"]
        units = pd.read_csv(d / "units.csv", dtype={"chain": str})
        pairs = pd.read_csv(d / "pairs.csv")
        summary = json.loads((d / "summary.json").read_text())
        # frame and cutoff variants: the pipeline's own per-residue files
        for frame, cut in (("core", "5"), ("pocket", "5"), ("core", "4"), ("core", "6")):
            M = np.load(d / f"pairwise_rmsd_{frame}_all_{cut}.npy")
            per = pd.read_csv(d / f"per_residue_{frame}_{cut}.csv")
            sf = sf_row(units, pairs, M)
            rob.append(row(t, f"{frame}_{cut}", units, pairs, sf, n_moved_1(per)))
            if frame == "core":
                uni = json.loads((d / f"pocket_union_{cut}.json").read_text())["residues"]
                its = json.loads((d / f"pocket_intersection_{cut}.json").read_text())["residues"]
                pi_ = per[per["unp_num"].isin(its)]
                inter.append({"target": t, "cutoff": int(cut), "n_union": len(uni), "n_intersection": len(its),
                              "n_moved_1p0_union": n_moved_1(per), "n_moved_1p0_intersection": n_moved_1(pi_)})
            if (frame, cut) == ("core", "5"):
                base_sf, base_per, base_M = sf, per, M
        r0 = rob[-4]
        assert abs(r0["sf"] - v["sf"]) < 1e-3 and r0["n_moved_1p0"] == v["n_moved_1p0"], (t, r0, v["sf"])
        RP = np.load(d / "residue_pair_core_5.npy").astype(float)
        residues = base_per["unp_num"].astype(int).tolist()
        g_res = global_residue_floor(summary, "core", "5")
        # covalent-ligand units removed; nucleotide units removed
        for flag, variant, col in (("is_covalent", "core_5_noncov", "n_covalent_units"),
                                   ("is_nucleotide", "core_5_nonuc", "n_nucleotide_units")):
            r = removed_variant(t, variant, col, units[flag].astype(str).str.lower().eq("true").to_numpy(),
                                units, pairs, base_M, RP, residues, g_res)
            if r is not None:
                rob.append(r)
        # fixed ensemble size for rule (b)
        rr = rarefied_moved(units, RP, residues, base_per["floor_p95"].to_numpy(float), g_res)
        a, b, ok = rule(base_sf["sf_boot_p025"], rr["median"])
        rob.append({**r0, "variant": f"core_5_rare{N_SUB}", "n_moved_1p0": rr["median"],
                    "n_moved_1p0_p05": rr["p05"], "frac_draws_moved_ge3": rr["frac_ge3"],
                    "rule_a": a, "rule_b": b, "rule_pass": ok})
        # chi1
        chis.append(chi1_table(t, d, units, pairs))
        # per-residue profile + disorder flags
        dis = pd.read_csv(d / "disorder_5.csv")[["unp_num", "disorder_switch", "ligand_linked"]]
        p = base_per[["unp_num", "resname", "n_obs", "missing_frac", "floor_p95", "floor_source", "signal_p90",
                      "excess", "moved"]].merge(dis, on="unp_num", how="left")
        p.insert(0, "target", t)
        p.insert(1, "set", v["set"])
        p.insert(2, "final_class", v["final_class"])
        p["moved_1p0"] = p["excess"] >= MARGIN
        profs.append(p)
        print(f"{t}: done")

    rob = pd.DataFrame(rob)
    rob.to_csv(TAB / "s1sup_robustness.csv", index=False, float_format="%.4g")
    pd.DataFrame(inter).to_csv(TAB / "s1sup_intersection.csv", index=False)
    chi = pd.concat(chis, ignore_index=True)
    chi.to_csv(TAB / "s1sup_chi1.csv", index=False, float_format="%.4g")
    cs = chi.groupby("target", sort=False).agg(
        n_chi1_residues=("unp_num", "size"),
        n_decidable=("excess_deg", lambda s: int(np.isfinite(s).sum())),
        n_chi1_switch=("chi1_switch", "sum"),
        median_floor_p95_deg=("floor_p95_deg", "median"),
        median_signal_p90_deg=("signal_p90_deg", "median")).reset_index()
    cs["switch_residues"] = [" ".join(str(r) for r in chi.loc[(chi.target == t) & chi.chi1_switch, "unp_num"])
                             for t in cs["target"]]
    cs.to_csv(TAB / "s1sup_chi1_summary.csv", index=False, float_format="%.4g")
    prof = pd.concat(profs, ignore_index=True)
    prof.to_csv(TAB / "stage1_per_residue_profiles.csv", index=False, float_format="%.4g")
    wide = rob.pivot(index="target", columns="variant", values="rule_pass")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(wide.reindex(ver["target"]))
        print(cs.to_string(index=False))
    figure(prof, ver)


def figure(prof: pd.DataFrame, ver: pd.DataFrame):
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 8, "axes.edgecolor": AXIS,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                         "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE})
    targets = ver["target"].tolist()
    nc = 5
    nr = int(np.ceil(len(targets) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(3.0 * nc, 2.1 * nr), squeeze=False)
    for ax, (_, v) in zip(axes.flat, ver.iterrows()):
        q = prof[prof.target == v["target"]].sort_values("unp_num")
        x = np.arange(len(q))
        mv = q["moved_1p0"].to_numpy(bool)
        ax.bar(x[~mv], q["signal_p90"].to_numpy(float)[~mv], width=0.8, color=C1, label="signal p90")
        ax.bar(x[mv], q["signal_p90"].to_numpy(float)[mv], width=0.8, color=C2, label="moved (≥ 1 Å above floor)")
        ax.step(x, q["floor_p95"].to_numpy(float), where="mid", color=INK, lw=1.2, label="noise floor p95")
        ax.set_title(f"{v['target']} · {v['set']} · {v['final_class']}", loc="left", fontsize=8, color=INK)
        ax.set_xticks([])
        ax.grid(axis="y", color=GRID, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    for ax in axes.flat[len(targets):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Å")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, frameon=False, fontsize=8.5, labelcolor=INK2,
               bbox_to_anchor=(0.5, 1.0))
    fig.text(0.5, 0.005, "pocket residues in UniProt order (core frame, 5 Å union pocket, all-atom); "
             "a gap in the floor line = fewer than 3 noise pairs for that residue",
             ha="center", color=INK2)
    fig.subplots_adjust(left=0.04, right=0.99, top=0.95, bottom=0.03, hspace=0.45, wspace=0.18)
    fig.savefig(FIG / "stage1_per_residue_profiles.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
