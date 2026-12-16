"""Generate publication-grade SVG/PNG figures for the 2x2 MSA x step_scale grid and Top-2 selection.

Shares palette and rendering helpers with ``make_figures.py`` via ``analysis/svg.py``.

Inputs (under results/): msa_grid/grid_master_table.csv, msa_grid/grid_diversity_by_input.csv,
selection_top2/top2_selection_summary.csv.

Run (after ``make grid_analyze`` and ``make select_top2``; also part of ``make figures``)::

    PYTHONPATH=. python -m analysis.make_grid_figures [--out-dir results/figures]

The figures are hand-written SVG text; PNG copies need the external ``rsvg-convert`` tool.
"Seed 1" markers show an independent repeat of the whole grid with a different random seed.
Outputs to --out-dir (default ``results/figures/``):
  - ``fig5_msa_step_grid.{svg,png}``         : 2x2 Grid (MSA 256 vs 32 x step_scale 1.5 vs 1.2)
                                               comparing Pocket Diversity, Top-1 vs Oracle Recovery,
                                               and Single-Structure Bias (+ Seed-1 replication markers).
  - ``fig6_top2_diversity_selection.{svg,png}``: Top-2 Structure Selection across all 4 grid settings
                                               (Random-2, Top-2 Conf, Top-2 ipTM, Conf#1+MaxPocketDiff
                                               vs Oracle-5 ceiling, + Seed-1 replication markers & rescue panel).
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from analysis.svg import (
    C_AXIS, C_BLUE, C_GRID, C_ORANGE, C_PURPLE, C_RED, C_SLATE, C_SUB, C_TEAL, C_TEXT,
    esc, save_svg_and_png, svg_header,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = ROOT / "results" / "figures"


def make_fig5_msa_step_grid(out_dir: Path) -> None:
    """Figure 5: 3-panel summary of the 2x2 MSA depth x step_scale grid (+ Seed-1 replication).

Panels: pocket diversity, rank-0 vs oracle bound accuracy, two-ligand preference.
Reads results/msa_grid/grid_master_table.csv and results/msa_grid/grid_diversity_by_input.csv.
"""
    master = pd.read_csv(ROOT / "results/msa_grid/grid_master_table.csv")
    div_df = pd.read_csv(ROOT / "results/msa_grid/grid_diversity_by_input.csv")
    by_arm = {r["arm"]: r for _, r in master.iterrows()}

    arm_specs = [
        ("scale15", "seed1_msa256_scale15", "MSA 256\nscale 1.5", C_SLATE),
        ("scale12", "seed1_msa256_scale12", "MSA 256\nscale 1.2", C_BLUE),
        ("msa32_scale15", "seed1_msa32_scale15", "MSA 32\nscale 1.5", C_ORANGE),
        ("msa32_scale12", "seed1_msa32_scale12", "MSA 32\nscale 1.2", C_TEAL),
    ]
    has_seed1 = all(s1 in by_arm for _, s1, _, _ in arm_specs)

    W, H = 1320, 560
    parts: List[str] = [svg_header(W, H)]

    parts.append(
        f'<text x="36" y="40" font-size="21" font-weight="700" fill="{C_TEXT}">'
        f'Figure 5. 2×2 Conformational Exploration Grid: MSA Depth (256 vs. 32) × Diffusion step_scale (1.5 vs. 1.2)</text>'
    )
    sub_txt = (
        "15 flexible-pocket proteins (45 inputs × 5 samples = 225 predictions per setting). Bars = primary Seed 0; diamonds = independent Seed 1 replication."
        if has_seed1 else
        "15 flexible-pocket proteins (45 inputs × 5 samples = 225 predictions per setting; Seed 0)."
    )
    parts.append(f'<text x="36" y="63" font-size="13" fill="{C_SUB}">{esc(sub_txt)}</text>')

    # Three panels side-by-side
    panels = [
        (60, 415, "A. Pocket Diversity (Rigid-Core Pairwise RMSD)", "Mean pairwise pocket Cα RMSD (Å)"),
        (485, 855, "B. Bound Pocket Accuracy (≤ 2.0 Å, / 30)", "Accurate bound inputs (out of 30)"),
        (925, 1280, "C. Two-Ligand Preference (Rank 0, / 15)", "Proteins (out of 15)"),
    ]
    y_top, y_bot = 128, 435
    plot_h = y_bot - y_top

    for x0, x1, title, ylabel in panels:
        parts.append(f'<text x="{x0}" y="102" font-size="14.5" font-weight="700" fill="{C_TEXT}">{esc(title)}</text>')
        parts.append(f'<line x1="{x0}" y1="{y_bot}" x2="{x1}" y2="{y_bot}" stroke="{C_AXIS}" stroke-width="1.3"/>')
        parts.append(f'<line x1="{x0}" y1="{y_top}" x2="{x0}" y2="{y_bot}" stroke="{C_AXIS}" stroke-width="1.3"/>')
        parts.append(
            f'<text x="{x0 - 40}" y="{(y_top + y_bot) / 2:.1f}" text-anchor="middle" font-size="11.5" '
            f'fill="{C_SUB}" transform="rotate(-90 {x0 - 40} {(y_top + y_bot) / 2:.1f})">{esc(ylabel)}</text>'
        )

    # --- Panel A: Pocket Diversity ---
    x0, x1 = panels[0][0], panels[0][1]
    div_vals_all = [float(by_arm[a]["core_pair_mean_all45_A"]) for a, _, _, _ in arm_specs]
    if has_seed1:
        div_vals_all += [float(by_arm[s1]["core_pair_mean_all45_A"]) for _, s1, _, _ in arm_specs]
    ymax_a = max(2.0, float(np.ceil(max(div_vals_all) * 1.35 * 2) / 2))
    step_a = 0.5 if ymax_a <= 3.0 else 1.0
    t = 0.0
    while t <= ymax_a + 1e-9:
        yy = y_bot - (t / ymax_a) * plot_h
        parts.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x1}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{x0 - 8}" y="{yy + 4:.1f}" text-anchor="end" font-size="11" fill="{C_SUB}">{t:.1f}</text>')
        t += step_a

    slot_w = (x1 - x0) / 4.0
    for idx, (a0, a1, lbl, col) in enumerate(arm_specs):
        cx = x0 + (idx + 0.5) * slot_w
        bw = slot_w * 0.52
        v0 = float(by_arm[a0]["core_pair_mean_all45_A"])
        bh = (v0 / ymax_a) * plot_h
        parts.append(f'<rect x="{cx - bw/2:.1f}" y="{y_bot - bh:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="3" fill="{col}" fill-opacity="0.82"/>')
        # Overlay individual protein means as faint jittered dots (Seed 0)
        p_means = div_df[div_df["arm"] == a0].groupby("protein")["core_pair_mean_A"].mean().sort_index().to_numpy()
        offsets = np.linspace(-bw * 0.34, bw * 0.34, len(p_means))
        for off, pv in zip(offsets, p_means):
            py = y_bot - (min(pv, ymax_a) / ymax_a) * plot_h
            parts.append(f'<circle cx="{cx + off:.1f}" cy="{py:.1f}" r="2.2" fill="{C_TEXT}" fill-opacity="0.32"/>')

        if has_seed1:
            v1 = float(by_arm[a1]["core_pair_mean_all45_A"])
            y1_pt = y_bot - (v1 / ymax_a) * plot_h
            parts.append(
                f'<polygon points="{cx:.1f},{y1_pt-5.5:.1f} {cx+5.5:.1f},{y1_pt:.1f} {cx:.1f},{y1_pt+5.5:.1f} {cx-5.5:.1f},{y1_pt:.1f}" '
                f'fill="#FFFFFF" stroke="{C_TEXT}" stroke-width="1.8"/>'
            )
            lbl_y = min(y_bot - bh, y1_pt) - 9
            parts.append(f'<text x="{cx:.1f}" y="{lbl_y - 11:.1f}" text-anchor="middle" font-size="10.5" font-weight="700" fill="{C_TEXT}">{v0:.2f} Å</text>')
            parts.append(f'<text x="{cx:.1f}" y="{lbl_y:.1f}" text-anchor="middle" font-size="9.5" fill="{C_SUB}">(S1: {v1:.2f})</text>')
        else:
            parts.append(f'<text x="{cx:.1f}" y="{y_bot - bh - 8:.1f}" text-anchor="middle" font-size="11.5" font-weight="700" fill="{C_TEXT}">{v0:.2f} Å</text>')

        for li, line in enumerate(lbl.split("\n")):
            parts.append(f'<text x="{cx:.1f}" y="{y_bot + 18 + li*14}" text-anchor="middle" font-size="11" fill="{C_TEXT}" font-weight="{700 if li==0 else 400}">{esc(line)}</text>')

    # --- Panel B: Rank-0 vs Oracle Bound Accuracy (/30) ---
    x0, x1 = panels[1][0], panels[1][1]
    for tick in range(0, 31, 5):
        yy = y_bot - (tick / 30.0) * plot_h
        parts.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x1}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{x0 - 8}" y="{yy + 4:.1f}" text-anchor="end" font-size="11" fill="{C_SUB}">{tick}</text>')

    slot_w = (x1 - x0) / 4.0
    for idx, (a0, a1, lbl, _) in enumerate(arm_specs):
        cx = x0 + (idx + 0.5) * slot_w
        bw = slot_w * 0.34
        r0_v = int(by_arm[a0]["rank0_bound_acc_of_30"])
        or_v = int(by_arm[a0]["oracle_bound_acc_of_30"])
        h_r0 = (r0_v / 30.0) * plot_h
        h_or = (or_v / 30.0) * plot_h

        x_r0 = cx - bw - 2
        x_or = cx + 2
        parts.append(f'<rect x="{x_r0:.1f}" y="{y_bot - h_r0:.1f}" width="{bw:.1f}" height="{h_r0:.1f}" rx="3" fill="{C_TEAL}" fill-opacity="0.90"/>')
        parts.append(f'<rect x="{x_or:.1f}" y="{y_bot - h_or:.1f}" width="{bw:.1f}" height="{h_or:.1f}" rx="3" fill="{C_SLATE}" fill-opacity="0.58"/>')

        if has_seed1:
            r0_1 = int(by_arm[a1]["rank0_bound_acc_of_30"])
            or_1 = int(by_arm[a1]["oracle_bound_acc_of_30"])
            y_r0_1 = y_bot - (r0_1 / 30.0) * plot_h
            y_or_1 = y_bot - (or_1 / 30.0) * plot_h
            for xc, yp in [(x_r0 + bw/2, y_r0_1), (x_or + bw/2, y_or_1)]:
                parts.append(
                    f'<polygon points="{xc:.1f},{yp-5.5:.1f} {xc+5.5:.1f},{yp:.1f} {xc:.1f},{yp+5.5:.1f} {xc-5.5:.1f},{yp:.1f}" '
                    f'fill="#FFFFFF" stroke="{C_TEXT}" stroke-width="1.6"/>'
                )
            parts.append(f'<text x="{x_r0 + bw/2:.1f}" y="{min(y_bot - h_r0, y_r0_1) - 8:.1f}" text-anchor="middle" font-size="10.5" font-weight="700" fill="{C_TEAL}">{r0_v}/{r0_1}</text>')
            parts.append(f'<text x="{x_or + bw/2:.1f}" y="{min(y_bot - h_or, y_or_1) - 8:.1f}" text-anchor="middle" font-size="10.5" font-weight="700" fill="{C_SLATE}">{or_v}/{or_1}</text>')
        else:
            parts.append(f'<text x="{x_r0 + bw/2:.1f}" y="{y_bot - h_r0 - 7:.1f}" text-anchor="middle" font-size="11" font-weight="700" fill="{C_TEAL}">{r0_v}</text>')
            parts.append(f'<text x="{x_or + bw/2:.1f}" y="{y_bot - h_or - 7:.1f}" text-anchor="middle" font-size="11" font-weight="700" fill="{C_SLATE}">{or_v}</text>')

        apo_str = f"apo {int(by_arm[a0]['rank0_apo_acc_of_15'])}→{int(by_arm[a0]['oracle_apo_acc_of_15'])}"
        parts.append(f'<text x="{cx:.1f}" y="{y_bot + 46}" text-anchor="middle" font-size="9.5" fill="{C_SUB}">({apo_str})</text>')
        for li, line in enumerate(lbl.split("\n")):
            parts.append(f'<text x="{cx:.1f}" y="{y_bot + 18 + li*14}" text-anchor="middle" font-size="11" fill="{C_TEXT}" font-weight="{700 if li==0 else 400}">{esc(line)}</text>')

    # --- Panel C: Two-Ligand Preference (Stacked bars of 15 proteins, Rank 0) ---
    x0, x1 = panels[2][0], panels[2][1]
    for tick in range(0, 16, 3):
        yy = y_bot - (tick / 15.0) * plot_h
        parts.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x1}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{x0 - 8}" y="{yy + 4:.1f}" text-anchor="end" font-size="11" fill="{C_SUB}">{tick}</text>')

    slot_w = (x1 - x0) / 4.0
    for idx, (a0, a1, lbl, _) in enumerate(arm_specs):
        cx = x0 + (idx + 0.5) * slot_w
        bw = slot_w * 0.52
        n_own = int(by_arm[a0]["rank0_both_own_of_15"])
        n_same = int(by_arm[a0]["rank0_both_same_of_15"])
        n_nei = int(by_arm[a0]["rank0_swap_or_tie_of_15"])

        y_cur = y_bot
        for cnt, col, txt_col in [(n_own, C_TEAL, "#FFFFFF"), (n_same, C_RED, "#FFFFFF"), (n_nei, C_PURPLE, "#FFFFFF")]:
            if cnt <= 0:
                continue
            seg_h = (cnt / 15.0) * plot_h
            y_cur -= seg_h
            parts.append(f'<rect x="{cx - bw/2:.1f}" y="{y_cur:.1f}" width="{bw:.1f}" height="{seg_h:.1f}" fill="{col}" fill-opacity="0.88"/>')
            if seg_h >= 16:
                parts.append(f'<text x="{cx:.1f}" y="{y_cur + seg_h/2 + 4:.1f}" text-anchor="middle" font-size="11.5" font-weight="700" fill="{txt_col}">{cnt}</text>')

        if has_seed1:
            s1_own = int(by_arm[a1]["rank0_both_own_of_15"])
            s1_same = int(by_arm[a1]["rank0_both_same_of_15"])
            parts.append(f'<text x="{cx:.1f}" y="{y_top - 16}" text-anchor="middle" font-size="9.5" font-weight="600" fill="{C_SUB}">S1: {s1_own} own</text>')
            parts.append(f'<text x="{cx:.1f}" y="{y_top - 5}" text-anchor="middle" font-size="9.5" fill="{C_SUB}">{s1_same} bias</text>')

        for li, line in enumerate(lbl.split("\n")):
            parts.append(f'<text x="{cx:.1f}" y="{y_bot + 18 + li*14}" text-anchor="middle" font-size="11" fill="{C_TEXT}" font-weight="{700 if li==0 else 400}">{esc(line)}</text>')

    # Shared Legend at bottom
    ly = 516
    legend_items = [
        (60, C_TEAL, "Panel B: Rank 0 (Top-1 Conf)  |  Panel C: Both Own Crystal (A/B)"),
        (505, C_SLATE, "Panel B: Best-of-5 Crystal Oracle"),
        (760, C_RED, "Panel C: Single-Structure Bias (Both Same)"),
        (1060, C_PURPLE, "Panel C: Swap / Tie"),
    ]
    for lx, lcol, ltxt in legend_items:
        parts.append(f'<rect x="{lx}" y="{ly - 11}" width="12" height="12" rx="2" fill="{lcol}" fill-opacity="0.88"/>')
        parts.append(f'<text x="{lx + 18}" y="{ly}" font-size="11" fill="{C_TEXT}">{esc(ltxt)}</text>')
    if has_seed1:
        parts.append(
            f'<polygon points="66,534 72,540 66,546 60,540" fill="#FFFFFF" stroke="{C_TEXT}" stroke-width="1.6"/>'
            f'<text x="78" y="544" font-size="11" fill="{C_SUB}">White diamonds &amp; second numbers show independent Seed 1 replication (fresh 32-seq MSA subsample + Boltz seed 1).</text>'
        )

    parts.append("</svg>\n")
    save_svg_and_png("fig5_msa_step_grid", "".join(parts), out_dir)


def make_fig6_top2_diversity_selection(out_dir: Path) -> None:
    """Figure 6: Top-2 structure selection across the 4 grid settings (+ Seed-1 markers).

Left: accurate bound inputs per setting and selection method; right: pooled percentages.
Reads results/selection_top2/top2_selection_summary.csv (scope == "bound_30").
"""
    summ = pd.read_csv(ROOT / "results/selection_top2/top2_selection_summary.csv")
    bnd = summ[summ["scope"] == "bound_30"].copy()

    arm_specs = [
        ("scale15", "seed1_msa256_scale15", "MSA 256 · scale 1.5"),
        ("scale12", "seed1_msa256_scale12", "MSA 256 · scale 1.2"),
        ("msa32_scale15", "seed1_msa32_scale15", "MSA 32 · scale 1.5"),
        ("msa32_scale12", "seed1_msa32_scale12", "MSA 32 · scale 1.2"),
    ]
    present_arms = set(bnd["arm"].unique())
    has_seed1 = all(s1 in present_arms for _, s1, _ in arm_specs)

    methods = [
        ("top1_confidence", "Top-1 Conf (1 struct)", C_AXIS),
        ("random_pair_exact", "Random-2 (exact avg)", C_SLATE),
        ("top2_confidence", "Top-2 Confidence", C_BLUE),
        ("top2_ligand_iptm", "Top-2 ligand_ipTM", C_ORANGE),
        ("conf1_plus_max_pocket_diff", "Conf#1 + Max Pocket Diff", C_TEAL),
        ("oracle_best_of_5", "Best-of-5 Oracle (ceiling)", C_PURPLE),
    ]

    lookup = {(r["arm"], r["method"]): r for _, r in bnd.iterrows()}

    W, H = 1320, 580
    parts: List[str] = [svg_header(W, H)]
    parts.append(
        f'<text x="36" y="40" font-size="21" font-weight="700" fill="{C_TEXT}">'
        f'Figure 6. Top-2 Diversity-Based Structure Selection Across All Four 2×2 Grid Settings</text>'
    )
    parts.append(
        f'<text x="36" y="63" font-size="13" fill="{C_SUB}">'
        f'Keeping 2 of 5 generated bound structures per input (30 bound inputs/arm); success = at least 1 of 2 within ≤ 2.0 Å of crystal. Zero crystal data used in selection.</text>'
    )

    # Panel A (left): Grouped bars of hit count / 30 across 4 grid settings
    ax0, ax1 = 68, 865
    y_top, y_bot = 128, 448
    plot_h = y_bot - y_top
    parts.append(f'<text x="{ax0}" y="102" font-size="14.5" font-weight="700" fill="{C_TEXT}">A. Bound Inputs with ≥ 1 Accurate Structure Kept (out of 30)</text>')
    parts.append(f'<line x1="{ax0}" y1="{y_bot}" x2="{ax1}" y2="{y_bot}" stroke="{C_AXIS}" stroke-width="1.3"/>')
    parts.append(f'<line x1="{ax0}" y1="{y_top}" x2="{ax0}" y2="{y_bot}" stroke="{C_AXIS}" stroke-width="1.3"/>')
    parts.append(
        f'<text x="{ax0 - 42}" y="{(y_top + y_bot) / 2:.1f}" text-anchor="middle" font-size="11.5" '
        f'fill="{C_SUB}" transform="rotate(-90 {ax0 - 42} {(y_top + y_bot) / 2:.1f})">Accurate inputs (out of 30)</text>'
    )

    for tick in range(0, 31, 5):
        yy = y_bot - (tick / 30.0) * plot_h
        parts.append(f'<line x1="{ax0}" y1="{yy:.1f}" x2="{ax1}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{ax0 - 8}" y="{yy + 4:.1f}" text-anchor="end" font-size="11" fill="{C_SUB}">{tick}</text>')

    grp_w = (ax1 - ax0) / 4.0
    n_m = len(methods)
    bar_w = (grp_w - 28) / n_m
    for g_idx, (a0, a1, lbl) in enumerate(arm_specs):
        gx0 = ax0 + g_idx * grp_w + 14
        if g_idx > 0:
            parts.append(f'<line x1="{ax0 + g_idx * grp_w:.1f}" y1="{y_top}" x2="{ax0 + g_idx * grp_w:.1f}" y2="{y_bot}" stroke="{C_GRID}" stroke-dasharray="4,4"/>')
        for m_idx, (m_key, _, m_col) in enumerate(methods):
            bx = gx0 + m_idx * bar_w + 1.5
            bw = bar_w - 3.0
            v0 = float(lookup[(a0, m_key)]["accurate_count"])
            bh = (v0 / 30.0) * plot_h
            op = "0.52" if m_key == "oracle_best_of_5" else ("0.95" if m_key == "conf1_plus_max_pocket_diff" else "0.82")
            stroke_attr = f' stroke="{C_TEXT}" stroke-width="1.3"' if m_key == "conf1_plus_max_pocket_diff" else ""
            parts.append(f'<rect x="{bx:.1f}" y="{y_bot - bh:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="2.5" fill="{m_col}" fill-opacity="{op}"{stroke_attr}/>')
            val_txt = f"{v0:.1f}" if m_key == "random_pair_exact" else f"{int(round(v0))}"
            fw = "700" if m_key in ("conf1_plus_max_pocket_diff", "oracle_best_of_5") else "600"
            # Seed-0 count cleanly inside top of bar
            parts.append(f'<text x="{bx + bw/2:.1f}" y="{y_bot - bh + 14:.1f}" text-anchor="middle" font-size="9" font-weight="{fw}" fill="#FFFFFF">{val_txt}</text>')
            if has_seed1:
                v1 = float(lookup[(a1, m_key)]["accurate_count"])
                y1_pt = y_bot - (v1 / 30.0) * plot_h
                xc = bx + bw / 2
                parts.append(
                    f'<polygon points="{xc:.1f},{y1_pt-4.2:.1f} {xc+4.2:.1f},{y1_pt:.1f} {xc:.1f},{y1_pt+4.2:.1f} {xc-4.2:.1f},{y1_pt:.1f}" '
                    f'fill="#FFFFFF" stroke="{C_TEXT}" stroke-width="1.4"/>'
                )
                v1_txt = f"{v1:.1f}" if m_key == "random_pair_exact" else f"{int(round(v1))}"
                parts.append(f'<text x="{xc:.1f}" y="{min(y_bot - bh, y1_pt) - 7:.1f}" text-anchor="middle" font-size="8.8" font-weight="{fw}" fill="{C_TEXT}">{v1_txt}</text>')
        parts.append(f'<text x="{ax0 + (g_idx + 0.5) * grp_w:.1f}" y="{y_bot + 20}" text-anchor="middle" font-size="11.5" font-weight="700" fill="{C_TEXT}">{esc(lbl)}</text>')

    # Panel B (right): Pooled across all 4 settings (Seed 0 = 120 bound inputs; + Seed 1 = 120 bound inputs)
    bx0, bx1 = 935, 1280
    parts.append(f'<text x="{bx0}" y="102" font-size="14.5" font-weight="700" fill="{C_TEXT}">B. Pooled Across 4 Grid Settings (%)</text>')
    parts.append(f'<line x1="{bx0}" y1="{y_bot}" x2="{bx1}" y2="{y_bot}" stroke="{C_AXIS}" stroke-width="1.3"/>')
    parts.append(f'<line x1="{bx0}" y1="{y_top}" x2="{bx0}" y2="{y_bot}" stroke="{C_AXIS}" stroke-width="1.3"/>')

    row_h = plot_h / len(methods)
    for tick in range(0, 101, 20):
        xx = bx0 + (tick / 100.0) * (bx1 - bx0)
        parts.append(f'<line x1="{xx:.1f}" y1="{y_top}" x2="{xx:.1f}" y2="{y_bot}" stroke="{C_GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{xx:.1f}" y="{y_bot + 18}" text-anchor="middle" font-size="10.5" fill="{C_SUB}">{tick}%</text>')
    parts.append(f'<text x="{(bx0 + bx1)/2:.1f}" y="{y_bot + 38}" text-anchor="middle" font-size="11.5" fill="{C_SUB}">Bound inputs with ≥ 1 accurate model (120 / seed)</text>')

    s0_arms = [a0 for a0, _, _ in arm_specs]
    s1_arms = [a1 for _, a1, _ in arm_specs]
    for m_idx, (m_key, m_lbl, m_col) in enumerate(methods):
        yc = y_top + (m_idx + 0.5) * row_h
        bh = row_h * 0.48
        s0_sum = sum(float(lookup[(a, m_key)]["accurate_count"]) for a in s0_arms)
        s0_pct = 100.0 * s0_sum / (30.0 * len(s0_arms))
        bw_px = (s0_pct / 100.0) * (bx1 - bx0)
        op = "0.52" if m_key == "oracle_best_of_5" else ("0.95" if m_key == "conf1_plus_max_pocket_diff" else "0.82")
        parts.append(f'<rect x="{bx0}" y="{yc - bh/2:.1f}" width="{bw_px:.1f}" height="{bh:.1f}" rx="3" fill="{m_col}" fill-opacity="{op}"/>')
        if has_seed1:
            s1_sum = sum(float(lookup[(a, m_key)]["accurate_count"]) for a in s1_arms)
            s1_pct = 100.0 * s1_sum / (30.0 * len(s1_arms))
            x1_pt = bx0 + (s1_pct / 100.0) * (bx1 - bx0)
            parts.append(
                f'<polygon points="{x1_pt:.1f},{yc-5:.1f} {x1_pt+5:.1f},{yc:.1f} {x1_pt:.1f},{yc+5:.1f} {x1_pt-5:.1f},{yc:.1f}" '
                f'fill="#FFFFFF" stroke="{C_TEXT}" stroke-width="1.6"/>'
            )
            lbl_x = max(bx0 + bw_px, x1_pt) + 8
            parts.append(f'<text x="{lbl_x:.1f}" y="{yc + 4:.1f}" font-size="10.5" font-weight="700" fill="{C_TEXT}">{s0_pct:.1f}% / {s1_pct:.1f}%</text>')
        else:
            parts.append(f'<text x="{bx0 + bw_px + 8:.1f}" y="{yc + 4:.1f}" font-size="10.5" font-weight="700" fill="{C_TEXT}">{s0_pct:.1f}%</text>')
        parts.append(f'<text x="{bx0 + 6}" y="{yc - bh/2 - 4:.1f}" font-size="10.5" font-weight="600" fill="{C_TEXT}">{esc(m_lbl)}</text>')

    # Bottom legend
    ly = 515
    lx = 68
    for _, m_lbl, m_col in methods:
        parts.append(f'<rect x="{lx}" y="{ly - 11}" width="12" height="12" rx="2" fill="{m_col}" fill-opacity="0.88"/>')
        parts.append(f'<text x="{lx + 16}" y="{ly}" font-size="11" fill="{C_TEXT}">{esc(m_lbl)}</text>')
        lx += len(m_lbl) * 6.5 + 34
    if has_seed1:
        parts.append(
            f'<polygon points="74,536 80,542 74,548 68,542" fill="#FFFFFF" stroke="{C_TEXT}" stroke-width="1.5"/>'
            f'<text x="86" y="546" font-size="11" fill="{C_SUB}">Bars = Seed 0 (120 bound inputs across 4 arms); white diamonds = independent Seed 1 replication (120 bound inputs).</text>'
        )

    parts.append("</svg>\n")
    save_svg_and_png("fig6_top2_diversity_selection", "".join(parts), out_dir)


def main() -> None:
    """Draw figures 5 and 6 into --out-dir."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="where to write the figures")
    out_dir = ap.parse_args().out_dir
    make_fig5_msa_step_grid(out_dir)
    make_fig6_top2_diversity_selection(out_dir)


if __name__ == "__main__":
    main()
