"""Figures 1-4 of the report: hand-written SVG (plus PNG via rsvg-convert), no plotting library.

Inputs (all under results/): benchmark/master_comparison_table.csv,
benchmark/sampling_diagnostics_by_input.csv, pocket_warning/warning_comparison_summary.csv,
pocket_warning/lopo_fold_coefficients.csv, pocket_warning/heldout_risk_scores.csv,
supplementary/supplementary_summary.json.

An SVG is a text file of drawing commands, so the figures are reproducible byte for byte;
the PNG copies are made from them with the external ``rsvg-convert`` tool (skipped if missing).
Terms used in the figure text: "rank 0" is the sample Boltz is most confident in; "oracle" is
the best of 5 judged by the experimental structure (an upper bound); "bound" means a ligand
is present (inputs A and B), "apo" means no ligand.

Run (after ``make all`` steps up to ``make supplementary``; also part of ``make figures``)::

    PYTHONPATH=. python -m analysis.make_figures [--out-dir results/figures]

Outputs to --out-dir (default results/figures/):
  - fig1_master_comparison.{svg,png}
  - fig2_protein_landscape.{svg,png}
  - fig3_warning_evaluation.{svg,png}
  - fig4_confident_collapse_cases.{svg,png}
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import pandas as pd

from analysis.svg import (
    C_AXIS, C_BG, C_BLUE, C_GRID, C_LIGHT_RED, C_LIGHT_SLATE, C_LIGHT_TEAL, C_ORANGE,
    C_PURPLE, C_RED, C_SLATE, C_SUB, C_TEAL, C_TEXT, esc, save_svg_and_png, svg_header,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = ROOT / "results" / "figures"


def load_supplementary() -> dict:
    """Statistics quoted in figure text come from results/supplementary/supplementary_summary.json."""
    path = ROOT / "results/supplementary/supplementary_summary.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run `python -m analysis.supplementary.run_all` first.")
    return json.loads(path.read_text())


def make_fig1_master_comparison(out_dir: Path) -> None:
    """Figure 1: bound-pocket accuracy and two-ligand discrimination per selector and step_scale.

Reads results/benchmark/master_comparison_table.csv.
"""
    master = pd.read_csv(ROOT / "results/benchmark/master_comparison_table.csv")
    W, H = 1220, 610
    parts: List[str] = [svg_header(W, H)]

    parts.append(
        f'<text x="36" y="42" font-size="22" font-weight="700" fill="{C_TEXT}">'
        f'Figure 1. Multi-Sample Pocket Recovery and Two-Ligand State Discrimination</text>'
    )
    parts.append(
        f'<text x="36" y="66" font-size="13.5" fill="{C_SUB}">'
        f'15 moving-pocket proteins (30 bound inputs, 15 apo inputs) at step_scale 1.5 vs. 1.2 (5 samples each; crystal oracle shown separately as upper bound)</text>'
    )

    row_specs = [
        ("scale15", "Highest Boltz confidence (rank 0)", "scale 1.5 · Boltz conf (rank 0)", False, C_TEAL),
        ("scale15", "Highest ligand ipTM (bound only)", "scale 1.5 · Ligand ipTM", False, C_ORANGE),
        ("scale15", "Lowest held-out ML risk (bound only)", "scale 1.5 · Held-out ML risk", False, C_BLUE),
        ("scale12", "Highest Boltz confidence (rank 0)", "scale 1.2 · Boltz conf (rank 0)", False, C_TEAL),
        ("scale12", "Highest ligand ipTM (bound only)", "scale 1.2 · Ligand ipTM", False, C_ORANGE),
        ("scale12", "Lowest held-out ML risk (bound only)", "scale 1.2 · Held-out ML risk", False, C_BLUE),
        ("scale15", "Best of 5 by crystal error (oracle)", "scale 1.5 · Crystal Oracle (upper bound)", True, C_SLATE),
        ("scale12", "Best of 5 by crystal error (oracle)", "scale 1.2 · Crystal Oracle (upper bound)", True, C_SLATE),
    ]

    ax_l, ax_r = 325, 715
    bx_l, bx_r = 790, 1175
    y_top = 132
    row_h = 44

    parts.append(f'<text x="{ax_l}" y="106" font-size="15" font-weight="700" fill="{C_TEXT}">A. Bound Pocket Accuracy (RMSD ≤ 2.0 Å)</text>')
    parts.append(f'<text x="{bx_l}" y="106" font-size="15" font-weight="700" fill="{C_TEXT}">B. Two-Ligand Preference (15 proteins)</text>')

    oracle_y = y_top + 6 * row_h + 20
    parts.append(f'<rect x="24" y="{oracle_y - 10}" width="{W - 48}" height="{2 * row_h + 16}" rx="6" fill="{C_LIGHT_SLATE}" stroke="{C_GRID}"/>')
    parts.append(f'<line x1="24" y1="{oracle_y - 15}" x2="{W - 24}" y2="{oracle_y - 15}" stroke="{C_AXIS}" stroke-dasharray="5,4" stroke-width="1.2"/>')

    y_bot = oracle_y + 2 * row_h + 4
    for tick in range(0, 31, 5):
        x = ax_l + (tick / 30.0) * (ax_r - ax_l)
        parts.append(f'<line x1="{x:.1f}" y1="{y_top - 10}" x2="{x:.1f}" y2="{y_bot}" stroke="{C_GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{x:.1f}" y="{y_bot + 18}" text-anchor="middle" font-size="11.5" fill="{C_SUB}">{tick}</text>')
    parts.append(f'<text x="{(ax_l + ax_r)/2:.1f}" y="{y_bot + 38}" text-anchor="middle" font-size="12" fill="{C_SUB}">Accurate ligand-bound inputs (out of 30)</text>')

    for tick in range(0, 16, 3):
        x = bx_l + (tick / 15.0) * (bx_r - bx_l)
        parts.append(f'<line x1="{x:.1f}" y1="{y_top - 10}" x2="{x:.1f}" y2="{y_bot}" stroke="{C_GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{x:.1f}" y="{y_bot + 18}" text-anchor="middle" font-size="11.5" fill="{C_SUB}">{tick}</text>')
    parts.append(f'<text x="{(bx_l + bx_r)/2:.1f}" y="{y_bot + 38}" text-anchor="middle" font-size="12" fill="{C_SUB}">Proteins (out of 15)</text>')

    for idx, (arm, sel, label, is_ora, color) in enumerate(row_specs):
        row = master[(master["setting"] == arm) & (master["selector"] == sel)].iloc[0]
        y = (y_top + idx * row_h) if idx < 6 else (oracle_y + (idx - 6) * row_h)
        bar_y = y + 4
        bar_h = 24

        weight = "700" if (arm == "scale12" and "ipTM" in sel) else ("600" if is_ora else "400")
        lbl_col = C_SUB if is_ora else C_TEXT
        parts.append(f'<text x="{ax_l - 12}" y="{bar_y + 16}" text-anchor="end" font-size="12.5" font-weight="{weight}" fill="{lbl_col}">{esc(label)}</text>')

        acc = int(row["bound_accurate_of_30"])
        bw = (acc / 30.0) * (ax_r - ax_l)
        opacity = "0.74" if is_ora else "0.92"
        parts.append(f'<rect x="{ax_l}" y="{bar_y}" width="{bw:.1f}" height="{bar_h}" rx="3" fill="{color}" fill-opacity="{opacity}"/>')
        apo_note = ""
        if pd.notna(row["apo_accurate_of_15"]):
            apo_note = f"  (apo {int(row['apo_accurate_of_15'])}/15)"
        parts.append(
            f'<text x="{ax_l + bw + 8:.1f}" y="{bar_y + 16}" font-size="12" font-weight="700" fill="{C_TEXT}">'
            f'{acc}/30<tspan font-weight="400" fill="{C_SUB}" dx="4">{esc(apo_note.strip())}</tspan></text>'
        )

        n_own = int(row["both_own_of_15"])
        n_same = int(row["both_same_of_15"])
        n_swap = int(row["swap_or_tie_of_15"])
        x_cur = bx_l
        for count, scol, txt_col in [
            (n_own, C_TEAL, "#FFFFFF"),
            (n_same, "#E11D48", "#FFFFFF"),
            (n_swap, C_PURPLE, "#FFFFFF"),
        ]:
            if count > 0:
                seg_w = (count / 15.0) * (bx_r - bx_l)
                parts.append(f'<rect x="{x_cur:.1f}" y="{bar_y}" width="{seg_w:.1f}" height="{bar_h}" fill="{scol}" fill-opacity="{opacity}" stroke="{C_BG}" stroke-width="1"/>')
                if seg_w >= 20:
                    parts.append(f'<text x="{x_cur + seg_w/2:.1f}" y="{bar_y + 16}" text-anchor="middle" font-size="11.5" font-weight="700" fill="{txt_col}">{count}</text>')
                x_cur += seg_w

    sep_y = y_top + 3 * row_h - 4
    parts.append(f'<line x1="24" y1="{sep_y}" x2="{W - 24}" y2="{sep_y}" stroke="{C_GRID}" stroke-width="1"/>')

    # Clean dedicated bottom legend row (centered, zero overlap)
    leg_y = H - 18
    for lx, lcol, ltxt in [
        (465, C_TEAL, "Both A & B favor own crystal"),
        (690, "#E11D48", "Both favor same crystal (single-structure bias)"),
        (1010, C_PURPLE, "Swap / Tie"),
    ]:
        parts.append(f'<rect x="{lx}" y="{leg_y - 11}" width="12" height="12" rx="2" fill="{lcol}"/>')
        parts.append(f'<text x="{lx + 18}" y="{leg_y}" font-size="12" fill="{C_TEXT}">{esc(ltxt)}</text>')

    parts.append("</svg>\n")
    save_svg_and_png("fig1_master_comparison", "".join(parts), out_dir)


def make_fig2_protein_landscape(out_dir: Path) -> None:
    """Figure 2: per-protein best-of-5 vs rank-0 pocket RMSD (sampling miss vs selection miss).

Reads results/benchmark/sampling_diagnostics_by_input.csv.
"""
    diag = pd.read_csv(ROOT / "results/benchmark/sampling_diagnostics_by_input.csv")
    bound = diag[diag["state"].isin(["A", "B"])].copy()
    prot_order = bound.groupby("protein")["rank0_rmsd"].max().sort_values(ascending=False).index.tolist()

    W, H = 1220, 645
    parts: List[str] = [svg_header(W, H)]
    parts.append(
        f'<text x="36" y="40" font-size="22" font-weight="700" fill="{C_TEXT}">'
        f'Figure 2. Per-Protein Sampling vs. Selection Landscape (Ligand-Bound States A &amp; B)</text>'
    )
    parts.append(
        f'<text x="36" y="64" font-size="13" fill="{C_SUB}">'
        f'Barbells connect Best-of-5 Oracle RMSD (filled circle) to Boltz Rank-0 RMSD (open diamond). Crossing 2.0 Å = selection miss; staying &gt; 2.0 Å = 0/5 sampling miss.</text>'
    )

    panels = [
        ("scale15", "A", "step_scale 1.5 · Ligand A", 140, 385),
        ("scale15", "B", "step_scale 1.5 · Ligand B", 410, 655),
        ("scale12", "A", "step_scale 1.2 · Ligand A", 680, 925),
        ("scale12", "B", "step_scale 1.2 · Ligand B", 950, 1195),
    ]
    max_rmsd = 10.5
    y_top = 112
    row_h = 31
    y_bot = y_top + len(prot_order) * row_h

    for i, prot in enumerate(prot_order):
        ry = y_top + i * row_h
        if i % 2 == 0:
            parts.append(f'<rect x="28" y="{ry}" width="{W - 44}" height="{row_h}" fill="#F8FAFC"/>')
        parts.append(f'<text x="128" y="{ry + 20}" text-anchor="end" font-size="12.5" font-weight="600" fill="{C_TEXT}">{esc(prot)}</text>')

    for arm, state, title, x0, x1 in panels:
        parts.append(f'<text x="{(x0 + x1)/2:.1f}" y="96" text-anchor="middle" font-size="13.5" font-weight="700" fill="{C_TEXT}">{esc(title)}</text>')
        x_cut = x0 + (2.0 / max_rmsd) * (x1 - x0)
        parts.append(f'<rect x="{x0}" y="{y_top}" width="{x_cut - x0:.1f}" height="{y_bot - y_top}" fill="{C_LIGHT_TEAL}" fill-opacity="0.35"/>')
        for tick in (0, 2, 4, 6, 8, 10):
            tx = x0 + (tick / max_rmsd) * (x1 - x0)
            stroke = C_TEAL if tick == 2 else C_GRID
            dash = 'stroke-dasharray="4,3"' if tick == 2 else ""
            sw = "1.5" if tick == 2 else "1"
            parts.append(f'<line x1="{tx:.1f}" y1="{y_top}" x2="{tx:.1f}" y2="{y_bot}" stroke="{stroke}" stroke-width="{sw}" {dash}/>')
            parts.append(f'<text x="{tx:.1f}" y="{y_bot + 16}" text-anchor="middle" font-size="11" fill="{C_SUB}">{tick}</text>')
        parts.append(f'<text x="{(x0 + x1)/2:.1f}" y="{y_bot + 34}" text-anchor="middle" font-size="11.5" fill="{C_SUB}">Pocket Cα RMSD (Å)</text>')

        sub = bound[(bound["arm"] == arm) & (bound["state"] == state)].set_index("protein")
        for i, prot in enumerate(prot_order):
            r = sub.loc[prot]
            cy = y_top + i * row_h + row_h / 2
            x_best = x0 + (min(float(r["best_rmsd"]), max_rmsd) / max_rmsd) * (x1 - x0)
            x_r0 = x0 + (min(float(r["rank0_rmsd"]), max_rmsd) / max_rmsd) * (x1 - x0)
            status = str(r["status"])
            col = C_TEAL if status == "rank0_accurate" else (C_ORANGE if status == "selection_miss" else C_RED)

            parts.append(f'<line x1="{x_best:.1f}" y1="{cy:.1f}" x2="{x_r0:.1f}" y2="{cy:.1f}" stroke="{col}" stroke-width="2.4"/>')
            parts.append(f'<circle cx="{x_best:.1f}" cy="{cy:.1f}" r="4.6" fill="{col}"/>')
            d = 5.2
            pts = f"{x_r0:.1f},{cy-d:.1f} {x_r0+d:.1f},{cy:.1f} {x_r0:.1f},{cy+d:.1f} {x_r0-d:.1f},{cy:.1f}"
            parts.append(f'<polygon points="{pts}" fill="#FFFFFF" stroke="{col}" stroke-width="2"/>')

    ly = H - 16
    items = [
        (140, C_TEAL, "Rank-0 accurate (≤ 2.0 Å)"),
        (360, C_ORANGE, "Selection miss (≥1/5 accurate, rank 0 wrong)"),
        (690, C_RED, "Sampling miss (0/5 accurate)"),
    ]
    for lx, col, txt in items:
        parts.append(f'<circle cx="{lx}" cy="{ly - 4}" r="5" fill="{col}"/>')
        parts.append(f'<text x="{lx + 11}" y="{ly}" font-size="12" fill="{C_TEXT}">{esc(txt)}</text>')
    parts.append(f'<circle cx="930" cy="{ly - 4}" r="4.5" fill="{C_TEXT}"/>')
    parts.append(f'<text x="940" y="{ly}" font-size="12" fill="{C_TEXT}">Best of 5</text>')
    d = 5.0
    parts.append(f'<polygon points="1030,{ly-4-d} {1030+d},{ly-4} 1030,{ly-4+d} {1030-d},{ly-4}" fill="#FFF" stroke="{C_TEXT}" stroke-width="1.8"/>')
    parts.append(f'<text x="1042" y="{ly}" font-size="12" fill="{C_TEXT}">Boltz Rank 0</text>')

    parts.append("</svg>\n")
    save_svg_and_png("fig2_protein_landscape", "".join(parts), out_dir)


def make_fig3_warning_evaluation(out_dir: Path) -> None:
    """Figure 3: equal-effort warning comparison (TP/FP) and LOPO standardized coefficients.

Reads results/pocket_warning/warning_comparison_summary.csv, lopo_fold_coefficients.csv and
results/supplementary/supplementary_summary.json (footnote statistics).
"""
    ws = pd.read_csv(ROOT / "results/pocket_warning/warning_comparison_summary.csv")
    folds = pd.read_csv(ROOT / "results/pocket_warning/lopo_fold_coefficients.csv")
    comb = ws[ws["scope"] == "combined"].copy()

    W, H = 1200, 495
    parts: List[str] = [svg_header(W, H)]
    parts.append(
        f'<text x="36" y="40" font-size="22" font-weight="700" fill="{C_TEXT}">'
        f'Figure 3. Pocket-Error Warning Performance (LOPO) and Learned Feature Weights</text>'
    )
    parts.append(
        f'<text x="36" y="64" font-size="13.5" fill="{C_SUB}">'
        f'300 ligand-bound predictions across 15 proteins · Leave-One-Protein-Out L2 logistic regression (C = 1.0, fixed)</text>'
    )

    ax0, ax1 = 240, 610
    ay0 = 132
    bar_gap = 64
    parts.append(f'<text x="36" y="104" font-size="15" font-weight="700" fill="{C_TEXT}">A. Equal-Effort Warnings (Top 2/10 × 30 blocks = 60 warnings)</text>')

    oracle_max = int(comb["oracle_catchable_at_k"].iloc[0])
    total_warn = int(comb["warnings_issued"].iloc[0])
    x_ora = ax0 + (oracle_max / float(total_warn)) * (ax1 - ax0)
    ay_end = ay0 + 4 * bar_gap - 12
    for tick in range(0, total_warn + 1, 10):
        tx = ax0 + (tick / float(total_warn)) * (ax1 - ax0)
        parts.append(f'<line x1="{tx:.1f}" y1="{ay0 - 8}" x2="{tx:.1f}" y2="{ay_end}" stroke="{C_GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{tx:.1f}" y="{ay_end + 18}" text-anchor="middle" font-size="11.5" fill="{C_SUB}">{tick}</text>')
    parts.append(f'<line x1="{x_ora:.1f}" y1="{ay0 - 12}" x2="{x_ora:.1f}" y2="{ay_end}" stroke="{C_TEAL}" stroke-dasharray="5,4" stroke-width="1.6"/>')
    parts.append(f'<text x="{x_ora:.1f}" y="{ay0 - 16}" text-anchor="middle" font-size="11" font-weight="700" fill="{C_TEAL}">Oracle max ({oracle_max})</text>')
    parts.append(f'<text x="{(ax0 + ax1)/2:.1f}" y="{ay_end + 38}" text-anchor="middle" font-size="12" fill="{C_SUB}">Warnings issued (out of {total_warn})</text>')

    method_order = [
        ("ml_risk", "ML Risk (4 features, LOPO)", C_BLUE),
        ("confidence_score", "Boltz Confidence (lowest)", C_TEAL),
        ("ligand_iptm", "Ligand ipTM (lowest)", C_ORANGE),
        ("local_pocket_plddt", "Local Pocket pLDDT (lowest)", C_PURPLE),
    ]
    for i, (col, label, color) in enumerate(method_order):
        r = comb[comb["column"] == col].iloc[0]
        tp = int(r["errors_caught_tp"])
        fp = int(r["false_alarms_fp"])
        auroc = float(r["auroc"])
        y = ay0 + i * bar_gap
        bh = 28

        parts.append(f'<text x="{ax0 - 12}" y="{y + 18}" text-anchor="end" font-size="12.5" font-weight="600" fill="{C_TEXT}">{esc(label)}</text>')
        w_tp = (tp / float(total_warn)) * (ax1 - ax0)
        w_fp = (fp / float(total_warn)) * (ax1 - ax0)
        parts.append(f'<rect x="{ax0}" y="{y}" width="{w_tp:.1f}" height="{bh}" rx="3" fill="{color}"/>')
        parts.append(f'<rect x="{ax0 + w_tp:.1f}" y="{y}" width="{w_fp:.1f}" height="{bh}" fill="#E2E8F0"/>')
        parts.append(f'<text x="{ax0 + w_tp/2:.1f}" y="{y + 18}" text-anchor="middle" font-size="12" font-weight="700" fill="#FFFFFF">{tp} TP</text>')
        parts.append(f'<text x="{ax0 + w_tp + w_fp/2:.1f}" y="{y + 18}" text-anchor="middle" font-size="11.5" fill="{C_SUB}">{fp} FP</text>')
        parts.append(f'<text x="{ax0}" y="{y + 44}" font-size="11.5" fill="{C_SUB}">Precision@2: {tp/float(total_warn)*100:.1f}%  ·  Overall AUROC: <tspan font-weight="700" fill="{C_TEXT}">{auroc:.3f}</tspan></text>')

    bx0, bx1 = 835, 1155
    parts.append(f'<text x="665" y="104" font-size="15" font-weight="700" fill="{C_TEXT}">B. LOPO Weights (Mean &amp; [Min, Max] Across 15 Folds)</text>')
    c_min, c_max = -2.0, 0.7
    def cx(val: float) -> float:
        return bx0 + ((val - c_min) / (c_max - c_min)) * (bx1 - bx0)

    x_zero = cx(0.0)
    for tick in (-2.0, -1.5, -1.0, -0.5, 0.0, 0.5):
        tx = cx(tick)
        sw = "1.6" if tick == 0.0 else "1"
        sc = C_AXIS if tick == 0.0 else C_GRID
        parts.append(f'<line x1="{tx:.1f}" y1="{ay0 - 8}" x2="{tx:.1f}" y2="{ay_end}" stroke="{sc}" stroke-width="{sw}"/>')
        parts.append(f'<text x="{tx:.1f}" y="{ay_end + 18}" text-anchor="middle" font-size="11.5" fill="{C_SUB}">{tick:+.1f}</text>')
    parts.append(f'<text x="{(bx0 + bx1)/2:.1f}" y="{ay_end + 38}" text-anchor="middle" font-size="12" fill="{C_SUB}">Standardized log-odds weight (← safer | riskier →)</text>')

    coef_specs = [
        ("coef_confidence_score", "Overall confidence", C_TEAL),
        ("coef_peer_pocket_rmsd_median", "Peer pocket RMSD", C_RED),
        ("coef_local_pocket_plddt", "Local pocket pLDDT*", C_ORANGE),
        ("coef_ligand_iptm", "Ligand ipTM", C_SLATE),
    ]
    for i, (ccol, clabel, col) in enumerate(coef_specs):
        vals = folds[ccol].to_numpy()
        mean_v = float(vals.mean())
        lo_v, hi_v = float(vals.min()), float(vals.max())
        y = ay0 + i * bar_gap + 14

        parts.append(f'<text x="{bx0 - 12}" y="{y + 4}" text-anchor="end" font-size="12.5" font-weight="600" fill="{C_TEXT}">{esc(clabel)}</text>')
        x_m = cx(mean_v)
        bx_start = min(x_zero, x_m)
        bw = abs(x_m - x_zero)
        parts.append(f'<rect x="{bx_start:.1f}" y="{y - 11}" width="{bw:.1f}" height="22" rx="3" fill="{col}" fill-opacity="0.82"/>')
        x_lo, x_hi = cx(lo_v), cx(hi_v)
        parts.append(f'<line x1="{x_lo:.1f}" y1="{y}" x2="{x_hi:.1f}" y2="{y}" stroke="{C_TEXT}" stroke-width="2"/>')
        parts.append(f'<line x1="{x_lo:.1f}" y1="{y - 5}" x2="{x_lo:.1f}" y2="{y + 5}" stroke="{C_TEXT}" stroke-width="2"/>')
        parts.append(f'<line x1="{x_hi:.1f}" y1="{y - 5}" x2="{x_hi:.1f}" y2="{y + 5}" stroke="{C_TEXT}" stroke-width="2"/>')
        if mean_v < -0.5:
            parts.append(f'<text x="{x_lo - 4:.1f}" y="{y + 24}" text-anchor="start" font-size="11.5" font-weight="700" fill="{C_TEXT}">{mean_v:+.2f} [{lo_v:+.2f}, {hi_v:+.2f}]</text>')
        else:
            parts.append(f'<text x="{x_hi + 8:.1f}" y="{y + 4}" text-anchor="start" font-size="11.5" font-weight="700" fill="{C_TEXT}">{mean_v:+.2f}</text>')

    # Full-width centered footnote; r and VIF come from results/supplementary (section f), not literals
    supp = load_supplementary()
    r_conf_plddt = supp["f_collinearity"]["pearson"]["local_pocket_plddt"]["confidence_score"]
    vif_plddt = supp["f_collinearity"]["vif"]["local_pocket_plddt"]
    parts.append(
        f'<text x="36" y="{H - 16}" font-size="11.2" fill="{C_SUB}">'
        f'*Bars: 15-fold LOPO mean; whiskers: [min, max] across folds. Local pocket pLDDT correlates strongly with confidence_score '
        f'(r = {r_conf_plddt:+.3f}, VIF = {vif_plddt:.2f}), causing a suppressor sign flip.</text>'
    )

    parts.append("</svg>\n")
    save_svg_and_png("fig3_warning_evaluation", "".join(parts), out_dir)


def make_fig4_confident_collapse_cases(out_dir: Path) -> None:
    """Figure 4: confidence and peer disagreement vs true pocket error (300 bound samples + callouts).

Reads results/pocket_warning/heldout_risk_scores.csv.
"""
    oof = pd.read_csv(ROOT / "results/pocket_warning/heldout_risk_scores.csv")

    W, H = 1220, 545
    parts: List[str] = [svg_header(W, H)]
    parts.append(
        f'<text x="36" y="40" font-size="22" font-weight="700" fill="{C_TEXT}">'
        f'Figure 4. Why Uncertainty Warnings Have a Ceiling: Confident Collapse vs. Peer Consensus</text>'
    )
    parts.append(
        f'<text x="36" y="64" font-size="13.5" fill="{C_SUB}">'
        f'All 300 ligand-bound predictions (scale15 + scale12). Teal = accurate (≤ 2.0 Å), Red = wrong pocket (&gt; 2.0 Å). Shaded regions mark overconfident failure regimes.</text>'
    )

    y0, y1 = 112, 448
    y_max = 10.6
    def py(rmsd: float) -> float:
        return y1 - (min(rmsd, y_max) / y_max) * (y1 - y0)

    y_cut = py(2.0)

    # --- Panel A: confidence_score vs own_pocket_rmsd ---
    ax0, ax1 = 80, 575
    c_min, c_max = 0.80, 0.99
    def px_a(val: float) -> float:
        return ax0 + ((val - c_min) / (c_max - c_min)) * (ax1 - ax0)

    parts.append(f'<text x="{ax0}" y="96" font-size="15" font-weight="700" fill="{C_TEXT}">A. Overall Confidence vs. Pocket Error</text>')
    parts.append(f'<rect x="{px_a(0.90):.1f}" y="{y0}" width="{ax1 - px_a(0.90):.1f}" height="{y_cut - y0:.1f}" fill="{C_LIGHT_RED}" fill-opacity="0.45"/>')
    parts.append(f'<text x="{px_a(0.945):.1f}" y="{y0 + 18}" text-anchor="middle" font-size="11.5" font-weight="700" fill="{C_RED}">Overconfident Error Zone</text>')

    for yt in (0, 2, 4, 6, 8, 10):
        yy = py(yt)
        stroke = C_TEAL if yt == 2 else C_GRID
        dash = 'stroke-dasharray="5,4"' if yt == 2 else ""
        parts.append(f'<line x1="{ax0}" y1="{yy:.1f}" x2="{ax1}" y2="{yy:.1f}" stroke="{stroke}" stroke-width="{"1.5" if yt==2 else "1"}" {dash}/>')
        parts.append(f'<text x="{ax0 - 10}" y="{yy + 4:.1f}" text-anchor="end" font-size="11.5" fill="{C_SUB}">{yt}</text>')
    for xt in (0.80, 0.85, 0.90, 0.95):
        xx = px_a(xt)
        parts.append(f'<line x1="{xx:.1f}" y1="{y0}" x2="{xx:.1f}" y2="{y1}" stroke="{C_GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{xx:.1f}" y="{y1 + 18}" text-anchor="middle" font-size="11.5" fill="{C_SUB}">{xt:.2f}</text>')
    parts.append(f'<rect x="{ax0}" y="{y0}" width="{ax1 - ax0}" height="{y1 - y0}" fill="none" stroke="{C_AXIS}" stroke-width="1"/>')
    parts.append(f'<text x="{(ax0 + ax1)/2:.1f}" y="{y1 + 40}" text-anchor="middle" font-size="12.5" fill="{C_TEXT}">Boltz confidence_score</text>')
    parts.append(f'<text x="26" y="{(y0 + y1)/2:.1f}" text-anchor="middle" font-size="12.5" fill="{C_TEXT}" transform="rotate(-90 26 {(y0 + y1)/2:.1f})">Pocket Cα RMSD to Own Crystal (Å)</text>')

    for _, r in oof.iterrows():
        cx = px_a(max(c_min, min(c_max, float(r["confidence_score"]))))
        cy = py(float(r["own_pocket_rmsd"]))
        col = C_RED if int(r["wrong_pocket"]) == 1 else C_TEAL
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.6" fill="{col}" fill-opacity="0.62" stroke="#FFFFFF" stroke-width="0.4"/>')

    # Callout boxes on Panel A; anchors and ranges are computed from the held-out table
    def _case(job: str, arm: str | None = None) -> pd.DataFrame:
        sub = oof[(oof["protein"] + "_" + oof["state"]) == job]
        return sub if arm is None else sub[sub["arm"] == arm]
    aurka = _case("AURKA_B")
    hsp_pyl = pd.concat([_case("HSP90AA1_B"), _case("PYL2_B")])
    n_aurka_wrong = int(aurka["wrong_pocket"].sum())
    ann_a = [
        (float(aurka["confidence_score"].median()), float(aurka["own_pocket_rmsd"].median()), 96, py(9.20), 178,
         f"AURKA_B ({n_aurka_wrong}/{len(aurka)} wrong)"),
        (float(hsp_pyl["confidence_score"].median()), float(hsp_pyl["own_pocket_rmsd"].median()), 96, py(6.35), 252,
         f"HSP90AA1_B & PYL2_B (conf {hsp_pyl['confidence_score'].min():.2f}–{hsp_pyl['confidence_score'].max():.2f})"),
    ]
    for dx, dy, box_x, box_y, box_w, txt in ann_a:
        parts.append(f'<line x1="{px_a(dx):.1f}" y1="{py(dy):.1f}" x2="{box_x + box_w/2:.1f}" y2="{box_y + 22:.1f}" stroke="{C_TEXT}" stroke-width="1.2"/>')
        parts.append(f'<rect x="{box_x:.1f}" y="{box_y:.1f}" width="{box_w:.1f}" height="22" rx="4" fill="#FFFFFF" stroke="{C_RED}" stroke-width="1.1"/>')
        parts.append(f'<text x="{box_x + box_w/2:.1f}" y="{box_y + 15:.1f}" text-anchor="middle" font-size="11" font-weight="700" fill="{C_RED}">{esc(txt)}</text>')

    # --- Panel B: peer_pocket_rmsd_median vs own_pocket_rmsd ---
    bx0, bx1 = 665, 1185
    max_peer = float(oof["peer_pocket_rmsd_median"].max())
    p_min, p_max = 0.0, max(8.5, max_peer + 0.4)
    def px_b(val: float) -> float:
        return bx0 + ((min(val, p_max) - p_min) / (p_max - p_min)) * (bx1 - bx0)

    parts.append(f'<text x="{bx0}" y="96" font-size="15" font-weight="700" fill="{C_TEXT}">B. Intra-Ensemble Peer Disagreement vs. Pocket Error</text>')
    parts.append(f'<rect x="{bx0}" y="{y0}" width="{px_b(1.0) - bx0:.1f}" height="{y_cut - y0:.1f}" fill="{C_LIGHT_RED}" fill-opacity="0.45"/>')
    parts.append(f'<text x="{bx0 + 8:.1f}" y="{py(8.15):.1f}" text-anchor="start" font-size="11" font-weight="700" fill="{C_RED}">Tight-Consensus Errors (≤ 1 Å)</text>')

    for yt in (0, 2, 4, 6, 8, 10):
        yy = py(yt)
        stroke = C_TEAL if yt == 2 else C_GRID
        dash = 'stroke-dasharray="5,4"' if yt == 2 else ""
        parts.append(f'<line x1="{bx0}" y1="{yy:.1f}" x2="{bx1}" y2="{yy:.1f}" stroke="{stroke}" stroke-width="{"1.5" if yt==2 else "1"}" {dash}/>')
        parts.append(f'<text x="{bx0 - 10}" y="{yy + 4:.1f}" text-anchor="end" font-size="11.5" fill="{C_SUB}">{yt}</text>')
    for xt in range(0, int(p_max) + 1, 2):
        xx = px_b(xt)
        parts.append(f'<line x1="{xx:.1f}" y1="{y0}" x2="{xx:.1f}" y2="{y1}" stroke="{C_GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{xx:.1f}" y="{y1 + 18}" text-anchor="middle" font-size="11.5" fill="{C_SUB}">{xt}</text>')
    parts.append(f'<rect x="{bx0}" y="{y0}" width="{bx1 - bx0}" height="{y1 - y0}" fill="none" stroke="{C_AXIS}" stroke-width="1"/>')
    parts.append(f'<text x="{(bx0 + bx1)/2:.1f}" y="{y1 + 40}" text-anchor="middle" font-size="12.5" fill="{C_TEXT}">Median Pocket RMSD to 4 Peers (Å)</text>')

    for _, r in oof.iterrows():
        cx = px_b(float(r["peer_pocket_rmsd_median"]))
        cy = py(float(r["own_pocket_rmsd"]))
        col = C_RED if int(r["wrong_pocket"]) == 1 else C_TEAL
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.6" fill="{col}" fill-opacity="0.62" stroke="#FFFFFF" stroke-width="0.4"/>')

    # Callout pills on Panel B; anchors and quoted values are computed from the held-out table
    s12_collapse = pd.concat([_case("PYL2_B", "scale12"), _case("HSP90AA1_B", "scale12")])
    peer_max = float(s12_collapse["peer_pocket_rmsd_median"].max())
    ren0 = _case("REN_B", "scale12").sort_values("rank").iloc[0]
    mapk = _case("MAPK14_A", "scale15").sort_values("rank")
    mapk_best = mapk.sort_values("own_pocket_rmsd").iloc[0]
    callouts_b = [
        (float(s12_collapse["peer_pocket_rmsd_median"].median()), float(s12_collapse["own_pocket_rmsd"].median()), 800, py(6.75), 372, C_RED,
         f"PYL2_B & HSP90AA1_B (s12): {int(s12_collapse['wrong_pocket'].sum())}/{len(s12_collapse)} wrong, peer ≤ {peer_max:.2f} Å"),
        (float(ren0["peer_pocket_rmsd_median"]), float(ren0["own_pocket_rmsd"]), 800, py(4.55), 372, C_BLUE,
         f"REN_B (s12): ML drops r0 outlier ({ren0['peer_pocket_rmsd_median']:.2f} Å) → r1"),
        (float(mapk_best["peer_pocket_rmsd_median"]), float(mapk_best["own_pocket_rmsd"]), 800, py(1.45), 372, C_ORANGE,
         f"MAPK14_A (s15): true r{int(mapk_best['rank'])} ({mapk_best['own_pocket_rmsd']:.2f} Å) is minority"),
    ]
    for dx, dy, box_x, box_y, box_w, col, txt in callouts_b:
        parts.append(f'<circle cx="{px_b(dx):.1f}" cy="{py(dy):.1f}" r="6.5" fill="none" stroke="{col}" stroke-width="2.2"/>')
        parts.append(f'<line x1="{px_b(dx):.1f}" y1="{py(dy):.1f}" x2="{box_x:.1f}" y2="{box_y + 11:.1f}" stroke="{col}" stroke-width="1.4"/>')
        parts.append(f'<rect x="{box_x:.1f}" y="{box_y:.1f}" width="{box_w:.1f}" height="22" rx="4" fill="#FFFFFF" stroke="{col}" stroke-width="1.2"/>')
        parts.append(f'<text x="{box_x + box_w/2:.1f}" y="{box_y + 15:.1f}" text-anchor="middle" font-size="11" font-weight="700" fill="{col}">{esc(txt)}</text>')

    n_acc = int((oof["wrong_pocket"] == 0).sum())
    n_err = int((oof["wrong_pocket"] == 1).sum())
    ly_leg = H - 16
    parts.append(f'<circle cx="420" cy="{ly_leg - 4}" r="5" fill="{C_TEAL}" fill-opacity="0.85"/>')
    parts.append(f'<text x="432" y="{ly_leg}" font-size="12" fill="{C_TEXT}">Accurate pocket (≤ 2.0 Å; n = {n_acc})</text>')
    parts.append(f'<circle cx="675" cy="{ly_leg - 4}" r="5" fill="{C_RED}" fill-opacity="0.85"/>')
    parts.append(f'<text x="687" y="{ly_leg}" font-size="12" fill="{C_TEXT}">Wrong pocket (&gt; 2.0 Å; n = {n_err})</text>')

    parts.append("</svg>\n")
    save_svg_and_png("fig4_confident_collapse_cases", "".join(parts), out_dir)


def main() -> None:
    """Draw figures 1 to 4 into --out-dir."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="where to write the figures")
    out_dir = ap.parse_args().out_dir
    make_fig1_master_comparison(out_dir)
    make_fig2_protein_landscape(out_dir)
    make_fig3_warning_evaluation(out_dir)
    make_fig4_confident_collapse_cases(out_dir)


if __name__ == "__main__":
    main()
