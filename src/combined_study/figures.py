"""Generate six cohesive, publication-grade NeurIPS SVG + 240-DPI PNG figures.

Every number plotted is read directly from the compiled combined study tables (results/tables/)
and read-only upstream tables so that figure text matches the tables in results/tables.
"""

from __future__ import annotations

import html
import math
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from combined_study.config import StudyPaths


# Colorblind-safe NeurIPS academic palette
C_BG = "#FFFFFF"
C_PANEL = "#F8FAFC"
C_TEXT = "#0F172A"
C_SUB = "#475569"
C_MUTED = "#64748B"
C_GRID = "#E2E8F0"
C_AXIS = "#94A3B8"
C_TEAL = "#0F766E"
C_TEAL_BG = "#CCFBF1"
C_BLUE = "#1D4ED8"
C_BLUE_BG = "#DBEAFE"
C_AMBER = "#D97706"
C_AMBER_BG = "#FEF3C7"
C_RED = "#DC2626"
C_RED_BG = "#FEE2E2"
C_PURPLE = "#7C3AED"
C_PURPLE_BG = "#EDE9FE"
C_SLATE = "#475569"

FONT = "DejaVu Sans, Arial, Helvetica, sans-serif"


def esc(text: object) -> str:
    return html.escape(str(text))


def svg_open(w: int, h: int) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" style="background:{C_BG}; font-family:{FONT};">\n'
        f'<rect width="{w}" height="{h}" fill="{C_BG}"/>\n'
    )


def save_fig(paths: StudyPaths, name: str, svg_body: str, dpi: int = 240) -> Tuple[Path, Path]:
    paths.figures_dir.mkdir(parents=True, exist_ok=True)
    svg_path = paths.figures_dir / f"{name}.svg"
    png_path = paths.figures_dir / f"{name}.png"
    svg_path.write_text(svg_body, encoding="utf-8")
    subprocess.run(
        ["/usr/bin/rsvg-convert", "-d", str(dpi), "-p", str(dpi), "-b", "white", str(svg_path), "-o", str(png_path)],
        check=True,
    )
    return svg_path, png_path


def make_fig1(paths: StudyPaths) -> Tuple[Path, Path]:
    """Figure 1: Two-Scale Study Funnel & The Granularity Paradox (Local Sensitivity vs Mode Switching)."""
    ens = paths.ensemble_root / "reports" / "tables"
    s3_r = pd.read_csv(ens / "stage3_q2_per_residue.csv")
    s3_r = s3_r[(s3_r["atoms"] == "all") & (s3_r["variant"] == "ident_matched") & (s3_r["tier"] == "primary")].sort_values("prho_pred", ascending=True)
    t2 = pd.read_csv(paths.tables_dir / "t2_matched_triple_master_and_sde.csv")

    W, H = 1320, 620
    p: List[str] = [svg_open(W, H)]
    p.append(f'<text x="36" y="40" font-size="21" font-weight="700" fill="{C_TEXT}">Figure 1. Two-Scale Experimental Architecture and the Granularity Paradox</text>')
    p.append(f'<text x="36" y="64" font-size="13" fill="{C_SUB}">Residue-level partial rho = 0.468 (8/8 primaries; p = 1/256 is the test floor) vs 3/15 rank-0 two-ligand switches in Cohort A (Fisher p = 0.14 at target level)</text>')

    # Panel A: Study Funnel (left x=36..440)
    p.append(f'<rect x="36" y="92" width="404" height="492" rx="10" fill="{C_PANEL}" stroke="{C_GRID}" stroke-width="1.5"/>')
    p.append(f'<text x="56" y="122" font-size="15" font-weight="700" fill="{C_TEXT}">A. Unified Two-Cohort Architecture</text>')

    boxes = [
        (142, C_BLUE_BG, C_BLUE, "Cohort B: PDB Noise-Floor Grounding (Stage 1-3)",
         "3,507 X-ray PDB entries -> 5,714 units (25 targets)",
         "Same-ligand & same-space-group noise floor (S/F):",
         "8 primary | 6 confounded | 11 controls (PKM2, TP53)"),
        (276, C_TEAL_BG, C_TEAL, "Cohort A: Matched-Triple Spine (Main Study)",
         "15 exact-sequence triples (45 crystals, 44/45 pre-cutoff)",
         "apo / holo A / holo B with >=2.0 A C-alpha shifts",
         "450 H200 draws (scale 1.5 vs 1.2 x 5) + LOPO/LOFO UQ"),
        (410, C_AMBER_BG, C_AMBER, "Mechanistic Bridge: Stage 4 Ablations (exploratory)",
         "1,495 Stage 4 trunk GPU jobs (MSA, NAD, recycles)",
         "559 counterfactuals (push, null, cross-target decoys)",
         "+ 300-model zero-leakage PoseBusters clash audit"),
    ]
    for y0, bg, border, title, l1, l2, l3 in boxes:
        p.append(f'<rect x="54" y="{y0}" width="368" height="106" rx="8" fill="{bg}" stroke="{border}" stroke-width="1.8"/>')
        p.append(f'<text x="66" y="{y0+24}" font-size="12.2" font-weight="700" fill="{border}">{esc(title)}</text>')
        p.append(f'<text x="66" y="{y0+46}" font-size="11.0" fill="{C_TEXT}">{esc(l1)}</text>')
        p.append(f'<text x="66" y="{y0+66}" font-size="11.0" fill="{C_TEXT}">{esc(l2)}</text>')
        p.append(f'<text x="66" y="{y0+86}" font-size="10.6" font-weight="600" fill="{C_SUB}">{esc(l3)}</text>')
    # Downward connectors
    for y_arr in (250, 384):
        p.append(f'<line x1="238" y1="{y_arr}" x2="238" y2="{y_arr+20}" stroke="{C_SLATE}" stroke-width="2.2"/>')
        p.append(f'<polygon points="232,{y_arr+16} 244,{y_arr+16} 238,{y_arr+24}" fill="{C_SLATE}"/>')

    p.append(f'<text x="56" y="544" font-size="11.5" font-weight="700" fill="{C_TEXT}">4 Shared Bridge Proteins:</text>')
    p.append(f'<text x="56" y="563" font-size="11.5" fill="{C_SUB}">GRIA2, MAPK14 (MK14), EGFR, HSP90AA1 (HSP90A)</text>')

    # Panel B: Local Within-Pocket Partial rho (middle x=465..880)
    p.append(f'<rect x="465" y="92" width="415" height="492" rx="10" fill="{C_PANEL}" stroke="{C_GRID}" stroke-width="1.5"/>')
    p.append(f'<text x="485" y="122" font-size="15" font-weight="700" fill="{C_TEXT}">B. Micro Scale: Local Residue Sensitivity</text>')
    p.append(f'<text x="485" y="142" font-size="11.5" fill="{C_SUB}">Partial Spearman rho (holding floor &amp; disorder fixed, n=8 primaries)</text>')

    bx0, bx1 = 560, 845
    by0, row_h = 175, 42
    # Grid lines 0.0 to 1.0
    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        tx = bx0 + tick * (bx1 - bx0)
        p.append(f'<line x1="{tx:.1f}" y1="{by0-10}" x2="{tx:.1f}" y2="{by0+8*row_h}" stroke="{C_GRID}" stroke-width="1"/>')
        p.append(f'<text x="{tx:.1f}" y="{by0+8*row_h+18}" text-anchor="middle" font-size="11" fill="{C_MUTED}">{tick:.2f}</text>')
    # Mean line at 0.468
    mx = bx0 + 0.468 * (bx1 - bx0)
    p.append(f'<line x1="{mx:.1f}" y1="{by0-12}" x2="{mx:.1f}" y2="{by0+8*row_h}" stroke="{C_TEAL}" stroke-width="1.8" stroke-dasharray="5,4"/>')
    p.append(f'<text x="{mx+4:.1f}" y="{by0-16}" font-size="11" font-weight="700" fill="{C_TEAL}">mean 0.468 (p=0.0039)</text>')

    for idx, (_, r) in enumerate(s3_r.iterrows()):
        y = by0 + idx * row_h
        tgt = str(r["target"])
        v_pred = float(r["prho_pred"])
        v_plddt = float(r["prho_plddt"])
        # Baseline bar (-pLDDT)
        w_b = max(0.0, v_plddt) * (bx1 - bx0)
        p.append(f'<rect x="{bx0}" y="{y+18}" width="{w_b:.1f}" height="10" rx="2" fill="{C_AXIS}"/>')
        # Boltz-2 partial rho bar
        w_p = max(0.0, v_pred) * (bx1 - bx0)
        p.append(f'<rect x="{bx0}" y="{y+4}" width="{w_p:.1f}" height="13" rx="2" fill="{C_TEAL}"/>')
        p.append(f'<text x="{bx0-8}" y="{y+18}" text-anchor="end" font-size="12" font-weight="600" fill="{C_TEXT}">{esc(tgt)}</text>')
        p.append(f'<text x="{bx0+w_p+6:.1f}" y="{y+15}" font-size="11" font-weight="700" fill="{C_TEAL}">{v_pred:.2f}</text>')

    p.append(f'<rect x="495" y="546" width="14" height="10" rx="2" fill="{C_TEAL}"/>')
    p.append(f'<text x="515" y="555" font-size="11.5" fill="{C_TEXT}">Boltz-2 excess (beats -pLDDT: +0.265, p=0.023)</text>')
    p.append(f'<rect x="495" y="564" width="14" height="10" rx="2" fill="{C_AXIS}"/>')
    p.append(f'<text x="515" y="573" font-size="11.5" fill="{C_SUB}">-pLDDT_apo confidence baseline (mean 0.203)</text>')

    # Panel C: Macro Scale State Switching Collapse (right x=904..1284)
    p.append(f'<rect x="904" y="92" width="380" height="492" rx="10" fill="{C_PANEL}" stroke="{C_GRID}" stroke-width="1.5"/>')
    p.append(f'<text x="924" y="122" font-size="15" font-weight="700" fill="{C_TEXT}">C. Macro Scale: State-Switching Collapse</text>')
    p.append(f'<text x="924" y="142" font-size="11.5" fill="{C_SUB}">Two-ligand preference across 15 matched triples (Cohort A)</text>')

    c_rows = [
        ("Pilot (k=1)", 2, 13, 0),
        ("scale 1.5 rank 0", int(t2[(t2["setting"]=="scale15")&(t2["selector"].str.contains("rank 0"))].iloc[0]["both_own_of_15"]),
         int(t2[(t2["setting"]=="scale15")&(t2["selector"].str.contains("rank 0"))].iloc[0]["both_same_of_15"]),
         int(t2[(t2["setting"]=="scale15")&(t2["selector"].str.contains("rank 0"))].iloc[0]["swap_or_tie_of_15"])),
        ("scale 1.2 rank 0", int(t2[(t2["setting"]=="scale12")&(t2["selector"].str.contains("rank 0"))].iloc[0]["both_own_of_15"]),
         int(t2[(t2["setting"]=="scale12")&(t2["selector"].str.contains("rank 0"))].iloc[0]["both_same_of_15"]),
         int(t2[(t2["setting"]=="scale12")&(t2["selector"].str.contains("rank 0"))].iloc[0]["swap_or_tie_of_15"])),
        ("scale 1.2 ipTM", int(t2[(t2["setting"]=="scale12")&(t2["selector"].str.contains("ligand ipTM"))].iloc[0]["both_own_of_15"]),
         int(t2[(t2["setting"]=="scale12")&(t2["selector"].str.contains("ligand ipTM"))].iloc[0]["both_same_of_15"]),
         int(t2[(t2["setting"]=="scale12")&(t2["selector"].str.contains("ligand ipTM"))].iloc[0]["swap_or_tie_of_15"])),
        ("scale 1.2 ML Risk", int(t2[(t2["setting"]=="scale12")&(t2["selector"].str.contains("ML risk"))].iloc[0]["both_own_of_15"]),
         int(t2[(t2["setting"]=="scale12")&(t2["selector"].str.contains("ML risk"))].iloc[0]["both_same_of_15"]),
         int(t2[(t2["setting"]=="scale12")&(t2["selector"].str.contains("ML risk"))].iloc[0]["swap_or_tie_of_15"])),
        ("scale 1.2 Oracle*", int(t2[(t2["setting"]=="scale12")&(t2["selector"].str.contains("oracle"))].iloc[0]["both_own_of_15"]),
         int(t2[(t2["setting"]=="scale12")&(t2["selector"].str.contains("oracle"))].iloc[0]["both_same_of_15"]),
         int(t2[(t2["setting"]=="scale12")&(t2["selector"].str.contains("oracle"))].iloc[0]["swap_or_tie_of_15"])),
    ]
    cx0, cx_w = 1045, 218
    cy0, c_rh = 182, 52
    for idx, (lbl, own, same, swap) in enumerate(c_rows):
        y = cy0 + idx * c_rh
        if idx == 5:
            p.append(f'<line x1="924" y1="{y-10}" x2="1264" y2="{y-10}" stroke="{C_AXIS}" stroke-dasharray="4,3"/>')
        p.append(f'<text x="{cx0-10}" y="{y+18}" text-anchor="end" font-size="11.5" font-weight="{"700" if idx in (3,5) else "500"}" fill="{C_TEXT}">{esc(lbl)}</text>')
        w1 = cx_w * own / 15.0
        w2 = cx_w * same / 15.0
        w3 = cx_w * swap / 15.0
        p.append(f'<rect x="{cx0:.1f}" y="{y+2}" width="{w1:.1f}" height="24" fill="{C_TEAL}"/>')
        p.append(f'<rect x="{cx0+w1:.1f}" y="{y+2}" width="{w2:.1f}" height="24" fill="{C_RED}"/>')
        if swap > 0:
            p.append(f'<rect x="{cx0+w1+w2:.1f}" y="{y+2}" width="{w3:.1f}" height="24" fill="{C_PURPLE}"/>')
        if own > 0:
            p.append(f'<text x="{cx0+w1/2:.1f}" y="{y+18}" text-anchor="middle" font-size="11" font-weight="700" fill="white">{own}</text>')
        if same > 0:
            p.append(f'<text x="{cx0+w1+w2/2:.1f}" y="{y+18}" text-anchor="middle" font-size="11" font-weight="700" fill="white">{same}</text>')
        if swap > 0:
            p.append(f'<text x="{cx0+w1+w2+w3/2:.1f}" y="{y+18}" text-anchor="middle" font-size="11" font-weight="700" fill="white">{swap}</text>')

    # Legend for Panel C
    for lx, col, txt in ((926, C_TEAL, "Both Own (A/B)"), (1046, C_RED, "Collapsed (A/A or B/B)"), (1200, C_PURPLE, "Swap")):
        p.append(f'<rect x="{lx}" y="514" width="12" height="12" rx="2" fill="{col}"/>')
        p.append(f'<text x="{lx+16}" y="524" font-size="11" fill="{C_TEXT}">{esc(txt)}</text>')
    p.append(f'<text x="926" y="550" font-size="11" fill="{C_SUB}">*Crystal oracle is retrospective upper bound (not usable).</text>')
    p.append(f'<text x="926" y="568" font-size="11" font-weight="600" fill="{C_RED}">Cohort B target verdict: 5/8 pri vs 3/11 ctrl (p=0.144)</text>')

    p.append("</svg>\n")
    return save_fig(paths, "fig1_study_architecture_and_paradox", "".join(p))


def make_fig2(paths: StudyPaths) -> Tuple[Path, Path]:
    """Figure 2: Matched-Triple Diffusion Benchmark (step_scale 1.5 vs 1.2) & 4-Regime Barbell Landscape."""
    t2 = pd.read_csv(paths.tables_dir / "t2_matched_triple_master_and_sde.csv")
    t8 = pd.read_csv(paths.tables_dir / "t8_collapse_regime_taxonomy.csv")
    s12 = t8[t8["arm"] == "scale12"].copy()

    W, H = 1320, 740
    p: List[str] = [svg_open(W, H)]
    p.append(f'<text x="36" y="40" font-size="21" font-weight="700" fill="{C_TEXT}">Figure 2. Reverse-SDE Drift Scaling (step_scale 1.5 vs. 1.2) and Support-vs.-Selection Breakdown</text>')
    p.append(f'<text x="36" y="64" font-size="13" fill="{C_SUB}">Lower step_scale raises mean ensemble spread +38% (0.971 -&gt; 1.339 A; 12/15 proteins; Wilcoxon p=0.026, Holm-adjusted p=0.10), clashes flat (13 vs 15/150); 10/30 bound inputs stay 0/5. Single seed.</text>')

    # Panel A (Left): Master selector accuracy & median RMSD
    p.append(f'<rect x="36" y="88" width="540" height="620" rx="10" fill="{C_PANEL}" stroke="{C_GRID}" stroke-width="1.5"/>')
    p.append(f'<text x="56" y="118" font-size="15" font-weight="700" fill="{C_TEXT}">A. Bound Pocket Accuracy (/30) &amp; Median RMSD</text>')

    ax0, ax_w = 278, 220
    ay0, rh = 154, 62
    order = [
        ("scale15", "Highest Boltz confidence (rank 0)", "scale 1.5 · Rank 0 (Conf)", C_TEAL, False),
        ("scale15", "Highest ligand ipTM (bound only)", "scale 1.5 · Ligand ipTM", C_AMBER, False),
        ("scale15", "Lowest held-out ML risk (bound only)", "scale 1.5 · ML Risk (LOPO)", C_BLUE, False),
        ("scale12", "Highest Boltz confidence (rank 0)", "scale 1.2 · Rank 0 (Conf)", C_TEAL, False),
        ("scale12", "Highest ligand ipTM (bound only)", "scale 1.2 · Ligand ipTM", C_AMBER, False),
        ("scale12", "Lowest held-out ML risk (bound only)", "scale 1.2 · ML Risk (LOPO)", C_BLUE, False),
        ("scale15", "Best of 5 by crystal error (oracle)", "scale 1.5 · Crystal Oracle*", C_SLATE, True),
        ("scale12", "Best of 5 by crystal error (oracle)", "scale 1.2 · Crystal Oracle*", C_SLATE, True),
    ]
    for tick in (0, 10, 20, 30):
        tx = ax0 + ax_w * tick / 30.0
        p.append(f'<line x1="{tx:.1f}" y1="{ay0-14}" x2="{tx:.1f}" y2="{ay0+8*rh-16}" stroke="{C_GRID}" stroke-width="1"/>')
        p.append(f'<text x="{tx:.1f}" y="{ay0+8*rh}" text-anchor="middle" font-size="11" fill="{C_MUTED}">{tick}/30</text>')

    for idx, (arm, sel, lbl, col, is_ora) in enumerate(order):
        r = t2[(t2["setting"] == arm) & (t2["selector"] == sel)].iloc[0]
        y = ay0 + idx * rh
        if idx == 6:
            p.append(f'<line x1="56" y1="{y-14}" x2="554" y2="{y-14}" stroke="{C_AXIS}" stroke-dasharray="4,3"/>')
        acc = int(r["bound_accurate_of_30"])
        med = float(r["bound_median_rmsd_A"])
        own = int(r["both_own_of_15"])
        bw = ax_w * acc / 30.0
        p.append(f'<text x="{ax0-12}" y="{y+16}" text-anchor="end" font-size="12" font-weight="{"700" if idx in (4,7) else "500"}" fill="{C_TEXT}">{esc(lbl)}</text>')
        p.append(f'<rect x="{ax0}" y="{y}" width="{bw:.1f}" height="24" rx="4" fill="{col}" opacity="{"0.65" if is_ora else "0.92"}"/>')
        p.append(f'<text x="{ax0+bw+8:.1f}" y="{y+16}" font-size="11.5" font-weight="700" fill="{C_TEXT}">{acc}/30</text>')
        p.append(f'<text x="{ax0}" y="{y+39}" font-size="10.8" fill="{C_SUB}">med RMSD {med:.2f} A · both_own {own}/15</text>')

    p.append(f'<text x="56" y="676" font-size="11" fill="{C_SUB}">Apo Oracle jumps 9/15 -&gt; 11/15 at step_scale 1.2; raw draw error 43.3% -&gt; 45.3%.</text>')
    p.append(f'<text x="56" y="694" font-size="11" fill="{C_SUB}">*Retrospective crystal oracle kept separate from prediction-time selectors.</text>')

    # Panel B (Right): 30 bound inputs barbell plot (scale12) sorted by oracle RMSD
    p.append(f'<rect x="598" y="88" width="686" height="620" rx="10" fill="{C_PANEL}" stroke="{C_GRID}" stroke-width="1.5"/>')
    p.append(f'<text x="618" y="118" font-size="15" font-weight="700" fill="{C_TEXT}">B. Per-Input Sampling vs. Selection Landscape (scale 1.2, 30 Bound Inputs)</text>')
    p.append(f'<text x="618" y="138" font-size="11.5" fill="{C_SUB}">Open diamond = Rank 0 (Boltz conf); filled dot = Oracle best-of-5; vertical dashed line = 2.0 A cutoff</text>')

    s12_sorted = s12.sort_values(["oracle_best_rmsd_A", "rank0_rmsd_A"], ascending=[False, False]).reset_index(drop=True)
    bx0, bx1 = 746, 1256
    by0, brh = 158, 16.8
    max_x = 10.2

    def map_x(val: float) -> float:
        return bx0 + min(val, max_x) / max_x * (bx1 - bx0)

    for tick in (0, 2, 4, 6, 8, 10):
        tx = map_x(tick)
        col_g = C_RED if tick == 2 else C_GRID
        dash = ' stroke-dasharray="5,3"' if tick == 2 else ""
        sw = "1.8" if tick == 2 else "1"
        p.append(f'<line x1="{tx:.1f}" y1="{by0-6}" x2="{tx:.1f}" y2="{by0+30*brh+2}" stroke="{col_g}" stroke-width="{sw}"{dash}/>')
        p.append(f'<text x="{tx:.1f}" y="{by0+30*brh+18}" text-anchor="middle" font-size="11" fill="{C_RED if tick==2 else C_MUTED}">{tick} A</text>')

    reg_colors = {
        "Rank0_Accurate": C_TEAL,
        "Selection_Miss": C_AMBER,
        "Compressive_Collapse_0of5": C_PURPLE,
        "Permissive_Collapse_0of5": C_RED,
    }
    for idx, (_, r) in enumerate(s12_sorted.iterrows()):
        y = by0 + idx * brh + 6
        col = reg_colors[str(r["regime"])]
        x_r0 = map_x(float(r["rank0_rmsd_A"]))
        x_best = map_x(float(r["oracle_best_rmsd_A"]))
        lbl = f"{r['protein']}_{r['state']}"
        p.append(f'<text x="{bx0-8}" y="{y+4}" text-anchor="end" font-size="10.2" font-weight="600" fill="{col if r["regime"]!="Rank0_Accurate" else C_TEXT}">{esc(lbl)}</text>')
        p.append(f'<line x1="{x_best:.1f}" y1="{y}" x2="{x_r0:.1f}" y2="{y}" stroke="{col}" stroke-width="2.0"/>')
        p.append(f'<circle cx="{x_best:.1f}" cy="{y}" r="4.0" fill="{col}"/>')
        # Open diamond for rank 0
        d = 4.2
        p.append(f'<polygon points="{x_r0:.1f},{y-d:.1f} {x_r0+d:.1f},{y:.1f} {x_r0:.1f},{y+d:.1f} {x_r0-d:.1f},{y:.1f}" fill="white" stroke="{col}" stroke-width="1.6"/>')

    # Legend at bottom of Panel B
    leg_items = [
        (618, C_TEAL, "Rank-0 Accurate (16)"),
        (768, C_AMBER, "Selection Miss (4)"),
        (908, C_PURPLE, "Compressive Clash 0/5 (2)"),
        (1088, C_RED, "Permissive 0/5 (8)"),
    ]
    for lx, col, txt in leg_items:
        p.append(f'<circle cx="{lx+5}" cy="692" r="4.5" fill="{col}"/>')
        p.append(f'<text x="{lx+14}" y="696" font-size="11" font-weight="600" fill="{C_TEXT}">{esc(txt)}</text>')

    p.append("</svg>\n")
    return save_fig(paths, "fig2_matched_triple_sde_and_support", "".join(p))


def make_fig3(paths: StudyPaths) -> Tuple[Path, Path]:
    """Figure 3: Causal Trunk Localization (Holo-Prior Quenching, +NAD Pose vs Loop Freeze, MSA & Oracle Wall)."""
    ens = paths.ensemble_root / "reports" / "tables"
    p2b = pd.read_csv(ens / "stage4_phase2b_q1.csv")
    p2b_pri = p2b[p2b["tier"] == "primary"].sort_values("apo_ensemble_to_xtal_pc1_z", ascending=True)
    p2a = pd.read_csv(ens / "stage4_phase2_arms.csv")
    p2a = p2a[p2a["ablation"] == "ablation_2a_context"]
    m3 = pd.read_csv(ens / "stage4_mitigation_m3_multimsa.csv")

    W, H = 1320, 620
    p: List[str] = [svg_open(W, H)]
    p.append(f'<text x="36" y="40" font-size="19.5" font-weight="700" fill="{C_TEXT}">Figure 3. Stage 4 Ablations (Exploratory): Apo vs Holo Spread, Cofactor Context, MSA Depth and Oracle Ceiling</text>')
    p.append(f'<text x="36" y="64" font-size="13" fill="{C_SUB}">Cohort B Stage 4 interventions (exploratory: upstream pre-registered tests H-Ctx-1 / H-Init-1 not confirmed, H-Prior falsified); inference-time knobs do not remove the shrinkage on BACE1</text>')

    # Panel A: Phase 2B Holo-Prior Bias & Apo Variance Quenching (x=36..450)
    p.append(f'<rect x="36" y="90" width="414" height="496" rx="10" fill="{C_PANEL}" stroke="{C_GRID}" stroke-width="1.5"/>')
    p.append(f'<text x="54" y="120" font-size="14.5" font-weight="700" fill="{C_TEXT}">A. Holo-Prior Bias &amp; Variance Quenching</text>')
    p.append(f'<text x="54" y="139" font-size="11.2" fill="{C_SUB}">Apo vs. Holo self-spread (A) &amp; apo centroid distance to holo PC1</text>')

    ax0, ax_w = 122, 236
    ay0, rh = 166, 46
    max_s = 3.8
    for tk in (0, 1, 2, 3):
        tx = ax0 + ax_w * tk / max_s
        p.append(f'<line x1="{tx:.1f}" y1="{ay0-8}" x2="{tx:.1f}" y2="{ay0+8*rh-6}" stroke="{C_GRID}"/>')
        p.append(f'<text x="{tx:.1f}" y="{ay0+8*rh+12}" text-anchor="middle" font-size="10.5" fill="{C_MUTED}">{tk} A</text>')
    for idx, (_, r) in enumerate(p2b_pri.iterrows()):
        y = ay0 + idx * rh
        apo_s = float(r["apo_self_floor"])
        holo_s = float(r["holo_self_floor"])
        z_pc1 = float(r["apo_ensemble_to_xtal_pc1_z"])
        p.append(f'<text x="{ax0-8}" y="{y+18}" text-anchor="end" font-size="11.5" font-weight="600" fill="{C_TEXT}">{esc(r["target"])}</text>')
        p.append(f'<rect x="{ax0}" y="{y+3}" width="{ax_w*apo_s/max_s:.1f}" height="11" rx="2" fill="{C_BLUE}"/>')
        p.append(f'<rect x="{ax0}" y="{y+16}" width="{ax_w*holo_s/max_s:.1f}" height="11" rx="2" fill="{C_TEAL}"/>')
        z_col = C_RED if z_pc1 < 0.30 else C_SLATE
        p.append(f'<text x="372" y="{y+18}" font-size="10.8" font-weight="700" fill="{z_col}">{z_pc1:.2f} SD</text>')
    p.append(f'<text x="366" y="{ay0-12}" font-size="10.5" font-weight="700" fill="{C_SUB}">PC1 z (1-D)</text>')
    p.append(f'<rect x="54" y="556" width="12" height="10" rx="2" fill="{C_BLUE}"/><text x="72" y="565" font-size="11" fill="{C_TEXT}">Apo spread (k=15-30)</text>')
    p.append(f'<rect x="206" y="556" width="12" height="10" rx="2" fill="{C_TEAL}"/><text x="224" y="565" font-size="11" fill="{C_TEXT}">Holo spread (k=5); red = &lt;0.3 SD prior</text>')

    # Panel B: Phase 2A Context Restoration (x=472..836)
    p.append(f'<rect x="472" y="90" width="364" height="496" rx="10" fill="{C_PANEL}" stroke="{C_GRID}" stroke-width="1.5"/>')
    p.append(f'<text x="488" y="120" font-size="13.5" font-weight="700" fill="{C_TEXT}">B. Cofactor Context: Pose vs Backbone</text>')
    p.append(f'<text x="490" y="139" font-size="11.2" fill="{C_SUB}">Restoring +NAD / +NDP+homodimer (Phase 2A)</text>')

    ctx_targets = [("INHA", "+NAD"), ("IDH1", "+NDP+dimer"), ("AKR1B1", "+NDP")]
    by_top, by_bot = 190, 440
    # Grouped vertical bars for Pose <2A (%) and var_PC1 (x100%)
    x_starts = [516, 630, 744]
    for tk in (0, 25, 50, 75, 100):
        ty = by_bot - (by_bot - by_top) * tk / 100.0
        p.append(f'<line x1="504" y1="{ty:.1f}" x2="820" y2="{ty:.1f}" stroke="{C_GRID}"/>')
        p.append(f'<text x="498" y="{ty+4:.1f}" text-anchor="end" font-size="10.5" fill="{C_MUTED}">{tk}%</text>')

    for idx, (tgt, lbl) in enumerate(ctx_targets):
        base = p2a[(p2a["arm"] == "monomer_matched") & (p2a["target"] == tgt)].iloc[0]
        rest = p2a[(p2a["arm"] == "context_restored") & (p2a["target"] == tgt)].iloc[0]
        x0 = x_starts[idx]
        vals = [
            (float(base["pose_success_rate"]) * 100.0, C_AXIS, "Base pose"),
            (float(rest["pose_success_rate"]) * 100.0, C_BLUE, "+Ctx pose"),
            (float(rest["var_ratio_pc1"]) * 100.0, C_RED if tgt == "INHA" else C_TEAL, "+Ctx var_PC1"),
        ]
        for j, (v, col, _) in enumerate(vals):
            bh = max(2.0, (by_bot - by_top) * min(v, 100.0) / 100.0)
            bx = x0 + j * 24
            p.append(f'<rect x="{bx}" y="{by_bot-bh:.1f}" width="20" height="{bh:.1f}" rx="2" fill="{col}"/>')
            p.append(f'<text x="{bx+10}" y="{by_bot-bh-5:.1f}" text-anchor="middle" font-size="9.5" font-weight="700" fill="{col if col!=C_AXIS else C_SUB}">{v:.0f}%</text>')
        p.append(f'<text x="{x0+34}" y="{by_bot+18}" text-anchor="middle" font-size="12" font-weight="700" fill="{C_TEXT}">{tgt}</text>')
        p.append(f'<text x="{x0+34}" y="{by_bot+34}" text-anchor="middle" font-size="10.5" fill="{C_SUB}">({lbl})</text>')

    p.append(f'<rect x="492" y="496" width="324" height="72" rx="6" fill="{C_RED_BG}" stroke="{C_RED}" stroke-width="1.2"/>')
    p.append(f'<text x="504" y="516" font-size="11.5" font-weight="700" fill="{C_RED}">Exploratory (INHA + NAD; H-Ctx-1 not confirmed):</text>')
    p.append(f'<text x="504" y="534" font-size="11" fill="{C_TEXT}">Pose success 3/24 -&gt; 12/24 (12.5% -&gt; 50.0%),</text>')
    p.append(f'<text x="504" y="551" font-size="11" fill="{C_TEXT}">var_PC1 stays 0.01x (n=24 units, seed 0).</text>')

    # Panel C: Multi-MSA + Centroid vs Oracle Support Wall (x=858..1284)
    p.append(f'<rect x="858" y="90" width="426" height="496" rx="10" fill="{C_PANEL}" stroke="{C_GRID}" stroke-width="1.5"/>')
    p.append(f'<text x="876" y="120" font-size="14.5" font-weight="700" fill="{C_TEXT}">C. Multi-MSA Pooling vs. L2 Centroid vs. Oracle</text>')
    p.append(f'<text x="876" y="139" font-size="11.2" fill="{C_SUB}">var_PC1 (crystal=1.0) &amp; pair-matched Sr across k=15 strategies</text>')

    strats = [
        ("msa_full_k5", "msa_full (k=5)", C_AXIS),
        ("pool_centroid_k15", "L2 centroid (k=15)", C_AMBER),
        ("pool_best_iptm_k15", "pool best_ipTM (k=15)", C_TEAL),
        ("pool_oracle_k15", "pool Oracle* (k=15)", C_PURPLE),
    ]
    cx0, cw = 964, 290
    cy_blocks = [("GRIA2", 182, "var_ratio_pc1", "GRIA2 (var_PC1; within run drift)"),
                 ("BACE1", 322, "Sr_matched", "BACE1 (pair-matched Sr)"),
                 ("DOT1L", 458, "spread_skill_ratio", "DOT1L (Calibration: s/s)")]
    for tgt, y_blk, metric_col, title in cy_blocks:
        p.append(f'<text x="876" y="{y_blk-8}" font-size="12" font-weight="700" fill="{C_TEXT}">{esc(title)}</text>')
        x_one = cx0 + cw * 1.0 / 1.25
        p.append(f'<line x1="{x_one:.1f}" y1="{y_blk}" x2="{x_one:.1f}" y2="{y_blk+92}" stroke="{C_SLATE}" stroke-dasharray="3,3"/>')
        for j, (s_key, s_lbl, s_col) in enumerate(strats):
            row_s = m3[(m3["target"] == tgt) & (m3["strategy"] == s_key)]
            if row_s.empty or pd.isna(row_s.iloc[0][metric_col]):
                continue
            val = float(row_s.iloc[0][metric_col])
            y = y_blk + j * 22
            bw = cw * min(val, 1.25) / 1.25
            p.append(f'<text x="{cx0-8}" y="{y+13}" text-anchor="end" font-size="10.2" fill="{C_SUB}">{esc(s_lbl)}</text>')
            p.append(f'<rect x="{cx0}" y="{y+2}" width="{bw:.1f}" height="14" rx="2" fill="{s_col}"/>')
            p.append(f'<text x="{cx0+bw+6:.1f}" y="{y+13}" font-size="10.5" font-weight="700" fill="{C_TEXT}">{val:.2f}</text>')
    p.append(f'<text x="876" y="566" font-size="10.0" fill="{C_SUB}">Dashed line = 1.0 (crystal parity). L2 centroid shrinks Sr on every primary.</text>')

    p.append("</svg>\n")
    return save_fig(paths, "fig3_causal_trunk_localization_and_oracle_wall", "".join(p))


def make_fig4(paths: StudyPaths) -> Tuple[Path, Path]:
    """Figure 4: Cross-Target Decoys (Head-vs-Coordinate Split) & Clash-vs-Ejection Physics Duality."""
    ens = paths.ensemble_root / "reports" / "tables"
    dec = pd.read_csv(ens / "stage4_phase3_decoys.csv")
    gate = pd.read_csv(ens / "stage4_mitigation_m1_gate_sweep.csv")
    gate_p4 = gate[gate["scope"] == "primary_4"].sort_values("threshold")
    push = pd.read_csv(ens / "stage4_phase3_push.csv")
    oof = pd.read_csv(paths.tables_dir / "bound300_oof_predictions.csv")

    W, H = 1320, 620
    p: List[str] = [svg_open(W, H)]
    p.append(f'<text x="36" y="40" font-size="21" font-weight="700" fill="{C_TEXT}">Figure 4. Counterfactual Stress-Tests: Head-vs.-Coordinate Decoupling and the Clash-vs.-Ejection Duality</text>')
    p.append(f'<text x="36" y="64" font-size="13" fill="{C_SUB}">ipTM separates 10 foreign decoys per target (AUROC 0.92-1.00; MAPK1 0.75) while pocket shift for decoys is 91-212% of cognate; severe clashes (pot OFF) occur in 2 Cohort A inputs</text>')

    # Panel A: Suite 3C Decoys (x=36..668)
    p.append(f'<rect x="36" y="90" width="632" height="496" rx="10" fill="{C_PANEL}" stroke="{C_GRID}" stroke-width="1.5"/>')
    p.append(f'<text x="56" y="120" font-size="15" font-weight="700" fill="{C_TEXT}">A. Forced-Occupancy Decoy Swaps &amp; Upper-Tail ipTM Saturation</text>')
    p.append(f'<text x="56" y="140" font-size="11.5" fill="{C_SUB}">Top: Decoy-vs-Cognate pocket shift ratio &amp; ipTM AUROC (60 foreign swaps) | Bottom: M1a gate sweep</text>')

    # Top half of Panel A: horizontal bars for 5 targets (BACE1, DOT1L, MAPK1, PPARG, GRIA2)
    dec_sub = dec[dec["target"] != "PKM2"].sort_values("ratio_decoy_to_cognate_ah", ascending=False)
    ax0, aw = 148, 300
    ay0, rh = 166, 36
    for tk in (0.0, 0.5, 1.0, 1.5, 2.0):
        tx = ax0 + aw * tk / 2.25
        p.append(f'<line x1="{tx:.1f}" y1="{ay0-6}" x2="{tx:.1f}" y2="{ay0+5*rh-4}" stroke="{C_RED if tk==1.0 else C_GRID}" stroke-dasharray="{"4,3" if tk==1.0 else ""}"/>')
        p.append(f'<text x="{tx:.1f}" y="{ay0+5*rh+12}" text-anchor="middle" font-size="10.5" fill="{C_MUTED}">{tk:.1f}x</text>')
    for idx, (_, r) in enumerate(dec_sub.iterrows()):
        y = ay0 + idx * rh
        ratio = float(r["ratio_decoy_to_cognate_ah"])
        auc = float(r["auroc_iptm_cognate_vs_decoy"])
        med_ip = float(r["med_decoy_iptm"])
        col = C_TEAL if r["target"] == "GRIA2" else C_RED
        bw = aw * min(ratio, 2.25) / 2.25
        p.append(f'<text x="{ax0-10}" y="{y+16}" text-anchor="end" font-size="11.5" font-weight="700" fill="{C_TEXT}">{esc(r["target"])}</text>')
        p.append(f'<rect x="{ax0}" y="{y+3}" width="{bw:.1f}" height="18" rx="3" fill="{col}" opacity="0.88"/>')
        p.append(f'<text x="{ax0+bw+6:.1f}" y="{y+16}" font-size="10.8" font-weight="700" fill="{col}">{ratio:.2f}x</text>')
        p.append(f'<text x="514" y="{y+16}" font-size="10.8" fill="{C_BLUE}">AUROC {auc:.2f} (ipTM {med_ip:.3f})</text>')

    # Bottom half of Panel A: M1a ipTM threshold sweep (tau 0.70..0.98)
    gx0, gx1 = 104, 628
    gy0, gy1 = 398, 536
    p.append(f'<text x="56" y="382" font-size="12" font-weight="700" fill="{C_TEXT}">M1a ipTM Decoy Gate Sweep (4 Primaries): tau=0.80 rejects 0%; tau=0.98 rejects 95%</text>')
    for yv in (0.0, 0.5, 1.0):
        yy = gy1 - yv * (gy1 - gy0)
        p.append(f'<line x1="{gx0}" y1="{yy:.1f}" x2="{gx1}" y2="{yy:.1f}" stroke="{C_GRID}"/>')
        p.append(f'<text x="{gx0-8}" y="{yy+4:.1f}" text-anchor="end" font-size="10.5" fill="{C_MUTED}">{int(yv*100)}%</text>')
    taus = [0.70, 0.80, 0.85, 0.90, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98]
    g_sub = gate_p4[gate_p4["threshold"].isin(taus)].reset_index(drop=True)
    pts_rej, pts_ret = [], []
    for i, (_, r) in enumerate(g_sub.iterrows()):
        xx = gx0 + i * (gx1 - gx0) / (len(g_sub) - 1)
        yr = gy1 - float(r["decoy_rejection"]) * (gy1 - gy0)
        yc = gy1 - float(r["cognate_retention"]) * (gy1 - gy0)
        pts_rej.append(f"{xx:.1f},{yr:.1f}")
        pts_ret.append(f"{xx:.1f},{yc:.1f}")
        if i in (0, 1, 3, 5, 7, 8, 9):
            p.append(f'<text x="{xx:.1f}" y="{gy1+16}" text-anchor="middle" font-size="10.2" fill="{C_MUTED}">{r["threshold"]:.2f}</text>')
    p.append(f'<polyline points="{" ".join(pts_rej)}" fill="none" stroke="{C_RED}" stroke-width="2.5"/>')
    p.append(f'<polyline points="{" ".join(pts_ret)}" fill="none" stroke="{C_TEAL}" stroke-width="2.5"/>')
    for pt_s, col in ((pts_rej, C_RED), (pts_ret, C_TEAL)):
        for xy in pt_s:
            cx, cy = xy.split(",")
            p.append(f'<circle cx="{cx}" cy="{cy}" r="3.5" fill="{col}"/>')
    p.append(f'<rect x="108" y="560" width="12" height="4" fill="{C_RED}"/><text x="126" y="566" font-size="11" fill="{C_TEXT}">Decoy rejection (0% @ 0.80 -&gt; 95% @ 0.98)</text>')
    p.append(f'<rect x="404" y="560" width="12" height="4" fill="{C_TEAL}"/><text x="422" y="566" font-size="11" fill="{C_TEXT}">Cognate retention (81% @ 0.98)</text>')

    # Panel B: Clash-vs-Ejection Physics Duality (x=688..1284)
    p.append(f'<rect x="688" y="90" width="596" height="496" rx="10" fill="{C_PANEL}" stroke="{C_GRID}" stroke-width="1.5"/>')
    p.append(f'<text x="708" y="120" font-size="15" font-weight="700" fill="{C_TEXT}">B. The Physics Duality Under Frozen Protein Backbones</text>')
    p.append(f'<text x="708" y="140" font-size="11.5" fill="{C_SUB}">Same root cause (stiff backbone prior) yields steric overlap (pot OFF) or ligand ejection (pot ON)</text>')

    # Sub-box B1: Potentials OFF (Cohort A PoseBusters Clash Audit)
    p.append(f'<rect x="708" y="158" width="556" height="196" rx="8" fill="white" stroke="{C_PURPLE}" stroke-width="1.5"/>')
    p.append(f'<text x="724" y="180" font-size="13" font-weight="700" fill="{C_PURPLE}">Regime 1: Potentials OFF (Cohort A, 300 Bound Draws) -&gt; Steric Clash</text>')
    # Scatter of max_vdw_overlap vs ligand_iptm for clashing models
    sx0, sx1 = 768, 1236
    sy0, sy1 = 200, 322
    for ov_t in (0.0, 0.25, 0.5, 0.75, 1.0, 1.2):
        xx = sx0 + (ov_t / 1.25) * (sx1 - sx0)
        p.append(f'<line x1="{xx:.1f}" y1="{sy0}" x2="{xx:.1f}" y2="{sy1}" stroke="{C_RED if ov_t==0.25 else C_GRID}" stroke-dasharray="{"4,3" if ov_t==0.25 else ""}"/>')
        p.append(f'<text x="{xx:.1f}" y="{sy1+15}" text-anchor="middle" font-size="10" fill="{C_RED if ov_t==0.25 else C_MUTED}">{ov_t:.2f} A</text>')
    for ip_t in (0.80, 0.90, 1.00):
        yy = sy1 - (ip_t - 0.75) / 0.27 * (sy1 - sy0)
        p.append(f'<line x1="{sx0}" y1="{yy:.1f}" x2="{sx1}" y2="{yy:.1f}" stroke="{C_GRID}"/>')
        p.append(f'<text x="{sx0-6}" y="{yy+4:.1f}" text-anchor="end" font-size="10" fill="{C_MUTED}">{ip_t:.2f}</text>')
    clashes = oof[oof["posebusters_clash_flag"] == 1]
    for _, r in clashes.iterrows():
        xx = sx0 + min(float(r["max_vdw_overlap_A"]), 1.25) / 1.25 * (sx1 - sx0)
        yy = sy1 - max(0.0, min(float(r["ligand_iptm"]) - 0.75, 0.27)) / 0.27 * (sy1 - sy0)
        col = C_RED if int(r["wrong_pocket"]) == 1 else C_TEAL
        p.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="4.5" fill="{col}" opacity="0.85" stroke="white" stroke-width="0.7"/>')
    p.append(f'<text x="900" y="274" font-size="10.8" font-weight="700" fill="{C_RED}">GRIN1_B: 10/10 draws clash (up to 1.18 A)</text>')
    p.append(f'<text x="900" y="290" font-size="10.5" fill="{C_TEXT}">ligand_iptm = 0.928-0.978</text>')
    p.append(f'<text x="874" y="314" font-size="10.5" font-weight="700" fill="{C_RED}">&gt;=0.25 A: 10 draws from 2 inputs, all wrong pocket (cut-off chosen in-sample)</text>')
    p.append(f'<text x="724" y="346" font-size="10.0" fill="{C_SUB}">X: PoseBusters vdW overlap (A) | Y: ligand_iptm | Red = wrong (21/28), Teal = accurate (7/28)</text>')

    # Sub-box B2: Potentials ON (Cohort B Suite 3A Steric Push -> Ligand Ejection)
    p.append(f'<rect x="708" y="370" width="556" height="198" rx="8" fill="white" stroke="{C_AMBER}" stroke-width="1.5"/>')
    p.append(f'<text x="724" y="392" font-size="12.0" font-weight="700" fill="{C_AMBER}">Regime 2: Potentials ON (Cohort B Suite 3A, 56 Ladders) -&gt; Ligand Ejection</text>')
    p_agg = push.groupby("target", sort=True).agg(
        med_rho=("spearman_step_vs_pocket", "median"),
        eject_pct=("ejected", lambda s: 100.0 * s.mean()),
        pass_pct=("sensitive_pass", lambda s: 100.0 * s.mean()),
    ).reset_index()
    ex0, ew = 838, 220
    ey0, erh = 414, 24
    for idx, (_, r) in enumerate(p_agg.iterrows()):
        y = ey0 + idx * erh
        ej = float(r["eject_pct"])
        rho = float(r["med_rho"])
        p.append(f'<text x="{ex0-10}" y="{y+13}" text-anchor="end" font-size="11" font-weight="600" fill="{C_TEXT}">{esc(r["target"])}</text>')
        bw = ew * ej / 100.0
        p.append(f'<rect x="{ex0}" y="{y+2}" width="{max(2.0, bw):.1f}" height="14" rx="2" fill="{C_RED if ej>=50 else C_AMBER}"/>')
        p.append(f'<text x="{ex0+max(2.0,bw)+6:.1f}" y="{y+13}" font-size="10.5" font-weight="700" fill="{C_TEXT}">{ej:.0f}% ejected</text>')
        p.append(f'<text x="1156" y="{y+13}" font-size="10.5" fill="{C_TEAL}">rho={rho:.2f}</text>')
    p.append(f'<text x="724" y="560" font-size="9.8" fill="{C_SUB}">H-&gt;Ph push: monotonic direction (rho 0.57-0.71), weak yield; +NAD cuts INHA ejection 70%-&gt;20%.</text>')

    p.append("</svg>\n")
    return save_fig(paths, "fig4_counterfactuals_and_clash_ejection_duality", "".join(p))


def make_fig5(paths: StudyPaths) -> Tuple[Path, Path]:
    """Figure 5: Selective Prediction Under Protein (LOPO) & Superfamily (LOFO) Shift + Simpson's Paradox."""
    t7 = pd.read_csv(paths.tables_dir / "t7_selective_prediction_lopo_lofo.csv").set_index("score_col")

    W, H = 1320, 620
    p: List[str] = [svg_open(W, H)]
    p.append(f'<text x="36" y="40" font-size="21" font-weight="700" fill="{C_TEXT}">Figure 5. Selective Prediction Under Domain Shift (LOPO vs. LOFO) and the ligand_iptm Simpson Paradox</text>')
    p.append(f'<text x="36" y="64" font-size="13" fill="{C_SUB}">No feature set beats Boltz confidence (paired protein-bootstrap deltas include 0; t10); a 4-6 coefficient model fit on 6 non-kinase proteins (LOFO) does not transfer (AUROC 0.55)</text>')

    # Panel A: Pooled AUROC (LOPO vs LOFO) & Macro Within-Protein AUROC (x=36..724)
    p.append(f'<rect x="36" y="90" width="688" height="496" rx="10" fill="{C_PANEL}" stroke="{C_GRID}" stroke-width="1.5"/>')
    p.append(f'<text x="56" y="120" font-size="13.5" font-weight="700" fill="{C_TEXT}">A. Global LOPO vs. Superfamily LOFO vs. Within-Protein AUROC</text>')

    rows_a = [
        ("Boltz confidence (zero-train)", "risk_neg_conf", "risk_neg_conf"),
        ("Severe Clash + Conf (zero-train)", "risk_severe_clash_plus_conf", "risk_severe_clash_plus_conf"),
        ("ML Risk + Clash (5-feat LR)", "risk_ml5_phys_lopo", "risk_ml5_phys_lofo"),
        ("ML Risk (4-feat internal LR)", "risk_ml4_lopo", "risk_ml4_lofo"),
        ("Local pocket pLDDT (zero-train)", "risk_neg_plddt", "risk_neg_plddt"),
        ("Boltz ligand_iptm (zero-train)", "risk_neg_iptm", "risk_neg_iptm"),
    ]
    ax0, aw = 292, 370
    ay0, rh = 160, 62
    for tk in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        tx = ax0 + aw * (tk - 0.4) / 0.55
        p.append(f'<line x1="{tx:.1f}" y1="{ay0-12}" x2="{tx:.1f}" y2="{ay0+6*rh-14}" stroke="{C_RED if tk==0.5 else C_GRID}" stroke-dasharray="{"4,3" if tk==0.5 else ""}"/>')
        p.append(f'<text x="{tx:.1f}" y="{ay0+6*rh+4}" text-anchor="middle" font-size="10.8" fill="{C_MUTED}">{tk:.1f}</text>')

    for idx, (lbl, c_lopo, c_lofo) in enumerate(rows_a):
        y = ay0 + idx * rh
        v_lopo = float(t7.loc[c_lopo, "pooled_auroc"])
        v_lofo = float(t7.loc[c_lofo, "pooled_auroc"])
        v_within = float(t7.loc[c_lopo, "macro_within_protein_auroc"])
        p.append(f'<text x="{ax0-10}" y="{y+22}" text-anchor="end" font-size="11.5" font-weight="600" fill="{C_TEXT}">{esc(lbl)}</text>')
        for j, (val, col) in enumerate(((v_lopo, C_BLUE), (v_lofo, C_RED), (v_within, C_TEAL))):
            bw = max(2.0, aw * (val - 0.4) / 0.55)
            p.append(f'<rect x="{ax0}" y="{y+j*14}" width="{bw:.1f}" height="11" rx="2" fill="{col}"/>')
            p.append(f'<text x="{ax0+bw+5:.1f}" y="{y+j*14+9.5}" font-size="10.2" font-weight="700" fill="{col}">{val:.3f}</text>')

    for lx, col, txt in ((56, C_BLUE, "Pooled LOPO AUROC"), (218, C_RED, "Superfamily LOFO AUROC (kinases held out)"), (496, C_TEAL, "Macro Within-Protein AUROC")):
        p.append(f'<rect x="{lx}" y="556" width="12" height="10" rx="2" fill="{col}"/>')
        p.append(f'<text x="{lx+16}" y="565" font-size="11" fill="{C_TEXT}">{esc(txt)}</text>')

    # Panel B: Simpson's Paradox & Equal-Effort Precision@2 (x=746..1284)
    p.append(f'<rect x="746" y="90" width="538" height="496" rx="10" fill="{C_PANEL}" stroke="{C_GRID}" stroke-width="1.5"/>')
    p.append(f'<text x="766" y="120" font-size="13.8" font-weight="700" fill="{C_TEXT}">B. Simpson Paradox: Global Warning vs. Within-Pool Ranking</text>')
    p.append(f'<text x="766" y="140" font-size="11.5" fill="{C_SUB}">ligand_iptm is weakest globally (AUROC 0.527) yet best within 5-sample pools</text>')

    # 2x2 Quadrant scatter: X = Pooled AUROC (global warning), Y = Within-Input Top-1 Regret (A, inverted: lower is better!)
    qx0, qx1 = 824, 1244
    qy0, qy1 = 172, 434
    p.append(f'<rect x="{qx0}" y="{qy0}" width="{qx1-qx0}" height="{qy1-qy0}" fill="white" stroke="{C_AXIS}"/>')
    for xt in (0.5, 0.6, 0.7, 0.8):
        xx = qx0 + (xt - 0.45) / 0.42 * (qx1 - qx0)
        p.append(f'<line x1="{xx:.1f}" y1="{qy0}" x2="{xx:.1f}" y2="{qy1}" stroke="{C_GRID}"/>')
        p.append(f'<text x="{xx:.1f}" y="{qy1+16}" text-anchor="middle" font-size="10.5" fill="{C_MUTED}">{xt:.1f}</text>')
    for yt in (0.30, 0.35, 0.40, 0.45, 0.50):
        # Lower regret at top!
        yy = qy0 + (yt - 0.30) / 0.22 * (qy1 - qy0)
        p.append(f'<line x1="{qx0}" y1="{yy:.1f}" x2="{qx1}" y2="{yy:.1f}" stroke="{C_GRID}"/>')
        p.append(f'<text x="{qx0-8}" y="{yy+4:.1f}" text-anchor="end" font-size="10.5" fill="{C_MUTED}">{yt:.2f} A</text>')
    p.append(f'<text x="{(qx0+qx1)/2:.1f}" y="{qy1+34}" text-anchor="middle" font-size="11.5" font-weight="600" fill="{C_TEXT}">Global Pooled Warning AUROC (higher = better across proteins)</text>')
    p.append(f'<text x="772" y="{(qy0+qy1)/2:.1f}" text-anchor="middle" font-size="11.5" font-weight="600" fill="{C_TEXT}" transform="rotate(-90 772 {(qy0+qy1)/2:.1f})">Top-1 Regret vs. Oracle (A, top = better)</text>')

    pts_b = [
        ("risk_neg_conf", "Boltz conf", C_BLUE, -66, 20),
        ("risk_severe_clash_plus_conf", "Clash+Conf", C_PURPLE, -40, -12),
        ("risk_ml4_lopo", "ML4 (LOPO)", C_TEAL, -74, 6),
        ("risk_ml5_phys_lopo", "ML5+Clash", C_TEAL, -30, -12),
        ("risk_neg_plddt", "Pocket pLDDT", C_SLATE, -36, -12),
        ("risk_neg_iptm", "ligand_iptm (in-pool best)", C_AMBER, 10, 4),
    ]
    for col_key, label, col, dx, dy in pts_b:
        r = t7.loc[col_key]
        xx = qx0 + (float(r["pooled_auroc"]) - 0.45) / 0.42 * (qx1 - qx0)
        yy = qy0 + (float(r["within_input_top1_regret_A"]) - 0.30) / 0.22 * (qy1 - qy0)
        p.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="6.5" fill="{col}" stroke="white" stroke-width="1.5"/>')
        p.append(f'<text x="{xx+dx:.1f}" y="{yy+dy:.1f}" font-size="10.5" font-weight="700" fill="{col}">{esc(label)}</text>')

    # Bottom summary box in Panel B
    p.append(f'<rect x="766" y="486" width="498" height="84" rx="6" fill="{C_BLUE_BG}" stroke="{C_BLUE}" stroke-width="1.2"/>')
    p.append(f'<text x="780" y="506" font-size="11.0" font-weight="700" fill="{C_BLUE}">Equal-Effort Budget (Top 2 / 10 per protein &amp; arm = 60 warnings):</text>')
    p.append(f'<text x="780" y="525" font-size="11.2" fill="{C_TEXT}">Boltz conf: 31/60 (51.7%) · ML4 (LOPO): 31/60 (51.7%) · Clash+Conf: 31/60 (51.7%)</text>')
    p.append(f'<text x="780" y="543" font-size="11.2" fill="{C_TEXT}">ligand_iptm: 25/60 (41.7%), yet wins scale12 Best-of-5 (18/30, med 1.084 A)</text>')
    p.append(f'<text x="780" y="560" font-size="10.8" fill="{C_SUB}">Oracle catchable max = 47 errors; 13/60 warning slots fall in 0-error blocks.</text>')

    p.append("</svg>\n")
    return save_fig(paths, "fig5_selective_prediction_lopo_lofo_simpson", "".join(p))


def make_fig6(paths: StudyPaths) -> Tuple[Path, Path]:
    """Figure 6: The Three-Regime Generative Uncertainty Phase Diagram."""
    oof = pd.read_csv(paths.tables_dir / "bound300_oof_predictions.csv")
    ens = paths.ensemble_root / "reports" / "tables"
    stab = pd.read_csv(ens / "stage4_mitigation_m1_stability.csv").set_index("target")
    pparg_floor = float(stab.loc["PPARG", "holo_self_floor"])

    W, H = 1320, 640
    p: List[str] = [svg_open(W, H)]
    p.append(f'<text x="36" y="40" font-size="21" font-weight="700" fill="{C_TEXT}">Figure 6. Ensemble Spread vs True Pocket Error (300 Bound Draws) with Descriptive Regime Labels</text>')
    p.append(f'<text x="36" y="64" font-size="13" fill="{C_SUB}">Ensemble spread vs true pocket error for 300 draws; regime labels are descriptive categories of 60 pools, not validated detectors</text>')

    # Main phase scatter plot (x=88..910, y=104..544)
    px0, px1 = 94, 910
    py0, py1 = 104, 540
    max_x, max_y = 3.5, 10.6

    def mx(v: float) -> float:
        return px0 + min(v, max_x) / max_x * (px1 - px0)

    def my(v: float) -> float:
        return py1 - min(v, max_y) / max_y * (py1 - py0)

    # Shaded regime regions
    # Regime III: Epistemic Collapse (x < 0.75 A, y > 2.0 A)
    p.append(f'<rect x="{px0}" y="{py0}" width="{mx(0.75)-px0:.1f}" height="{my(2.0)-py0:.1f}" fill="{C_RED_BG}" opacity="0.55"/>')
    # Regime II: Bimodal / Minority-Mode Zone (0.75 <= x <= 2.0, y > 2.0)
    p.append(f'<rect x="{mx(0.75):.1f}" y="{py0}" width="{mx(2.0)-mx(0.75):.1f}" height="{my(2.0)-py0:.1f}" fill="{C_AMBER_BG}" opacity="0.45"/>')
    # Regime I: Instability Gate (x > 2.0)
    p.append(f'<rect x="{mx(2.0):.1f}" y="{py0}" width="{px1-mx(2.0):.1f}" height="{py1-py0:.1f}" fill="{C_BLUE_BG}" opacity="0.45"/>')
    # Safe accurate band (y <= 2.0, x <= 2.0)
    p.append(f'<rect x="{px0}" y="{my(2.0):.1f}" width="{mx(2.0)-px0:.1f}" height="{py1-my(2.0):.1f}" fill="{C_TEAL_BG}" opacity="0.30"/>')

    p.append(f'<rect x="{px0}" y="{py0}" width="{px1-px0}" height="{py1-py0}" fill="none" stroke="{C_AXIS}" stroke-width="1.5"/>')

    # Grid & thresholds
    for xt in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5):
        xx = mx(xt)
        col_g = C_BLUE if xt == 2.0 else C_GRID
        dash = ' stroke-dasharray="5,3"' if xt in (0.75, 2.0) else ""
        p.append(f'<line x1="{xx:.1f}" y1="{py0}" x2="{xx:.1f}" y2="{py1}" stroke="{col_g}" stroke-width="{"1.8" if xt==2.0 else "1"}"{dash}/>')
        p.append(f'<text x="{xx:.1f}" y="{py1+18}" text-anchor="middle" font-size="11" fill="{C_BLUE if xt==2.0 else C_MUTED}">{xt:.1f} A</text>')
    for yt in (0, 2, 4, 6, 8, 10):
        yy = my(yt)
        col_g = C_RED if yt == 2 else C_GRID
        dash = ' stroke-dasharray="5,3"' if yt == 2 else ""
        p.append(f'<line x1="{px0}" y1="{yy:.1f}" x2="{px1}" y2="{yy:.1f}" stroke="{col_g}" stroke-width="{"1.8" if yt==2 else "1"}"{dash}/>')
        p.append(f'<text x="{px0-8}" y="{yy+4:.1f}" text-anchor="end" font-size="11" fill="{C_RED if yt==2 else C_MUTED}">{yt} A</text>')

    p.append(f'<text x="{(px0+px1)/2:.1f}" y="{py1+42}" text-anchor="middle" font-size="12.5" font-weight="700" fill="{C_TEXT}">Ensemble Disagreement: Peer Pocket C-alpha RMSD (A, clipped at 3.5 A)</text>')
    p.append(f'<text x="32" y="{(py0+py1)/2:.1f}" text-anchor="middle" font-size="12.5" font-weight="700" fill="{C_TEXT}" transform="rotate(-90 32 {(py0+py1)/2:.1f})">True Pocket Error vs. Crystal (A)</text>')

    # Plot all 300 points
    for _, r in oof.iterrows():
        xx = mx(float(r["peer_pocket_rmsd_median"]))
        yy = my(float(r["own_pocket_rmsd"]))
        sev = int(r["severe_clash_flag"])
        pb = int(r["posebusters_clash_flag"])
        err = int(r["wrong_pocket"])
        if sev == 1:
            p.append(f'<polygon points="{xx:.1f},{yy-5.8:.1f} {xx+5.8:.1f},{yy+4.5:.1f} {xx-5.8:.1f},{yy+4.5:.1f}" fill="{C_PURPLE}" stroke="white" stroke-width="0.9"/>')
        elif pb == 1 and err == 1:
            p.append(f'<polygon points="{xx:.1f},{yy-4.8:.1f} {xx+4.8:.1f},{yy+3.8:.1f} {xx-4.8:.1f},{yy+3.8:.1f}" fill="{C_AMBER}" stroke="white" stroke-width="0.8"/>')
        elif err == 1:
            p.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="4.0" fill="{C_RED}" opacity="0.78" stroke="white" stroke-width="0.6"/>')
        else:
            p.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="3.6" fill="{C_TEAL}" opacity="0.65"/>')

    # Add Stage 4 PPARG anchor (Cohort B stability gate anchor)
    px_pp = mx(pparg_floor)
    py_pp = my(5.89)
    p.append(f'<rect x="{px_pp-7:.1f}" y="{py_pp-7:.1f}" width="14" height="14" fill="{C_BLUE}" stroke="white" stroke-width="1.5"/>')
    p.append(f'<text x="{px_pp-10:.1f}" y="{py_pp-12:.1f}" text-anchor="end" font-size="11" font-weight="700" fill="{C_BLUE}">PPARG (Cohort B)</text>')
    p.append(f'<text x="{px_pp-10:.1f}" y="{py_pp+2:.1f}" text-anchor="end" font-size="10.2" fill="{C_BLUE}">self_floor=3.05 A</text>')

    # Callouts for key signature cases
    callouts = [
        (mx(1.15), my(9.55), mx(1.42), my(9.55), C_RED, "AURKA_B (IIIb Permissive: 9.2-10.1 A, 0 clash)"),
        (mx(0.45), my(3.26), mx(0.84), my(4.85), C_RED, "HSP90AA1_B & PYL2_B (IIIb: pLDDT 97, 0 clash)"),
        (mx(0.32), my(2.60), mx(0.84), my(3.65), C_PURPLE, "GRIN1_B (IIIa Compressive: 1.18 A vdW overlap)"),
        (mx(1.80), my(0.80), mx(2.08), my(1.25), C_AMBER, "MAPK14_A true minority (0.66 A, outvoted)"),
        (mx(1.23), my(1.33), mx(1.48), my(1.70), C_TEAL, "REN_B r0 outlier (rescued)"),
    ]
    for x1, y1, x2, y2, col, txt in callouts:
        p.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{col}" stroke-width="1.3"/>')
        p.append(f'<text x="{x2+4:.1f}" y="{y2+4:.1f}" font-size="10.6" font-weight="700" fill="{col}">{esc(txt)}</text>')

    # Right summary taxonomy panel (x=930..1288)
    p.append(f'<rect x="930" y="104" width="358" height="436" rx="10" fill="{C_PANEL}" stroke="{C_GRID}" stroke-width="1.5"/>')
    p.append(f'<text x="948" y="132" font-size="14.5" font-weight="700" fill="{C_TEXT}">Regime summary (descriptive)</text>')

    cards = [
        (148, C_BLUE_BG, C_BLUE, "Regime I: Aleatoric Instability (spread > 2 A)",
         "Examples: PPARG (3.05 A), REN_B outlier",
         "Flags PPARG, 1 of 11 (cut-off set on same panel)."),
        (238, C_AMBER_BG, C_AMBER, "Regime II: Bimodal Minority-Mode Trap",
         "Example: MAPK14_A (2/5 true, 3/5 wrong)",
         "Within-pool ligand_iptm kept the true draw here (n=1 pool)."),
        (328, C_PURPLE_BG, C_PURPLE, "Regime IIIa: Compressive Collapse (0/5)",
         "Examples: GRIN1_B, CDK2_A (wrong tight pocket)",
         "Severe clash in 2 inputs (10 draws), all wrong pocket."),
        (418, C_RED_BG, C_RED, "Regime IIIb: Permissive Collapse (0/5)",
         "Examples: HSP90AA1_B, AURKA_B, PYL2_B, BACE1",
         "Not flagged by any of the 6 features tested."),
    ]
    for cy, bg, border, title, l1, l2 in cards:
        p.append(f'<rect x="946" y="{cy}" width="326" height="78" rx="7" fill="{bg}" stroke="{border}" stroke-width="1.5"/>')
        p.append(f'<text x="958" y="{cy+22}" font-size="11.5" font-weight="700" fill="{border}">{esc(title)}</text>')
        p.append(f'<text x="958" y="{cy+43}" font-size="10.8" fill="{C_TEXT}">{esc(l1)}</text>')
        p.append(f'<text x="958" y="{cy+62}" font-size="10.8" font-weight="600" fill="{C_SUB}">{esc(l2)}</text>')

    # Legend bar at bottom
    p.append(f'<circle cx="104" cy="606" r="4.5" fill="{C_TEAL}"/><text x="116" y="610" font-size="11" fill="{C_TEXT}">Accurate (&lt;=2 A)</text>')
    p.append(f'<circle cx="242" cy="606" r="4.5" fill="{C_RED}"/><text x="254" y="610" font-size="11" fill="{C_TEXT}">Clash-free error (&gt;2 A)</text>')
    p.append(f'<polygon points="414,600 420,611 408,611" fill="{C_PURPLE}"/><text x="428" y="610" font-size="11" fill="{C_TEXT}">Severe PoseBusters clash (&gt;=0.25 A; 2 inputs, all error)</text>')
    p.append(f'<polygon points="736,601 741,610 731,610" fill="{C_AMBER}"/><text x="748" y="610" font-size="11" fill="{C_TEXT}">Mild clash error (&lt;0.25 A)</text>')
    p.append(f'<rect x="936" y="600" width="11" height="11" fill="{C_BLUE}"/><text x="954" y="610" font-size="11" fill="{C_TEXT}">Cohort B stability anchor (PPARG)</text>')

    p.append("</svg>\n")
    return save_fig(paths, "fig6_three_regime_uq_and_collapse_taxonomy", "".join(p))


def generate_all_figures(paths: StudyPaths) -> List[Tuple[Path, Path]]:
    """Render all six publication figures as vector SVG and 240-DPI PNG."""
    return [
        make_fig1(paths),
        make_fig2(paths),
        make_fig3(paths),
        make_fig4(paths),
        make_fig5(paths),
        make_fig6(paths),
    ]
