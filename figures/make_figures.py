"""Draw the main paper figures (SVG and PNG via rsvg-convert).

Usage (from the command line):

    python3 figures/make_figures.py [--upstream PATH] [--out-dir PATH]

  --upstream  folder that holds data/ and results/ of the pocket study
              (default: the sibling folder ../pocket_study of this script)
  --out-dir   folder that receives fig_*.svg and fig_*.png
              (default: this figures/ directory)

Usage (from a notebook):

    import make_figures as mf
    paths = mf.fig_grid(Path("../pocket_study"), Path("out"))
    # or with a table that the notebook has just recomputed:
    paths = mf.fig_grid(upstream, out_dir, grid_rows=my_rows)

Every fig_* function takes the upstream folder and the output folder, writes
one figure and returns the list of files it wrote. fig_task and fig_flexibility
are schematics (drawings with no data) and take only the output folder. Nothing
is drawn when this module is imported.

Needs only the Python standard library; PNG/PDF rendering uses rsvg-convert when installed (skipped with a warning otherwise).
Every plotted number is read from these files under the upstream folder
(paths relative to it, then the function or functions that read the file):

    data/cases.csv                                        fig_benchmark, fig_preference
    data/scores/scores_scale15.csv                        fig_preference, fig_confidence
    data/scores/scores_scale12.csv                        fig_confidence
    results/msa_grid/grid_protein_by_protein.csv          fig_preference
    results/msa_grid/grid_master_table.csv                fig_grid, fig_selection
    results/supplementary/pose_features_model_comparison.csv   fig_warning
    results/selection_top2/top2_selection_summary.csv     fig_selection

fig_grid, fig_warning and fig_selection also accept the rows of the tables they
read as keyword arguments (lists of dicts, one dict per CSV row with the column
names as keys, exactly what read() returns), so that a notebook can pass tables
it has recomputed instead of the files on disk.

Figures are drawn at the width of one text column (222 pt), so a font size of
6.5 here is 6.5 pt on the page when included with width=\\columnwidth. The
exception is fig_task, which spans both columns (470 pt, width=\\textwidth).
"""
from __future__ import annotations

import argparse
import csv
import math
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_UPSTREAM = HERE.parent / "pocket_study"
DEFAULT_OUT = HERE
W = 222.0  # one column, in pt

# Inks
INK = "#191919"
INK2 = "#5f6368"
GRID = "#d9dce0"
SLATE = "#5b6770"
# Ligand A / ligand B
TEAL = "#007f8c"
ORANGE = "#e85e0e"
# Outcome of an input
C_OK = "#2a78d6"
C_SEL = "#f2a600"
C_GEN = "#d64545"

KINASES = {"AURKA", "CDK2", "CSNK2A1", "EGFR", "FGFR1", "MAP4K4", "MAPK14", "MET", "NTRK2"}

ARMS = [  # (name, seed, msa depth, step_scale) in the order of the report's tables
    ("scale15", 0, 256, 1.5),
    ("scale12", 0, 256, 1.2),
    ("msa32_scale15", 0, 32, 1.5),
    ("msa32_scale12", 0, 32, 1.2),
    ("seed1_msa256_scale15", 1, 256, 1.5),
    ("seed1_msa256_scale12", 1, 256, 1.2),
    ("seed1_msa32_scale15", 1, 32, 1.5),
    ("seed1_msa32_scale12", 1, 32, 1.2),
]


# --------------------------------------------------------------------------- SVG helpers
class Svg:
    def __init__(self, height: float, width: float = W):
        self.w, self.h = width, height
        self.parts: list[str] = []

    def add(self, s: str) -> None:
        self.parts.append(s)

    def text(self, x, y, s, size=6.5, anchor="start", fill=INK, weight="normal",
             style="normal", family="DejaVu Sans", extra=""):
        s = str(s).replace("&", "&amp;").replace("<", "&lt;")
        self.add(f'<text x="{x:.2f}" y="{y:.2f}" font-family="{family}" font-size="{size}" '
                 f'text-anchor="{anchor}" fill="{fill}" font-weight="{weight}" '
                 f'font-style="{style}" {extra}>{s}</text>')

    def rect(self, x, y, w, h, fill="none", stroke="none", sw=0.6, rx=0.0, extra=""):
        self.add(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" rx="{rx}" '
                 f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}" {extra}/>')

    def line(self, x1, y1, x2, y2, stroke=INK, sw=0.6, dash="", cap="butt"):
        d = f'stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
                 f'stroke="{stroke}" stroke-width="{sw}" stroke-linecap="{cap}" {d}/>')

    def circle(self, x, y, r, fill=INK, stroke="none", sw=0.6, opacity=1.0):
        self.add(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{fill}" stroke="{stroke}" '
                 f'stroke-width="{sw}" opacity="{opacity}"/>')

    def path(self, d, fill="none", stroke=INK, sw=0.6, extra=""):
        self.add(f'<path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" {extra}/>')

    def arrow(self, x1, y1, x2, y2, stroke=INK2, sw=0.9, head=3.2):
        ang = math.atan2(y2 - y1, x2 - x1)
        bx, by = x2 - head * math.cos(ang), y2 - head * math.sin(ang)
        self.line(x1, y1, bx, by, stroke=stroke, sw=sw)
        px, py = -math.sin(ang) * head * 0.55, math.cos(ang) * head * 0.55
        self.add(f'<polygon points="{x2:.2f},{y2:.2f} {bx + px:.2f},{by + py:.2f} '
                 f'{bx - px:.2f},{by - py:.2f}" fill="{stroke}"/>')

    def save(self, name: str, out_dir: Path, formats=("svg", "png")) -> list[Path]:
        """Write <out_dir>/<name>.<format> for every requested format and return the paths.

        The SVG is always written (rsvg-convert reads it to make the PDF and PNG);
        if rsvg-convert is not installed, PDF/PNG rendering is skipped with a warning.
        """
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        svg = out_dir / f"{name}.svg"
        svg.write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}pt" height="{self.h}pt" '
            f'viewBox="0 0 {self.w} {self.h}">\n'
            f'<rect width="{self.w}" height="{self.h}" fill="#ffffff"/>\n'
            + "\n".join(self.parts) + "\n</svg>\n", encoding="utf-8")
        written: list[Path] = []
        if "svg" in formats:
            written.append(svg)
        need_raster = [f for f in formats if f in ("pdf", "png")]
        if need_raster and shutil.which("rsvg-convert") is None:
            print(
                f"WARNING: rsvg-convert not found; wrote {svg} and skipped {'/'.join(need_raster)} rendering.",
                file=sys.stderr,
            )
            return written or [svg]
        if "pdf" in formats:
            pdf = out_dir / f"{name}.pdf"
            subprocess.run(["rsvg-convert", "-f", "pdf", "-o", str(pdf), str(svg)], check=True)
            written.append(pdf)
            print("wrote", pdf)
        if "png" in formats:
            png = out_dir / f"{name}.png"
            subprocess.run(["rsvg-convert", "-z", "4", "-o", str(png), str(svg)], check=True)
            written.append(png)
        if "svg" not in formats:
            svg.unlink()
        return written


def read(path: Path) -> list[dict]:
    """Load a CSV file as a list of dicts, one per row, keyed by the column names (all strings)."""
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def hexagon(cx, cy, r, rot=30.0) -> str:
    pts = [(cx + r * math.cos(math.radians(rot + 60 * k)), cy + r * math.sin(math.radians(rot + 60 * k)))
           for k in range(6)]
    return "M" + " L".join(f"{x:.2f},{y:.2f}" for x, y in pts) + " Z"


# --------------------------------------------------------------------------- cartoon protein
BODY = ("M -12,-20 C -22,-26 -32,-14 -30,0 C -28,16 -14,24 2,23 C 18,22 30,14 30,0 "
        "C 30,-12 22,-24 12,-20 C 11,-12 9,-4 0,-4 C -9,-4 -11,-12 -12,-20 Z")
LID = {
    "apo": "M 12,-20 C 17,-29 23,-33 31,-33",
    "A": "M 12,-20 C 7,-28 -6,-28 -12,-21",
    "B": "M 12,-20 C 15,-31 7,-39 -5,-37",
}


def protein(s: Svg, cx, cy, state: str, scale=1.0, colour=None):
    """Cartoon protein with a pocket at the top, a mobile loop (the lid) and a ligand."""
    col = colour or {"apo": SLATE, "A": TEAL, "B": ORANGE}[state]
    s.add(f'<g transform="translate({cx:.2f},{cy:.2f}) scale({scale})">')
    s.path(BODY, fill="#e4e7ea", stroke="#9aa1a8", sw=0.7)
    if state == "A":
        s.path(hexagon(0, -12.5, 5.2), fill=col, stroke="none", extra='fill-opacity="0.85"')
    if state == "B":
        s.path(hexagon(-1.5, -12.5, 5.2), fill=col, stroke="none", extra='fill-opacity="0.85"')
        s.path(hexagon(3.0, -21.5, 5.2), fill=col, stroke="none", extra='fill-opacity="0.85"')
    s.path(LID[state], stroke=col, sw=3.2, extra='stroke-linecap="round"')
    s.add("</g>")


# --------------------------------------------------------------------------- Fig. 1: the task
def fused_rings(s: Svg, cx, cy, r, stroke=INK, sw=0.9):
    """The example ligand: two fused six-membered rings with a substituent."""
    dx = r * math.cos(math.radians(30))
    s.path(hexagon(cx - dx, cy, r), stroke=stroke, sw=sw, extra='stroke-linejoin="round"')
    s.path(hexagon(cx + dx, cy, r), stroke=stroke, sw=sw, extra='stroke-linejoin="round"')
    s.line(cx + 2 * dx, cy - r / 2, cx + 2.9 * dx, cy - r, stroke=stroke, sw=sw, cap="round")


def fig_task(out_dir: Path) -> list[Path]:
    """Full text width (470 pt), drawn 1:1: a font size of 7 here is 7 pt on the page.

    The co-varying residue pair (yellow) is followed through the model: two MSA columns,
    one entry of the pair map, two neighbouring residues in the predicted structure.
    """
    width, height = 470.0, 106.0
    s = Svg(height, width)
    yellow, amber = "#ffd45e", "#8a6500"
    top, bottom = 13.0, 105.0
    mid = (top + bottom) / 2
    i_cov, j_cov = 2, 5  # the two co-varying positions

    def heading(x, label):
        s.text(x, 8, label, size=7.5, weight="bold", fill=INK2)

    # ---- input: alignment (its first row is the protein itself) and ligand
    heading(0.5, "Input")
    box = dict(fill="#f6f7f8", stroke=GRID, sw=0.7, rx=3)
    s.rect(0.5, top, 173, 64, **box)
    rows = ["MKVLAEGHLR", "MKILADGHLK", "MRVLSEGHFR", "MKILADGYLK"]
    pitch, x0, y0, lead = 8.0, 91.0, 29.5, 9.6
    for c in (i_cov, j_cov):
        s.rect(x0 + c * pitch - 3.7, y0 - 7.4, 7.4, 3 * lead + 10, fill=yellow, rx=1.4)
    xa, xb = x0 + i_cov * pitch, x0 + j_cov * pitch
    s.path(f"M {xa:.2f},{y0 - 8.4:.2f} C {xa + 4:.2f},{y0 - 13.5:.2f} {xb - 4:.2f},{y0 - 13.5:.2f} "
           f"{xb:.2f},{y0 - 8.4:.2f}", stroke="#b98900", sw=0.9)
    for r, row in enumerate(rows):
        for i, ch in enumerate(row):
            s.text(x0 + i * pitch, y0 + r * lead, ch, size=7.4, family="DejaVu Sans Mono",
                   anchor="middle", fill=INK if r == 0 else INK2, weight="bold" if r == 0 else "normal")
    s.text(6, y0, "Protein sequence", size=7, weight="bold")
    s.text(6, y0 + 1.55 * lead, "Related", size=7, weight="bold")
    s.text(6, y0 + 2.45 * lead, "sequences (MSA)", size=7, weight="bold")
    s.text(168, 72, "columns that change together", size=6.5, fill=amber, anchor="end")

    s.rect(0.5, 81, 173, bottom - 81, **box)
    s.text(6, 95.5, "Ligand", size=7, weight="bold")
    fused_rings(s, 96.5, 93.5, 5.2)
    s.text(115, 95.8, "small molecule", size=6.5, fill=INK2, anchor="start")

    # ---- model: trunk, then diffusion
    mx, mw = 192.0, 168.0
    heading(mx, "Boltz-2")
    s.arrow(176, 45, mx - 2, 45, sw=1.1, head=4)
    s.arrow(176, 93, mx - 2, 93, sw=1.1, head=4)
    s.rect(mx, top, mw, bottom - top, fill="#eef3fb", stroke="#9db8e0", sw=0.8, rx=3)
    pw, py, ph = 73.0, top + 5, bottom - top - 10
    ax, bx = mx + 5, mx + mw - 5 - pw
    for x, title in ((ax, "Trunk"), (bx, "Diffusion")):
        s.rect(x, py, pw, ph, fill="#ffffff", stroke="#c5d4ec", sw=0.6, rx=2)
        s.text(x + pw / 2, py + 10, title, size=7, weight="bold", anchor="middle")
    s.arrow(ax + pw + 1, mid, bx - 1, mid, sw=1.1, head=4)

    # pair map: shade = how close two residues are, strongest next to the diagonal
    n, cell = len(rows[0]), 4.4
    gx, gy = ax + (pw - n * cell) / 2, py + 14.5
    shade = {0: "#2a78d6", 1: "#7da9e6", 2: "#bcd2f2"}
    contacts = {(1, 6): 1, (0, 7): 2, (1, 7): 2, (6, 9): 2}
    for r in range(n):
        for c in range(n):
            lo, hi = min(r, c), max(r, c)
            col = shade.get(min(hi - lo, contacts.get((lo, hi), 9)), "#eef3fb")
            if (lo, hi) == (i_cov, j_cov):
                col = yellow
            s.rect(gx + c * cell, gy + r * cell, cell - 0.45, cell - 0.45, fill=col)
    s.text(ax + pw / 2, py + 68, "which residues", size=6.5, fill=INK2, anchor="middle")
    s.text(ax + pw / 2, py + 75.8, "are close in 3D?", size=6.5, fill=INK2, anchor="middle")

    # noise -> chain; residues i_cov and j_cov end up next to each other
    cy = py + 36
    noise = [(-27, -11), (-21, 5), (-29, 1), (-17, -13), (-13, -3), (-24, 13), (-12, 11), (-22, -5),
             (-31, 10), (-16, 3)]
    c0 = bx + pw / 2
    for k, (dx, dy) in enumerate(noise):
        s.circle(c0 + dx, cy + dy, 1.5, fill=SLATE)
    s.arrow(c0 - 7.5, cy, c0 + 3.5, cy, sw=1.0, head=3.6)
    fold = [(10.5, 14), (13, 6.5), (12, -1), (11, -9), (19.5, -11.5), (21, -2.5), (20.5, 6), (22, 14),
            (29, 11), (31, 3)]
    s.path("M" + " L".join(f"{c0 + x:.2f},{cy + y:.2f}" for x, y in fold), stroke=SLATE, sw=0.9,
           extra='stroke-linejoin="round"')
    for k, (x, y) in enumerate(fold):
        hot = k in (i_cov, j_cov)
        s.circle(c0 + x, cy + y, 2.5 if hot else 1.5, fill=yellow if hot else SLATE,
                 stroke="#b98900" if hot else "none", sw=0.7)
    s.text(c0, py + 68, "from random to", size=6.5, fill=INK2, anchor="middle")
    s.text(c0, py + 75.8, "final positions", size=6.5, fill=INK2, anchor="middle")

    # ---- output: one structure in front of the other samples
    ox = 379.0
    heading(ox, "Output")
    s.arrow(mx + mw + 2, mid, ox - 2, mid, sw=1.1, head=4)
    px, pyc = 421.0, 51.0
    for k in (2, 1):
        s.add(f'<g transform="translate({px + 4.5 * k:.2f},{pyc - 3.2 * k:.2f})">')
        s.path(BODY, fill="#f3f4f5", stroke="#c9cdd1", sw=0.7)
        s.path(LID["A"], stroke="#c9cdd1", sw=3.2, extra='stroke-linecap="round"')
        s.add("</g>")
    s.add(f'<g transform="translate({px:.2f},{pyc:.2f})">')
    s.path("M -12,-20 C -6,-28 7,-28 12,-20 C 11,-12 9,-4 0,-4 C -9,-4 -11,-12 -12,-20 Z",
           fill="#ffffff", stroke="none")  # the pocket hides the samples behind it
    s.path(BODY, fill="#e4e7ea", stroke="#9aa1a8", sw=0.8)
    s.path(LID["A"], stroke=SLATE, sw=3.2, extra='stroke-linecap="round"')
    s.add("</g>")
    fused_rings(s, px - 1, pyc - 12.3, 3.5, sw=1.0)
    s.line(px, pyc - 2.6, px, pyc + 2.4, stroke=INK2, sw=0.6)
    s.text(px, pyc + 8.6, "pocket", size=6.5, fill=INK2, anchor="middle")
    s.text(424, 87, "protein with ligand", size=7, weight="bold", anchor="middle")
    s.text(424, 95.5, "5 samples, each with", size=6.5, fill=INK2, anchor="middle")
    s.text(424, 103.3, "a confidence score", size=6.5, fill=INK2, anchor="middle")
    return s.save("fig_task", out_dir)


# --------------------------------------------------------------------------- Fig. 2: flexibility
def fig_flexibility(out_dir: Path) -> list[Path]:
    """Schematic of the two kinds of pocket change (no data)."""
    s = Svg(100)
    xs = [37, 111, 185]
    for x, state, title, col in zip(xs, ("apo", "A", "B"),
                                    ("No ligand (apo)", "With ligand A", "With ligand B"),
                                    (INK, TEAL, ORANGE)):
        s.text(x, 8, title, size=6.5, weight="bold", anchor="middle", fill=INK)
        protein(s, x, 50, state, scale=1.0)
    # the two kinds of change
    def bracket(x1, x2, y, label, sub, col):
        s.path(f"M {x1},{y - 3} L {x1},{y} L {x2},{y} L {x2},{y - 3}", stroke=col, sw=0.8)
        s.text((x1 + x2) / 2, y + 8, label, size=6.2, anchor="middle", weight="bold", fill=INK)
        s.text((x1 + x2) / 2, y + 15, sub, size=5.6, anchor="middle", fill=INK2)
    bracket(12, 104, 80, "a ligand binds", "well studied", INK2)
    bracket(118, 210, 80, "the ligand changes", "this report", INK)
    s.arrow(68, 50, 79, 50)
    s.arrow(142, 50, 153, 50)
    s.arrow(153, 54.5, 142, 54.5)
    s.text(37, 41.5, "pocket", size=5.2, fill=INK2, anchor="middle")
    s.text(72, 20.5, "loop", size=5.2, fill=INK2)
    return s.save("fig_flexibility", out_dir)


# --------------------------------------------------------------------------- Fig. 3: benchmark
def fig_benchmark(upstream: Path, out_dir: Path) -> list[Path]:
    """Pocket shift of the 15 proteins, from data/cases.csv."""
    up = Path(upstream)
    cases = read(up / "data/cases.csv")
    cases.sort(key=lambda r: -float(r["A_B_A"]))
    rh, top = 5.9, 14
    s = Svg(top + rh * len(cases) + 19)
    x0, x1, vmax = 52.0, 214.0, 10.0
    fx = lambda v: x0 + (x1 - x0) * v / vmax
    ybot = top + rh * len(cases)
    for v in range(0, 11, 2):
        s.line(fx(v), top - 2, fx(v), ybot, stroke=GRID, sw=0.5)
        s.text(fx(v), ybot + 8, v, size=6, anchor="middle", fill=INK2)
    s.text((x0 + x1) / 2, ybot + 17, "pocket shift between two experimental structures (Å)", size=6,
           anchor="middle", fill=INK2)
    s.line(fx(2), top - 2, fx(2), ybot, stroke=INK, sw=0.7, dash="2 1.6")
    # legend
    s.rect(x0, 4.6, 12, 3.4, fill=SLATE, rx=1.2)
    s.text(x0 + 15, 8.6, "ligand A vs. ligand B", size=6)
    s.circle(x0 + 88, 6.3, 2.1, fill="#ffffff", stroke=INK, sw=0.8)
    s.text(x0 + 93, 8.6, "no ligand vs. ligand A", size=6)
    for i, r in enumerate(cases):
        y = top + rh * i + rh / 2
        name = r["case"] + ("†" if r["case"] in KINASES else "")
        s.text(x0 - 4, y + 2.2, name, size=6, anchor="end")
        s.rect(x0, y - 1.7, fx(float(r["A_B_A"])) - x0, 3.4, fill=SLATE, rx=1.2)
        s.circle(fx(float(r["apo_A_A"])), y, 2.1, fill="#ffffff", stroke=INK, sw=0.8)
    s.text(x1, ybot - 2.2, "dashed line: 2 Å, the minimum we required", size=5.6, fill=INK, anchor="end")
    return s.save("fig_benchmark", out_dir)


# --------------------------------------------------------------------------- Fig. 5: preference
def fig_preference(upstream: Path, out_dir: Path, arm: str = "scale15") -> list[Path]:
    """Where each prediction lands between the two reference pockets, one arm.

    Reads data/cases.csv, data/scores/scores_<arm>.csv and
    results/msa_grid/grid_protein_by_protein.csv.
    """
    up = Path(upstream)
    cases = {r["case"]: r for r in read(up / "data/cases.csv")}
    scores = [r for r in read(up / f"data/scores/scores_{arm}.csv") if r["state"] in ("A", "B")]
    pref = {r["protein"]: r[f"{arm}_r0_pref"] for r in read(up / "results/msa_grid/grid_protein_by_protein.csv")}

    def pos(r):  # -1 at the ligand-A reference, +1 at the ligand-B reference
        return (float(r["rmsd_to_A"]) - float(r["rmsd_to_B"])) / float(cases[r["protein"]]["A_B_A"])

    groups = [
        ("Each ligand gets its own pocket", [p for p, v in pref.items() if v == "A/B"]),
        ("Neither (swapped)", [p for p, v in pref.items() if v not in ("A/B", "A/A", "B/B")]),
        ("Both ligands get the same pocket", [p for p, v in pref.items() if v == "A/A"]
         + [p for p, v in pref.items() if v == "B/B"]),
    ]
    rh, gh, top = 8.5, 10.5, 22
    n = sum(len(g[1]) for g in groups)
    height = top + n * rh + len(groups) * gh + 30
    s = Svg(height)
    x0, x1 = 60.0, 214.0
    xm = (x0 + x1) / 2
    fx = lambda v: xm + (x1 - x0) / 2 * max(-1.0, min(1.0, v))
    ybot = height - 30
    s.rect(x0, top - 3, xm - x0, ybot - top + 3, fill=TEAL, extra='fill-opacity="0.07"')
    s.rect(xm, top - 3, x1 - xm, ybot - top + 3, fill=ORANGE, extra='fill-opacity="0.07"')
    s.line(xm, top - 3, xm, ybot, stroke=INK2, sw=0.5, dash="1.5 1.5")
    s.text(x0 + 2, 9, "◀ nearer the ligand-A", size=6, fill=INK)
    s.text(x0 + 2, 16, "    reference pocket", size=6, fill=INK)
    s.text(x1 - 2, 9, "nearer the ligand-B ▶", size=6, fill=INK, anchor="end")
    s.text(x1 - 2, 16, "reference pocket    ", size=6, fill=INK, anchor="end")
    y = top
    for title, prots in groups:
        s.text(4, y + 6.8, f"{title} ({len(prots)})", size=6.2, weight="bold")
        s.line(4, y + 9.2, x1, y + 9.2, stroke=GRID, sw=0.5)
        y += gh
        for p in prots:
            yc = y + rh / 2
            s.text(x0 - 4, yc + 2.2, p, size=6, anchor="end")
            for state, col, dy in (("A", TEAL, -1.9), ("B", ORANGE, 1.9)):
                rows = [r for r in scores if r["protein"] == p and r["state"] == state]
                for r in rows:
                    if r["rank"] != "0":
                        s.circle(fx(pos(r)), yc + dy, 1.35, fill=col, opacity=0.5)
                for r in rows:
                    if r["rank"] == "0":
                        s.circle(fx(pos(r)), yc + dy, 2.7, fill=col, stroke="#ffffff", sw=0.7)
            y += rh
    for v, lab in ((-1, "at reference A"), (0, "halfway"), (1, "at reference B")):
        s.line(fx(v), ybot, fx(v), ybot + 2.5, stroke=INK2, sw=0.5)
        s.text(fx(v), ybot + 9.5, lab, size=5.8, fill=INK2,
               anchor="start" if v < 0 else ("end" if v > 0 else "middle"))
    s.line(x0, ybot, x1, ybot, stroke=INK2, sw=0.5)
    # legend
    yl = height - 7
    s.circle(8, yl - 2.2, 2.7, fill=TEAL, stroke="#ffffff", sw=0.7)
    s.text(13, yl, "predicted with ligand A", size=6)
    s.circle(92, yl - 2.2, 2.7, fill=ORANGE, stroke="#ffffff", sw=0.7)
    s.text(97, yl, "with ligand B", size=6)
    s.circle(146, yl - 2.2, 1.35, fill=SLATE, opacity=0.6)
    s.text(150, yl, "other four samples", size=6, fill=INK2)
    return s.save("fig_preference", out_dir)


# --------------------------------------------------------------------------- Fig. 6: the eight runs
def fig_grid(upstream: Path, out_dir: Path, grid_rows: list[dict] | None = None) -> list[Path]:
    """The eight sampling arms: spread and bound-input outcome.

    grid_rows: rows of results/msa_grid/grid_master_table.csv (as read() returns them);
    loaded from upstream when not given.
    """
    if grid_rows is None:
        grid_rows = read(Path(upstream) / "results/msa_grid/grid_master_table.csv")
    rows = {r["arm"]: r for r in grid_rows}
    rh, top = 10.0, 24
    s = Svg(top + 8 * rh + 2 * 3 + 3)
    ax0, ax1, amax = 62.0, 112.0, 1.6     # panel a: spread
    bx0, bx1, bmax = 126.0, 216.0, 30.0   # panel b: 30 bound inputs
    fa = lambda v: ax0 + (ax1 - ax0) * v / amax
    fb = lambda v: bx0 + (bx1 - bx0) * v / bmax
    # column heads
    for x, t in ((6, "seed"), (24, "MSA"), (44, "step")):
        s.text(x, top - 4, t, size=5.8, fill=INK2)
    s.text(ax0, top - 4, "spread (Å)", size=6.2, weight="bold")
    s.text(bx0, top - 4, "30 ligand-bound inputs", size=6.2, weight="bold")
    # legend of the right panel
    lx = 4.0
    for col, lab, w in ((C_OK, "top confidence correct", 73), (C_SEL, "selection failure", 55),
                        (C_GEN, "generation failure", 0)):
        s.rect(lx, 3.4, 5, 4.2, fill=col, rx=1)
        s.text(lx + 6.5, 7.2, lab, size=5.6, fill=INK)
        lx += w + 6.5
    y = top
    for i, (arm, seed, depth, scale) in enumerate(ARMS):
        if i == 4:
            y += 6
            s.line(4, y - 3, bx1, y - 3, stroke=GRID, sw=0.5)
        r = rows[arm]
        yc = y + rh / 2
        s.text(10, yc + 2.2, seed, size=6, anchor="middle")
        s.text(30, yc + 2.2, depth, size=6, anchor="middle")
        s.text(50, yc + 2.2, scale, size=6, anchor="middle",
               weight="bold" if scale == 1.2 else "normal")
        sp = float(r["core_pair_mean_all45_A"])
        s.rect(ax0, yc - 2.6, fa(sp) - ax0, 5.2, fill=SLATE, rx=1.5)
        s.text(fa(sp) + 2, yc + 2.1, f"{sp:.2f}", size=5.6, fill=INK)
        top1 = int(r["rank0_bound_acc_of_30"]); best = int(r["oracle_bound_acc_of_30"])
        segs = ((0, top1, C_OK, "#ffffff"), (top1, best, C_SEL, INK), (best, 30, C_GEN, "#ffffff"))
        for a, b, col, ink in segs:
            s.rect(fb(a) + 0.5, yc - 3.2, fb(b) - fb(a) - 1.0, 6.4, fill=col, rx=1.2)
            s.text((fb(a) + fb(b)) / 2, yc + 2.1, b - a, size=5.6, fill=ink, anchor="middle", weight="bold")
        y += rh
    s.line(ax0, top - 1, ax0, y, stroke=INK2, sw=0.5)
    return s.save("fig_grid", out_dir)


# --------------------------------------------------------------------------- Fig. 7a: confidence
def fig_confidence(upstream: Path, out_dir: Path) -> list[Path]:
    """Confidence score against pocket error, from data/scores/scores_scale15.csv and scores_scale12.csv."""
    up = Path(upstream)
    pts = []
    for arm in ("scale15", "scale12"):
        for r in read(up / f"data/scores/scores_{arm}.csv"):
            if r["state"] in ("A", "B"):
                pts.append((float(r["confidence_score"]), float(r["own_pocket_rmsd"]), r["protein"], r["state"]))
    s = Svg(100)
    x0, x1, y0, y1 = 30.0, 214.0, 80.0, 7.0
    cmin, cmax = 0.82, 1.0
    lo, hi = math.log10(0.15), math.log10(12)
    fx = lambda c: x0 + (x1 - x0) * (c - cmin) / (cmax - cmin)
    fy = lambda e: y0 + (y1 - y0) * (math.log10(e) - lo) / (hi - lo)
    for e in (0.2, 0.5, 1, 2, 5, 10):
        s.line(x0, fy(e), x1, fy(e), stroke=GRID, sw=0.5)
        s.text(x0 - 3, fy(e) + 2.1, e, size=5.8, anchor="end", fill=INK2)
    for c in (0.85, 0.90, 0.95, 1.00):
        s.line(fx(c), y0, fx(c), y0 + 2.5, stroke=INK2, sw=0.5)
        s.text(fx(c), y0 + 9.5, f"{c:.2f}", size=5.8, anchor="middle", fill=INK2)
    s.line(x0, y0, x1, y0, stroke=INK2, sw=0.5)
    s.line(x0, fy(2), x1, fy(2), stroke=INK, sw=0.7, dash="2 1.6")
    s.text((x0 + x1) / 2, y0 + 18, "Boltz-2 confidence score", size=6, anchor="middle", fill=INK2)
    s.text(7, (y0 + y1) / 2, "pocket error (Å)", size=6, anchor="middle", fill=INK2,
           extra=f'transform="rotate(-90 7 {(y0 + y1) / 2:.1f})"')
    for c, e, _, _ in sorted(pts, key=lambda p: p[1] > 2):
        wrong = e > 2.0
        s.circle(fx(max(c, cmin)), fy(min(max(e, 0.15), 12)), 1.5, fill=C_GEN if wrong else C_OK,
                 stroke="#ffffff", sw=0.3, opacity=0.8)
    s.text(x1, fy(2) - 3.5, "wrong", size=5.8, fill=INK, weight="bold", anchor="end")
    s.text(x1, fy(2) + 7.5, "correct", size=5.8, fill=INK, weight="bold", anchor="end")
    hs = [(c, e) for c, e, p, st in pts if p == "HSP90AA1" and st == "B"]
    cx, cy = sum(fx(c) for c, _ in hs) / len(hs), sum(fy(e) for _, e in hs) / len(hs)
    s.add(f'<ellipse cx="{cx:.1f}" cy="{cy:.1f}" rx="6.5" ry="5" fill="none" stroke="{INK}" stroke-width="0.6"/>')
    s.line(cx + 5.5, cy - 3.5, cx + 13, cy - 11, stroke=INK, sw=0.5)
    s.text(x1, cy - 16.5, "HSP90AA1 with ligand B:", size=5.6, fill=INK, anchor="end")
    s.text(x1, cy - 10.5, "all ten confident, all wrong", size=5.6, fill=INK2, anchor="end")
    n_wrong = sum(e > 2 for _, e, _, _ in pts)
    print(f"fig_confidence: {len(pts)} bound predictions, {n_wrong} wrong; "
          f"confidence {min(p[0] for p in pts):.3f}-{max(p[0] for p in pts):.3f}; "
          f"error {min(p[1] for p in pts):.2f}-{max(p[1] for p in pts):.2f}; "
          f"HSP90AA1_B confidence {min(c for c, _ in hs):.3f}-{max(c for c, _ in hs):.3f}")
    return s.save("fig_confidence", out_dir)


# --------------------------------------------------------------------------- Fig. 7b: error-warning model
def fig_warning(upstream: Path, out_dir: Path, comparison_rows: list[dict] | None = None) -> list[Path]:
    """AUROC of the pocket-error warning models.

    comparison_rows: rows of results/supplementary/pose_features_model_comparison.csv
    (as read() returns them); loaded from upstream when not given.
    """
    if comparison_rows is None:
        comparison_rows = read(Path(upstream) / "results/supplementary/pose_features_model_comparison.csv")
    rows = {(r["model"], r["cv"]): r for r in comparison_rows}
    items = [
        ("confidence score (not trained)", rows[("confidence_score", "none")], INK),
        ("logistic regression, 4 features", rows[("ml4", "lopo")], C_OK),
        ("logistic regression, 6 features", rows[("ml6", "lopo")], C_OK),
        ("6 features, unseen protein family", rows[("ml6", "loso")], C_OK),
    ]
    rh, top = 9.5, 5
    ybot = top + rh * len(items)
    s = Svg(ybot + 19)
    x0, x1, vmin, vmax = 112.0, 200.0, 0.3, 1.0
    fx = lambda v: x0 + (x1 - x0) * (v - vmin) / (vmax - vmin)
    for v in (0.4, 0.6, 0.8, 1.0):
        s.line(fx(v), top, fx(v), ybot, stroke=GRID, sw=0.5)
        s.line(fx(v), ybot, fx(v), ybot + 2.5, stroke=INK2, sw=0.5)
        s.text(fx(v), ybot + 9, f"{v:.1f}", size=5.8, anchor="middle", fill=INK2)
    s.line(x0, ybot, x1, ybot, stroke=INK2, sw=0.5)
    s.line(fx(0.5), top, fx(0.5), ybot, stroke=INK, sw=0.7, dash="2 1.6")
    s.text(fx(0.5) - 2, top + rh / 2 + 2, "chance", size=5.4, anchor="end", fill=INK)
    s.text((x0 + x1) / 2, ybot + 16.5, "AUROC for flagging a wrong pocket", size=5.8, anchor="middle", fill=INK2)
    out = []
    for i, (lab, r, col) in enumerate(items):
        yc = top + rh * i + rh / 2
        a, lo, hi = float(r["auroc"]), float(r["auroc_ci95_low"]), float(r["auroc_ci95_high"])
        out.append((lab, round(a, 3), round(lo, 3), round(hi, 3)))
        s.text(x0 - 5, yc + 2.1, lab, size=5.8, anchor="end")
        s.line(fx(lo), yc, fx(hi), yc, stroke=col, sw=1.3, cap="round")
        s.circle(fx(a), yc, 2.5, fill=col, stroke="#ffffff", sw=0.7)
        s.text(x1 + 4, yc + 2.1, f"{a:.2f}", size=5.8, weight="bold")
    print("fig_warning:", out)
    return s.save("fig_warning", out_dir)


# --------------------------------------------------------------------------- Fig. 7c: selection rules
def fig_selection(upstream: Path, out_dir: Path, summary_rows: list[dict] | None = None,
                  grid_rows: list[dict] | None = None) -> list[Path]:
    """Correct bound inputs under each selection rule, all eight arms.

    summary_rows: rows of results/selection_top2/top2_selection_summary.csv;
    grid_rows: rows of results/msa_grid/grid_master_table.csv (both as read()
    returns them); each is loaded from upstream when not given.
    """
    if summary_rows is None:
        summary_rows = read(Path(upstream) / "results/selection_top2/top2_selection_summary.csv")
    if grid_rows is None:
        grid_rows = read(Path(upstream) / "results/msa_grid/grid_master_table.csv")
    summ = [r for r in summary_rows if r["scope"] == "bound_30"]
    tot = lambda m: sum(float(r["accurate_count"]) for r in summ if r["method"] == m)
    grid = grid_rows
    iptm1 = sum(int(r["iptm_bound_acc_of_30"]) for r in grid)
    oracle = tot("oracle_best_of_5")
    bars = [
        ("Keep one prediction", None),
        ("top confidence (default)", tot("top1_confidence")),
        ("top interface confidence", iptm1),
        ("Keep two predictions", None),
        ("two most confident", tot("top2_confidence")),
        ("random pair (expected)", tot("random_pair_exact")),
        ("top confidence + most different", tot("conf1_plus_max_pocket_diff")),
    ]
    print("fig_selection:", [(b, v) for b, v in bars if v is not None], "oracle", oracle)
    rh, top = 9.0, 16
    height = top + rh * len(bars) + 18
    s = Svg(height)
    x0, x1, vmax = 100.0, 214.0, 240.0
    fx = lambda v: x0 + (x1 - x0) * v / vmax
    ybot = top + rh * len(bars)
    # region that no selection rule can reach
    s.rect(fx(oracle), top - 2, x1 - fx(oracle), ybot - top + 2, fill=C_GEN, extra='fill-opacity="0.13"')
    s.line(fx(oracle), top - 2, fx(oracle), ybot, stroke=C_GEN, sw=0.8)
    s.text(fx(oracle) - 2, 8, f"best of 5: {oracle:.0f}", size=5.8, anchor="end", fill=INK, weight="bold")
    mid = (fx(oracle) + x1) / 2
    for k, word in enumerate(("no correct", "prediction", "among", "the five")):
        s.text(mid, (top + ybot) / 2 - 8 + 6.4 * k, word, size=5.3, fill=INK, anchor="middle")
    for v in (0, 60, 120, 180, 240):
        s.line(fx(v), ybot, fx(v), ybot + 2.5, stroke=INK2, sw=0.5)
        s.text(fx(v), ybot + 9, v, size=5.8, anchor="middle", fill=INK2)
    s.line(x0, ybot, x1, ybot, stroke=INK2, sw=0.5)
    s.text((x0 + x1) / 2, ybot + 16.5, "correct bound inputs (of 240, all eight runs)", size=5.8,
           anchor="middle", fill=INK2)
    for i, (lab, v) in enumerate(bars):
        yc = top + rh * i + rh / 2
        if v is None:
            s.text(4, yc + 2.6, lab, size=6.2, weight="bold")
            continue
        s.text(x0 - 4, yc + 2.2, lab, size=5.8, anchor="end")
        s.rect(x0, yc - 2.7, fx(v) - x0, 5.4, fill=C_OK, rx=1.5)
        txt = f"{v:.0f}" if abs(v - round(v)) < 1e-6 else f"{v:.1f}"
        s.text(fx(v) - 2.5, yc + 2.1, txt, size=5.6, fill="#ffffff", anchor="end", weight="bold")
    return s.save("fig_selection", out_dir)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--upstream", type=Path, default=DEFAULT_UPSTREAM,
                    help="folder holding data/ and results/ of the pocket study "
                         "(score tables and result tables of all eight runs)")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT,
                    help="folder that receives fig_*.svg and .png")
    args = ap.parse_args(argv)
    up, out = args.upstream, args.out_dir
    fig_task(out)
    fig_flexibility(out)
    fig_benchmark(up, out)
    fig_preference(up, out)
    fig_grid(up, out)
    fig_confidence(up, out)
    fig_warning(up, out)
    fig_selection(up, out)


if __name__ == "__main__":
    main()
