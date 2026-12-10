"""Shared helpers for the hand-written SVG figures in figures.py. Imported, not run.

SVG is a text format for vector graphics: a figure is a list of tags such as <rect>, <line> and
<text>, which figures.py writes as Python strings. This module provides the colour palette,
text escaping, the common SVG header, and `save_fig`, which writes `<name>.svg` and converts it
to `<name>.png` with the external tool `rsvg-convert` (240 dpi, white background).

If `rsvg-convert` is not installed, only the SVG is written and one line says how to get the
PNG copies. The tool is part of the package librsvg.

Reads   nothing.
Writes  the SVG and PNG files, into the directory passed by the caller.
"""

from __future__ import annotations

import functools
import html
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional, Tuple

# Colour-blind-safe palette (hex colours) shared by all figures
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
    """Escape text (&, <, >, quotes) so it can be placed inside SVG/XML."""
    return html.escape(str(text))


def svg_open(w: int, h: int) -> str:
    """Opening <svg> tag plus a white background rectangle of size w x h pixels."""
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" style="background:{C_BG}; font-family:{FONT};">\n'
        f'<rect width="{w}" height="{h}" fill="{C_BG}"/>\n'
    )


@functools.lru_cache(maxsize=None)  # look once per run, so the message below is printed only once
def find_rsvg_convert() -> Optional[str]:
    """Full path of the `rsvg-convert` program, or None (with one explanatory line) if it is not installed."""
    tool = shutil.which("rsvg-convert")
    if tool is None:
        print(
            "NOTE: rsvg-convert not found, so the PNG copies of the figures are skipped (the SVG files are "
            "still written). To get PNGs install the package librsvg, e.g. `conda install -c conda-forge librsvg`, "
            "`sudo apt install librsvg2-bin` or `brew install librsvg`.",
            file=sys.stderr,
        )
    return tool


def save_fig(out_dir: Path, name: str, svg_body: str, dpi: int = 240) -> Tuple[Path, Optional[Path]]:
    """Write `out_dir/name.svg` and render `out_dir/name.png` from it with rsvg-convert.

    Returns (svg path, png path). The png path is None if rsvg-convert is not installed.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    svg_path = out_dir / f"{name}.svg"
    png_path = out_dir / f"{name}.png"
    svg_path.write_text(svg_body, encoding="utf-8")
    tool = find_rsvg_convert()
    if tool is None:
        return svg_path, None
    subprocess.run(
        [tool, "-d", str(dpi), "-p", str(dpi), "-b", "white", str(svg_path), "-o", str(png_path)],
        check=True,
    )
    return svg_path, png_path
