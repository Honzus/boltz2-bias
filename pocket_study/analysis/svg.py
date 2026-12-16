"""Shared helpers for the hand-written SVG figures (``make_figures.py`` and ``make_grid_figures.py``).

Provides the colour palette, XML escaping, the common SVG header, and ``save_svg_and_png``,
which writes ``<name>.svg`` and converts it to ``<name>.png`` with the external ``rsvg-convert``
tool (240 dpi, white background). If ``rsvg-convert`` is not installed the PNG is skipped with a
warning and only the SVG is written.

Inputs: none (pure helpers). Outputs: files written under the ``out_dir`` passed by the caller.
"""

from __future__ import annotations

import html
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Colour-blind-safe palette (hex colours) shared by all figures
C_BG = "#FFFFFF"
C_TEXT = "#1E293B"
C_SUB = "#475569"
C_GRID = "#E2E8F0"
C_AXIS = "#94A3B8"
C_TEAL = "#0F766E"
C_BLUE = "#2563EB"
C_ORANGE = "#D97706"
C_RED = "#DC2626"
C_SLATE = "#64748B"
C_PURPLE = "#7C3AED"
C_LIGHT_TEAL = "#CCFBF1"
C_LIGHT_RED = "#FEE2E2"
C_LIGHT_SLATE = "#F1F5F9"

FONT = "DejaVu Sans, Arial, Helvetica, sans-serif"


def esc(text: str) -> str:
    """Escape text for safe inclusion in SVG/XML."""
    return html.escape(str(text))


def svg_header(w: int, h: int) -> str:
    """Opening <svg> tag plus a white background rectangle of size w x h."""
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" style="background:{C_BG}; font-family:{FONT};">\n'
        f'<rect width="{w}" height="{h}" fill="{C_BG}"/>\n'
    )


def _display(path: Path) -> Path:
    """Path relative to the repo root when possible (for log messages), else absolute."""
    try:
        return path.relative_to(ROOT)
    except ValueError:
        return path


def save_svg_and_png(name: str, svg_body: str, out_dir: Path, dpi: int = 240) -> None:
    """Write ``out_dir/name.svg`` and render ``out_dir/name.png`` with rsvg-convert."""
    out_dir.mkdir(parents=True, exist_ok=True)
    svg_path = out_dir / f"{name}.svg"
    png_path = out_dir / f"{name}.png"
    svg_path.write_text(svg_body, encoding="utf-8")
    if shutil.which("rsvg-convert") is None:
        print(f"WARNING: rsvg-convert not found; wrote {_display(svg_path)} but skipped the PNG "
              f"(install librsvg to get {png_path.name}).", file=sys.stderr)
        return
    subprocess.run(
        ["rsvg-convert", "-d", str(dpi), "-p", str(dpi), "-b", "white", str(svg_path), "-o", str(png_path)],
        check=True,
    )
    print(f"Wrote {_display(svg_path)} and {_display(png_path)}")
