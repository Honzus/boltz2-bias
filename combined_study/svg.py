"""Shared helpers for the hand-written SVG figures in figures.py. Imported, not run.

SVG is a text format for vector graphics: a figure is a list of tags such as <rect>, <line> and
<text>, which figures.py writes as Python strings. This module provides the colour palette,
one small function per tag (`text`, `rect`, `line`, `circle`, `polygon`, `polyline`), the common
SVG header, and `save_fig`, which writes `<name>.svg` and converts it to `<name>.png` with the
external tool `rsvg-convert` (240 dpi, white background).

If `rsvg-convert` is not installed, only the SVG is written and one line says how to get the
PNG copies. The tool is part of the package librsvg. A PNG that is already there is then left
as it is; if the SVG it was rendered from has changed, a warning names the outdated PNG.

The SVG files are compared byte by byte with results/MANIFEST.sha256. The tag functions
therefore write every value exactly as it is passed in: 11 becomes "11" and 11.0 becomes
"11.0". Pass a string when the digits matter (for example opacity="0.30"), and use `f1` for a
computed pixel position.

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
from typing import Optional, Tuple, Union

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


# A coordinate, size or style value of a tag. It is written into the SVG exactly as given.
Value = Union[int, float, str]

# The last line of every SVG file.
SVG_CLOSE = "</svg>\n"


def f1(value: float) -> str:
    """Format a computed pixel position with one decimal, e.g. 693.38 -> "693.4"."""
    return f"{value:.1f}"


def text(
    x: Value,
    y: Value,
    content: object,
    size: Value,
    fill: str,
    weight: Optional[int] = None,
    anchor: Optional[str] = None,
    rotate: bool = False,
) -> str:
    """A <text> tag: `content` (escaped here) in font size `size` and colour `fill`, starting at (x, y).

    weight=700 is bold. anchor="middle" centres the text on x and anchor="end" right-aligns it.
    rotate=True turns the text by 90 degrees around (x, y), for the label of a vertical axis.
    """
    anchor_attr = f' text-anchor="{anchor}"' if anchor is not None else ""
    weight_attr = f' font-weight="{weight}"' if weight is not None else ""
    rotate_attr = f' transform="rotate(-90 {x} {y})"' if rotate else ""
    return f'<text x="{x}" y="{y}"{anchor_attr} font-size="{size}"{weight_attr} fill="{fill}"{rotate_attr}>{esc(content)}</text>'


def shape_style(
    fill: str, opacity: Optional[Value], stroke: Optional[str], stroke_width: Optional[Value]
) -> str:
    """The colour attributes shared by <rect>, <circle> and <polygon>: fill, then the optional ones."""
    style = f' fill="{fill}"'
    if opacity is not None:
        style += f' opacity="{opacity}"'
    if stroke is not None:
        style += f' stroke="{stroke}"'
    if stroke_width is not None:
        style += f' stroke-width="{stroke_width}"'
    return style


def rect(
    x: Value,
    y: Value,
    width: Value,
    height: Value,
    fill: str,
    rx: Optional[Value] = None,
    opacity: Optional[Value] = None,
    stroke: Optional[str] = None,
    stroke_width: Optional[Value] = None,
) -> str:
    """A <rect> tag: a rectangle with top-left corner (x, y). `rx` rounds the corners; `stroke` is the outline colour."""
    rx_attr = f' rx="{rx}"' if rx is not None else ""
    return f'<rect x="{x}" y="{y}" width="{width}" height="{height}"{rx_attr}{shape_style(fill, opacity, stroke, stroke_width)}/>'


def line(
    x1: Value,
    y1: Value,
    x2: Value,
    y2: Value,
    stroke: str,
    width: Optional[Value] = None,
    dash: Optional[str] = None,
) -> str:
    """A <line> tag from (x1, y1) to (x2, y2). `dash` such as "5,3" makes it dashed (5 pixels on, 3 off).

    dash="" writes an empty stroke-dasharray attribute, which draws a solid line. Some lines of
    the published figures carry this empty attribute, so it is kept to leave their bytes unchanged.
    """
    width_attr = f' stroke-width="{width}"' if width is not None else ""
    dash_attr = f' stroke-dasharray="{dash}"' if dash is not None else ""
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{stroke}"{width_attr}{dash_attr}/>'


def circle(
    cx: Value,
    cy: Value,
    r: Value,
    fill: str,
    opacity: Optional[Value] = None,
    stroke: Optional[str] = None,
    stroke_width: Optional[Value] = None,
) -> str:
    """A <circle> tag: a filled dot with centre (cx, cy) and radius r."""
    return f'<circle cx="{cx}" cy="{cy}" r="{r}"{shape_style(fill, opacity, stroke, stroke_width)}/>'


def polygon(points: str, fill: str, stroke: Optional[str] = None, stroke_width: Optional[Value] = None) -> str:
    """A <polygon> tag: a filled shape whose corners are given as "x1,y1 x2,y2 ..." (triangles, diamonds)."""
    return f'<polygon points="{points}"{shape_style(fill, None, stroke, stroke_width)}/>'


def polyline(points: str, stroke: str, stroke_width: Value) -> str:
    """A <polyline> tag: an unfilled line through the points "x1,y1 x2,y2 ..." (a curve in a line plot)."""
    return f'<polyline points="{points}" fill="none" stroke="{stroke}" stroke-width="{stroke_width}"/>'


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

    Returns (svg path, png path). The png path is None if rsvg-convert is not installed. In that
    case an existing PNG is kept, and a warning is printed if the SVG text has changed, because
    the PNG (which REPORT.md shows) is then out of date.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    svg_path = out_dir / f"{name}.svg"
    png_path = out_dir / f"{name}.png"
    new_svg = svg_body.encode("utf-8")
    # Compare contents, not file dates: after a git clone the dates say nothing.
    svg_changed = not svg_path.is_file() or svg_path.read_bytes() != new_svg
    svg_path.write_text(svg_body, encoding="utf-8")
    tool = find_rsvg_convert()
    if tool is None:
        if png_path.is_file() and svg_changed:
            print(
                f"WARNING: {png_path.name} is now out of date: {svg_path.name} has changed and the PNG "
                "could not be rendered again without rsvg-convert.",
                file=sys.stderr,
            )
        return svg_path, None
    subprocess.run(
        [tool, "-d", str(dpi), "-p", str(dpi), "-b", "white", str(svg_path), "-o", str(png_path)],
        check=True,
    )
    return svg_path, png_path
