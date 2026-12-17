"""Small helpers shared by the three notebooks (imported, not run).

What is here
------------
* Paths: the notebooks live in notebooks/; the studies they call live in ../pocket_study,
  ../cross_study, ../screen_study, and ../figures. `setup_paths()` puts pocket_study, cross_study,
  and figures on sys.path so that `import analysis...`, `import pocket_warning...`,
  `import combined_study...`, and `import make_figures` work.
* The recompute switch: `RECOMPUTE` is True when the environment variable NB_RECOMPUTE is "1".
  In the fast mode (default) a notebook loads the committed tables under pocket_study/results and
  pocket_study/data and redraws figures from them. In the full mode it recomputes those tables from
  the 1,800 predicted structures into a temporary folder and then checks them against the committed
  ones. Nothing is ever written into pocket_study/ or cross_study/ by a notebook.
* Display helpers: `show(df, caption)` for a table, `show_svg(path)` for a figure.
* `assert_tables_equal(new, committed)`: the check that a recomputed table equals the committed one
  (numbers to 1e-4, text exactly), so a reader sees at once if the repository is not self-consistent.
* `report_item(label)`: prints which table or figure of the paper the cell reproduces.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

NB_DIR = Path(__file__).resolve().parent
REPO = NB_DIR.parent
POCKET = REPO / "pocket_study"
CROSS = REPO / "cross_study"
SCREEN = REPO / "screen_study"
FIGURES = REPO / "figures"

RECOMPUTE: bool = os.environ.get("NB_RECOMPUTE", "0") == "1"


def setup_paths() -> None:
    """Make the studies and figure generator importable from a notebook (idempotent)."""
    for p in (POCKET, CROSS, FIGURES):
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)
    # The pocket study's own scripts run with PYTHONPATH=<pocket_study>; mimic that for subprocesses too.
    os.environ["PYTHONPATH"] = os.pathsep.join([str(POCKET), os.environ.get("PYTHONPATH", "")]).rstrip(os.pathsep)


def scratch_dir(name: str) -> Path:
    """A fresh temporary folder for recomputed outputs (never inside the repository)."""
    return Path(tempfile.mkdtemp(prefix=f"nb_{name}_"))


def mode_banner() -> None:
    """One line that tells the reader which mode this run is in and how to switch."""
    if RECOMPUTE:
        print("Mode: FULL recompute (NB_RECOMPUTE=1). Tables are recomputed from the predicted structures, then "
              "compared with the committed ones. This takes a while.")
    else:
        print("Mode: FAST (NB_RECOMPUTE unset or 0). Tables are loaded from the committed result files; every cell "
              "still shows the code that produced them. Set NB_RECOMPUTE=1 to recompute everything.")


def report_item(label: str, note: str = "") -> None:
    """Say which table or figure of the paper this cell reproduces (e.g. tab:master or fig:grid)."""
    msg = f"Reproduces {label}"
    print(msg + (f" ({note})" if note else "") + ".")


def show(df: pd.DataFrame, caption: str = "", max_rows: int = 60, floatfmt: str = "{:.4g}"):
    """Display a table with an optional caption (works in Jupyter; falls back to print)."""
    try:
        from IPython.display import display, Markdown  # noqa: WPS433
        if caption:
            display(Markdown(f"**{caption}**"))
        with pd.option_context("display.max_rows", max_rows, "display.max_columns", 60, "display.width", 200,
                               "display.float_format", floatfmt.format):
            display(df)
    except ImportError:  # plain Python
        if caption:
            print(caption)
        print(df.to_string(max_rows=max_rows))


def show_svg(path: Path, width: Optional[int] = None):
    """Display an SVG figure file inside the notebook."""
    import re
    from IPython.display import SVG, display  # noqa: WPS433
    svg = Path(path).read_text(encoding="utf-8")
    if width is not None:
        def _resize(m: re.Match) -> str:
            tag = re.sub(r'\s+(?:width|height)="[^"]*"', "", m.group(0))
            return tag.replace("<svg", f'<svg width="{width}"', 1)
        svg = re.sub(r"<svg\b[^>]*>", _resize, svg, count=1)
    display(SVG(data=svg))


def show_png(path: Path, width: Optional[int] = None):
    """Display a PNG image file inside the notebook."""
    from IPython.display import Image, display  # noqa: WPS433
    display(Image(filename=str(path), width=width))


def read_csv(path: Path, **kw) -> pd.DataFrame:
    """pd.read_csv with the path echoed, so a reader always knows which committed file a table came from."""
    print(f"read {Path(path).relative_to(REPO) if str(path).startswith(str(REPO)) else path}")
    return pd.read_csv(path, **kw)


def assert_tables_equal(new: pd.DataFrame, committed: pd.DataFrame, atol: float = 1e-4,
                        key: Optional[Iterable[str]] = None, name: str = "table") -> None:
    """Fail loudly if a recomputed table differs from the committed one.

    Columns must match; rows are compared in order (or after sorting by `key`); numeric columns
    within `atol`, other columns exactly. On success prints one line.
    """
    a, b = new.copy(), committed.copy()
    if key is not None:
        key = list(key)
        a = a.sort_values(key).reset_index(drop=True)
        b = b.sort_values(key).reset_index(drop=True)
    if list(a.columns) != list(b.columns):
        raise AssertionError(f"{name}: columns differ.\n recomputed: {list(a.columns)}\n committed:  {list(b.columns)}")
    if len(a) != len(b):
        raise AssertionError(f"{name}: {len(a)} recomputed rows vs {len(b)} committed rows")
    for col in a.columns:
        sa, sb = a[col], b[col]
        if pd.api.types.is_numeric_dtype(sb) and not pd.api.types.is_numeric_dtype(sa):
            try:
                sa = pd.to_numeric(sa.mask(sa == "", np.nan))
            except (ValueError, TypeError):
                pass
        if pd.api.types.is_numeric_dtype(sa) and not pd.api.types.is_numeric_dtype(sb):
            try:
                sb = pd.to_numeric(sb.mask(sb == "", np.nan))
            except (ValueError, TypeError):
                pass
        if pd.api.types.is_numeric_dtype(sb) and pd.api.types.is_numeric_dtype(sa):
            x, y = sa.to_numpy(dtype=float), sb.to_numpy(dtype=float)
            both_nan = np.isnan(x) & np.isnan(y)
            bad = ~both_nan & ~np.isclose(x, y, atol=atol, rtol=0, equal_nan=False)
            if bad.any():
                i = int(np.flatnonzero(bad)[0])
                raise AssertionError(f"{name}: column {col!r} differs at row {i}: recomputed {x[i]!r} vs committed {y[i]!r}")
        else:
            x = sa.fillna("").astype(str).to_numpy()
            y = sb.fillna("").astype(str).to_numpy()
            if (x != y).any():
                i = int(np.flatnonzero(x != y)[0])
                raise AssertionError(f"{name}: column {col!r} differs at row {i}: recomputed {x[i]!r} vs committed {y[i]!r}")
    print(f"OK: recomputed {name} equals the committed one ({len(a)} rows, {len(a.columns)} columns, tolerance {atol}).")
