"""Where everything lives: the one place that resolves filesystem paths, so no script hardcodes a machine again.

Resolution
----------
:class:`Paths` names every folder and binary the pipeline reads or writes; :meth:`Paths.from_env` resolves them
from four environment variables, so the same script runs on the cluster that produced the data and on a laptop
that only has the checkout:

* ``IFIT`` -- root of the large, uncommitted data tree. Set: every data folder is a child of it (``raw`` mmCIF
  cache, ``results`` Stage 1 run folders, ``logs``, ``stage2``, ``hf_stage1`` staging, ``stage3`` predictions).
  Unset: each falls back inside the repo (``data/raw``, ``results``, ``logs``, ``data/stage2``, ``data/hf``,
  ``data/stage3``), so a teammate without the cluster works out of a checkout alone and fills those folders
  from the Hugging Face dataset.
* ``FLEXPERT`` -- clone of the official Flexpert v1 repository (Stage 2 predictions); ``None`` when unset.
* ``PHMMER``, ``MMSEQS`` -- the leakage-check binaries; each falls back to the environment's own ``PATH``
  (:func:`shutil.which`) and is ``None`` when it is neither named nor on it.

Two fields ignore ``IFIT``: ``root`` is the repo (the directory holding ``pyproject.toml``) and ``benchmark`` is
always ``root/data/benchmark``, because the benchmark definition is small, committed and not cluster data. The
six ``stage2/*`` folders always hang off the resolved ``stage2``.

Use in scripts
--------------
:data:`PATHS` is the module-level resolution. Every Stage 1 and Stage 2 script uses it directly, as the default of
its own flag::

    ap.add_argument("--results", type=Path, default=PATHS.results, help=f"default: {PATHS.results}")
    args = ap.parse_args()
    config.require(args.results, "results")            # one actionable message before anything is read

:func:`require` is the guard every script owes its inputs: it reports the missing path and the flag that moves it,
instead of a traceback from a reader further down. :func:`sha256` is the digest of the frozen-file checks (1 MiB
chunks, hex).

:func:`add_path_args` and :func:`paths_from_args` are the same thing for a script that needs several paths at once
and wants to pass them around as one object. No script uses them yet; they are there for Stage 3::

    config.add_path_args(ap, "results", "labels")      # --results and --labels, each shown with its PATHS default
    paths = config.paths_from_args(ap.parse_args())     # a flag left out keeps `base`'s value, PATHS by default
    labels = config.require(paths.labels / "stage2_labels_L0.csv", "labels")
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from pathlib import Path

# Data folders: field name -> child of $IFIT, and the repo-relative fallback used when IFIT is unset.
IFIT_CHILD = {"raw": "raw", "results": "results", "logs": "logs", "stage2": "stage2", "hf": "hf_stage1",
              "stage3": "stage3"}
REPO_FALLBACK = {"raw": "data/raw", "results": "results", "logs": "logs", "stage2": "data/stage2", "hf": "data/hf",
                 "stage3": "data/stage3"}
# The stage2/* folders, always children of the resolved `stage2`.
STAGE2_CHILD = {"labels": "labels", "inputs": "inputs", "inputs_units": "inputs_units", "flexpert_out": "flexpert",
                "baselines": "baselines", "leakage": "leakage"}
# Committed, small, never cluster data.
BENCHMARK = "data/benchmark"


def repo_root(start: str | Path | None = None) -> Path:
    """The repo root: the nearest folder at or above `start` (this file by default) that holds ``pyproject.toml``.

    Falls back to the parent of ``src/`` when no ancestor has one (an installed wheel), so importing never fails.
    """
    here = Path(__file__ if start is None else start).resolve()
    for folder in ((here, *here.parents) if here.is_dir() else here.parents):
        if (folder / "pyproject.toml").is_file():
            return folder
    return Path(__file__).resolve().parents[2]


def _env_path(env: Mapping[str, str], name: str) -> Path | None:
    value = env.get(name)
    return Path(value) if value else None


def _which(env: Mapping[str, str], name: str) -> Path | None:
    """`name` on the environment's own ``PATH`` (an explicit mapping without one finds nothing, which keeps
    resolution reproducible in tests)."""
    found = shutil.which(name, path=env.get("PATH", ""))
    return Path(found) if found else None


def _flag(name: str) -> str:
    """Command-line flag of a :class:`Paths` field: ``inputs_units`` -> ``--inputs-units``."""
    return "--" + name.replace("_", "-")


@dataclass(frozen=True)
class Paths:
    """Every folder and binary the pipeline needs; the module docstring states how each one is resolved.

    The folders are not created and not checked for existence: pass a needed one through :func:`require` at the
    point of use, which reports the missing path and the flag that moves it.
    """

    root: Path
    ifit: Path
    raw: Path
    results: Path
    logs: Path
    stage2: Path
    labels: Path
    inputs: Path
    inputs_units: Path
    flexpert_out: Path
    baselines: Path
    leakage: Path
    hf: Path
    stage3: Path
    benchmark: Path
    flexpert_repo: Path | None = None
    phmmer: Path | None = None
    mmseqs: Path | None = None

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Paths:
        """Resolve from `env` (``os.environ`` when None), which is read as the whole environment."""
        env = os.environ if env is None else env
        root = repo_root()
        ifit = _env_path(env, "IFIT")
        data = {name: ifit / child if ifit else root / REPO_FALLBACK[name] for name, child in IFIT_CHILD.items()}
        stage2 = data["stage2"]
        return cls(root=root, ifit=ifit or root, **data,
                   **{name: stage2 / child for name, child in STAGE2_CHILD.items()},
                   benchmark=root / BENCHMARK,
                   flexpert_repo=_env_path(env, "FLEXPERT"),
                   phmmer=_env_path(env, "PHMMER") or _which(env, "phmmer"),
                   mmseqs=_env_path(env, "MMSEQS") or _which(env, "mmseqs"))


FIELDS = tuple(f.name for f in fields(Paths))
PATHS = Paths.from_env()


def add_path_args(parser: argparse.ArgumentParser, *names: str) -> argparse.ArgumentParser:
    """Add ``--<field>`` for each named :class:`Paths` field, defaulting to :data:`PATHS`, and return `parser`.

    The flag is the field name with underscores turned into dashes (:func:`_flag`), which is also how
    :func:`paths_from_args` reads it back. Nothing cascades: ``--stage2`` does not move ``--labels``, so a run
    that reads two trees names both flags.

    Each flag's own ``default`` is ``None`` and the resolution happens in :func:`paths_from_args`, so a flag the
    command line leaves out takes its value from that call's `base` rather than overriding it with :data:`PATHS`.
    Read the resolved paths off the :class:`Paths` it returns, not off the ``Namespace``; the help text still
    names the :data:`PATHS` value a bare run would get.
    """
    for name in names:
        if name not in FIELDS:
            raise ValueError(f"not a Paths field: {name!r}")
        default = getattr(PATHS, name)
        parser.add_argument(_flag(name), type=Path, default=None, help=f"default: {default}")
    return parser


def paths_from_args(args: argparse.Namespace, base: Paths | None = None) -> Paths:
    """`base` (:data:`PATHS` by default) with every :class:`Paths` field that `args` sets replaced by its value.

    Fields the parser does not carry, or carries as None (a flag :func:`add_path_args` added and the command line
    left out), keep the value they have in `base`.
    """
    given = {name: Path(getattr(args, name)) for name in FIELDS if getattr(args, name, None) is not None}
    return replace(PATHS if base is None else base, **given)


def sha256(path: Path) -> str:
    """Hex SHA-256 of the file's bytes, read in 1 MiB chunks (the digest of every frozen-file check)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def require(path: Path, what: str) -> Path:
    """`path` itself when it exists, otherwise exit with what is missing and how to point the script at it.

    `what` is the name of the flag that moves the path -- usually the :class:`Paths` field it came from, so that
    the message names a flag the caller really has (``require(args.results, "results")`` -> ``... set IFIT or pass
    --results``). Where a script's flag is spelled differently from the field, pass the flag's name.
    """
    if not Path(path).exists():
        raise SystemExit(f"{what} not found: {path}; set IFIT or pass {_flag(what)}")
    return path
