"""SHA-256 checksums and the two checksum manifests of this repository. Imported, not run.

A checksum is a fixed-length fingerprint of a file: if one byte changes, the checksum changes.
A manifest is a text file with one line per file, "<checksum>  <path relative to the repository>",
which is the format of the `sha256sum` tool (so `sha256sum -c <manifest>` also works).

    data/MANIFEST.sha256      every input file under data/           (written by sync_inputs.py)
    results/MANIFEST.sha256   every table CSV and figure SVG          (written by check_reproducible.py --write)

PNG figures are not listed: their bytes depend on the local rsvg-convert version, while the SVG
files they are rendered from are deterministic.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

DATA_MANIFEST = "data/MANIFEST.sha256"
RESULTS_MANIFEST = "results/MANIFEST.sha256"


def sha256(path: Path) -> str:
    """SHA-256 of a file, read in 1 MiB chunks."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def input_files(root: Path) -> List[str]:
    """Repo-relative paths of every file under data/ except the manifest itself, sorted."""
    paths = (p for p in (root / "data").rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    return sorted({p.relative_to(root).as_posix() for p in paths} - {DATA_MANIFEST})


def result_files(root: Path) -> List[str]:
    """Repo-relative paths of every generated table CSV and figure SVG, sorted."""
    paths = [*(root / "results/tables").glob("*.csv"), *(root / "results/figures").glob("*.svg")]
    return sorted(p.relative_to(root).as_posix() for p in paths)


def read_manifest(manifest: Path) -> Dict[str, str]:
    """Parse a `sha256sum`-format manifest into {relative path: hex digest}."""
    entries = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, _, name = line.partition("  ")
            entries[name] = digest
    return entries


def write_manifest(manifest: Path, root: Path, rel_paths: Iterable[str]) -> int:
    """Hash the given files and write the manifest; returns the number of files listed."""
    lines = [f"{sha256(root / rel)}  {rel}\n" for rel in sorted(rel_paths)]
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text("".join(lines), encoding="utf-8")
    return len(lines)


def compare_with_manifest(manifest: Path, root: Path, rel_paths: Iterable[str]) -> Tuple[List[str], List[str], List[str]]:
    """Compare files on disk with a manifest.

    Returns three sorted lists of relative paths: files whose content differs from the manifest,
    files listed in the manifest but missing on disk, and files on disk that the manifest does
    not list.
    """
    expected = read_manifest(manifest)
    present = set(rel_paths)
    differs = sorted(rel for rel in expected.keys() & present if sha256(root / rel) != expected[rel])
    missing = sorted(expected.keys() - present)
    unlisted = sorted(present - expected.keys())
    return differs, missing, unlisted
