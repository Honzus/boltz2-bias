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
from typing import Dict, Iterable, List, Optional, Tuple

DATA_MANIFEST = "data/MANIFEST.sha256"
RESULTS_MANIFEST = "results/MANIFEST.sha256"

# Files are hashed in pieces of this size (1 MiB), so a large file never has to fit in memory.
CHUNK_BYTES = 1 << 20


def sha256(path: Path) -> str:
    """SHA-256 of a file, read in 1 MiB chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def input_files(root: Path) -> List[str]:
    """Repo-relative paths of every file under data/ except the manifest itself, sorted."""
    paths = (p for p in (root / "data").rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    return sorted({p.relative_to(root).as_posix() for p in paths} - {DATA_MANIFEST})


def result_files(root: Path, results_dir: Optional[Path] = None) -> List[str]:
    """Names of every generated table CSV and figure SVG, sorted, in the form "results/tables/<file>".

    By default the files of root/results are listed. Pass `results_dir` to list another directory
    with the same layout (tables/ and figures/), for example the --out-dir of run_all. The names
    still start with "results/", so that they can be compared with results/MANIFEST.sha256.
    """
    base = results_dir if results_dir is not None else root / "results"
    paths = [*(base / "tables").glob("*.csv"), *(base / "figures").glob("*.svg")]
    return sorted(f"results/{p.relative_to(base).as_posix()}" for p in paths)


def file_on_disk(root: Path, rel: str, results_dir: Optional[Path] = None) -> Path:
    """Where the file that a manifest calls `rel` is stored.

    Normally root/rel. If `results_dir` is given, "results/<rest>" is looked up as results_dir/<rest>.
    """
    if results_dir is not None and rel.startswith("results/"):
        return results_dir / rel[len("results/"):]
    return root / rel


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


def compare_with_manifest(
    manifest: Path, root: Path, rel_paths: Iterable[str], results_dir: Optional[Path] = None
) -> Tuple[List[str], List[str], List[str]]:
    """Compare files on disk with a manifest.

    Returns three sorted lists of relative paths: files whose content differs from the manifest,
    files listed in the manifest but missing on disk, and files on disk that the manifest does
    not list. `results_dir` is explained in `file_on_disk`.
    """
    expected = read_manifest(manifest)
    present = set(rel_paths)
    differs = sorted(
        rel for rel in expected.keys() & present if sha256(file_on_disk(root, rel, results_dir)) != expected[rel]
    )
    missing = sorted(expected.keys() - present)
    unlisted = sorted(present - expected.keys())
    return differs, missing, unlisted
