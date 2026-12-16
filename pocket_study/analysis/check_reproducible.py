"""Check that generated outputs are byte-identical to the committed checksum manifest.

Covers data/scores/*.csv and everything under results/ except results/provenance/ (a frozen
cluster snapshot), results/supplementary/pdb_raw/ (cached RCSB metadata, an input rather than an
output), results/figures/*.png and the manifest itself. PNG bytes depend on the local
rsvg-convert version, so only the SVG files, which are the deterministic source, are hashed.

    python -m analysis.check_reproducible           recompute and compare; exit 1 on any difference
    python -m analysis.check_reproducible --write   (re)write results/MANIFEST.sha256

The manifest uses `sha256sum` format, so `sha256sum -c results/MANIFEST.sha256` also works
from the repository root. Run after `make all` to confirm the pipeline reproduces the results (`make check-reproducible`).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from analysis.checksums import sha256

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "results/MANIFEST.sha256"
EXCLUDED_DIRS = ("results/provenance/", "results/supplementary/pdb_raw/")
EXCLUDED_SUFFIXES = (".png",)


def tracked_files(manifest: Path) -> list[str]:
    """Repo-relative POSIX paths of every generated output, sorted."""
    paths = [*(ROOT / "data/scores").glob("*.csv"), *(p for p in (ROOT / "results").rglob("*") if p.is_file())]
    rels = {p.relative_to(ROOT).as_posix() for p in paths if "__pycache__" not in p.parts}
    rels = {r for r in rels if not r.startswith(EXCLUDED_DIRS) and not r.endswith(EXCLUDED_SUFFIXES) and (ROOT / r) != manifest.resolve()}
    return sorted(rels)


def read_manifest(manifest: Path) -> dict[str, str]:
    """Parse a ``sha256sum``-format manifest into {relative path: hex digest}."""
    entries = {}
    for line in manifest.read_text().splitlines():
        if line.strip():
            digest, _, name = line.partition("  ")
            entries[name] = digest
    return entries


def main() -> None:
    """Hash every generated file and compare with the manifest (or rewrite it with --write)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--write", action="store_true", help="write the manifest instead of checking it")
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    args = parser.parse_args()
    current = {rel: sha256(ROOT / rel) for rel in tracked_files(args.manifest)}
    if args.write:
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text("".join(f"{d}  {r}\n" for r, d in current.items()))
        print(f"wrote {len(current)} checksums to {args.manifest}")
        return
    if not args.manifest.is_file():
        sys.exit(f"{args.manifest} not found. Run with --write after a verified regeneration to create it.")
    expected = read_manifest(args.manifest)
    changed = sorted(r for r in expected.keys() & current.keys() if expected[r] != current[r])
    missing = sorted(expected.keys() - current.keys())
    extra = sorted(current.keys() - expected.keys())
    for label, names in (("DIFFERS", changed), ("MISSING", missing), ("NOT IN MANIFEST", extra)):
        for name in names:
            print(f"{label}: {name}")
    n_same = len(expected.keys() & current.keys()) - len(changed)
    print(f"{n_same} of {len(expected)} files identical to {args.manifest.name}")
    if changed or missing or extra:
        print("differing files: " + ", ".join(changed + missing + extra))
        sys.exit(1)
    print("all generated files match")


if __name__ == "__main__":
    main()
