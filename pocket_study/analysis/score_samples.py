"""Score every predicted structure of one arm against the three experimental (crystal) structures.

An "arm" is one Boltz run: 15 proteins x 3 inputs (apo, ligand A, ligand B) x 5 samples
= 225 predicted structures (see analysis/arms.py). For each prediction this script:
  1. keeps only the C-alpha atom of each residue (one point per residue);
  2. superposes the prediction onto the ligand-A crystal using the "core" residues, so that
     overall position and orientation are removed;
  3. measures the root-mean-square distance (RMSD, angstrom) over the "pocket" residues
     to each of the three crystals. The distance to the crystal of the input's own state
     is ``own_pocket_rmsd``; ``wrong_pocket`` is 1 when it exceeds the cutoff (default 2.0 A).

Reads: the arm's Boltz output directory (``*_model_<rank>.cif`` and ``confidence_*.json``),
data/cases.csv and data/cases/ (crystal files, core and pocket residue lists).
Writes: one CSV row per prediction, with columns protein, state, rank, confidence_score,
ligand_iptm, own_pocket_rmsd, wrong_pocket, rmsd_to_apo/A/B and nearer_holo.

Run (all 8 arms: ``make score``; one arm, from the repository root)::

    PYTHONPATH=. python -m analysis.score_samples runs/scale15 data/scores/scores_scale15.csv --arm scale15

From Python (for example in a notebook), ``score_arm(run_dir, arm, cases_csv)`` returns the same
rows as a list of dicts without writing a file.
"""
import argparse
import csv
import json
from pathlib import Path

from analysis.crystal_geometry import DEFAULT_DISPLACEMENT, STATES, aligned_pocket, evaluate, load_case, pair_preference, read_ca, rms

ROOT = Path(__file__).resolve().parents[1]


def score_arm(run_dir: Path, arm: str, cases_csv: Path, cutoff: float = DEFAULT_DISPLACEMENT, expected: int = 5,
              allow_unsorted: bool = False) -> list:
    """Score every predicted structure of one arm and return the rows that ``main`` writes to the CSV.

    What it computes: for each of the 15 proteins x 3 inputs x ``expected`` samples, the pocket RMSD
    (angstrom) to each of the three crystals after superposing the prediction on crystal A's core,
    plus the label ``wrong_pocket`` (1 when the RMSD to the input's own crystal exceeds ``cutoff``).

    Inputs: ``run_dir`` is one Boltz output directory (searched for ``*_model_<rank>.cif`` and the
    matching ``confidence_*.json``); ``arm`` is the arm name written into every row; ``cases_csv``
    is data/cases.csv (one protein per row with its three job names); ``expected`` is the number of
    samples each input must have; ``allow_unsorted`` turns the error for a confidence that rises
    with the Boltz rank into a printed warning.

    Output: one dict per prediction, in order of cases.csv, state (apo, A, B) and rank, with the
    columns protein, state, job, arm, rank, model_file, confidence_score, ligand_iptm (empty for
    apo), own_pocket_rmsd, wrong_pocket, rmsd_to_apo, rmsd_to_A, rmsd_to_B and nearer_holo (A, B,
    tie, or empty for apo). Raises ValueError when the run directory is incomplete or inconsistent.
    """
    if expected < 1:
        raise ValueError("expected must be positive")
    run = Path(run_dir).resolve(strict=True)
    with Path(cases_csv).open() as handle:
        cases = list(csv.DictReader(handle))
    jobs = {case[s + "_job"] for case in cases for s in STATES}
    by_job = {job: {} for job in jobs}
    for path in run.rglob("*_model_*.cif"):
        job, _, index = path.stem.rpartition("_model_")
        if job not in jobs:
            continue
        rank = int(index)
        if rank in by_job[job]:
            raise ValueError(f"Duplicate {job} rank {rank}. Supply one output folder per arm.")
        by_job[job][rank] = path
    for job, paths in sorted(by_job.items()):
        if set(paths) != set(range(expected)):
            raise ValueError(f"{job} requires ranks 0 to {expected - 1}, found {sorted(paths)}")

    rows = []
    for case in cases:
        base = ROOT / "data" / "cases" / case["group"]
        definition = load_case(base / (case["case"] + ".json"))
        seq = definition["sequence"]
        mask = evaluate(definition, base)
        if not mask["eligible"]:
            raise ValueError(f"{case['case']}: crystal contrasts do not meet the {mask['min_displacement_A']} Å benchmark cutoff.")
        core, pocket = mask["core_positions"], mask["pocket_positions"]
        needed = set(core) | set(pocket)
        crystals = {s: read_ca(definition["states"][s]["crystal"], base, seq)[0] for s in STATES}
        refs = {s: aligned_pocket(coords, crystals["A"], core, pocket) for s, coords in crystals.items()}
        for state in STATES:
            job = case[state + "_job"]
            previous_confidence = None
            for rank, path in sorted(by_job[job].items()):
                entry = {"path": str(path), "chain": "A", "chain_id_type": "label"}
                coords = read_ca(entry, base, seq)[0]
                if not needed <= set(coords):
                    missing = sorted(needed - set(coords))
                    raise ValueError(f"{path.name} lacks Cα coordinates for mask positions {missing[:5]}...")
                model = aligned_pocket(coords, crystals["A"], core, pocket)
                dist = {s: rms(model, ref) for s, ref in refs.items()}
                confidence = json.loads(path.with_name("confidence_" + path.stem + ".json").read_text())
                if previous_confidence is not None and confidence["confidence_score"] > previous_confidence + 1e-12:
                    message = f"{job}: confidence_score rises from rank {rank - 1} to rank {rank}; Boltz ranks are not confidence-sorted."
                    if allow_unsorted:
                        print("WARNING " + message)
                    else:
                        raise ValueError(message + " Pass --allow-unsorted to proceed.")
                previous_confidence = confidence["confidence_score"]
                preference = pair_preference(dist["A"], dist["B"])
                nearer = {"own": "A", "other": "B", "tie": "tie"}[preference] if state != "apo" else ""
                rows.append(dict(protein=case["gene"], state=state, job=job, arm=arm, rank=rank,
                                 model_file=str(path.relative_to(run)), confidence_score=confidence["confidence_score"],
                                 ligand_iptm=confidence["ligand_iptm"] if state != "apo" else "",
                                 own_pocket_rmsd=round(dist[state], 5), wrong_pocket=int(dist[state] > cutoff),
                                 rmsd_to_apo=round(dist["apo"], 5), rmsd_to_A=round(dist["A"], 5),
                                 rmsd_to_B=round(dist["B"], 5), nearer_holo=nearer))
    return rows


def main():
    """Parse arguments, score all predictions of the arm with ``score_arm``, write the CSV."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="One Boltz output directory for one step scale")
    parser.add_argument("output", type=Path)
    parser.add_argument("--arm", required=True, help="Identifier such as scale15")
    parser.add_argument("--expected", type=int, default=5, help="Number of samples per input")
    parser.add_argument("--cases-csv", type=Path, default=ROOT / "data" / "cases.csv", help="Benchmark case table")
    parser.add_argument("--cutoff", type=float, default=DEFAULT_DISPLACEMENT,
                        help="Pocket error (Å) above which a model is labelled wrong_pocket (default: %(default)s)")
    parser.add_argument("--allow-unsorted", action="store_true",
                        help="Do not fail when confidence_score is not non-increasing in Boltz rank within an input")
    args = parser.parse_args()
    try:
        rows = score_arm(args.run, args.arm, args.cases_csv, cutoff=args.cutoff, expected=args.expected,
                         allow_unsorted=args.allow_unsorted)
    except ValueError as exc:
        parser.error(str(exc))
    with args.output.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    n_proteins = len({row["protein"] for row in rows})
    print(f"Scored {len(rows)} samples from {n_proteins} proteins in {args.arm}.")


if __name__ == "__main__":
    main()
