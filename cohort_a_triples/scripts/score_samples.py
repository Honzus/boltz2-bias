"""Measure all 45 inputs from one sampling arm against the three crystal references."""
import argparse
import csv
import json
from pathlib import Path

from triple import DEFAULT_DISPLACEMENT, aligned_pocket, evaluate, load_case, pair_preference, read_ca, rms

ROOT = Path(__file__).resolve().parents[1]
STATES = ("apo", "A", "B")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="One Boltz output directory for one step scale")
    parser.add_argument("output", type=Path)
    parser.add_argument("--arm", required=True, help="Identifier such as scale15")
    parser.add_argument("--expected", type=int, default=5, help="Number of samples per input")
    parser.add_argument("--cases-csv", type=Path, default=ROOT / "cases.csv", help="Benchmark case table")
    parser.add_argument("--cutoff", type=float, default=DEFAULT_DISPLACEMENT,
                        help="Pocket error (Å) above which a model is labelled wrong_pocket (default: %(default)s)")
    parser.add_argument("--allow-unsorted", action="store_true",
                        help="Do not fail when confidence_score is not non-increasing in Boltz rank within an input")
    args = parser.parse_args()
    if args.expected < 1:
        parser.error("--expected must be positive")
    run = args.run.resolve(strict=True)
    with args.cases_csv.open() as handle:
        cases = list(csv.DictReader(handle))
    jobs = {case[s + "_job"] for case in cases for s in STATES}
    by_job = {job: {} for job in jobs}
    for path in run.rglob("*_model_*.cif"):
        job, _, index = path.stem.rpartition("_model_")
        if job not in jobs:
            continue
        rank = int(index)
        if rank in by_job[job]:
            parser.error(f"Duplicate {job} rank {rank}. Supply one output folder per arm.")
        by_job[job][rank] = path
    for job, paths in sorted(by_job.items()):
        if set(paths) != set(range(args.expected)):
            parser.error(f"{job} requires ranks 0 to {args.expected - 1}, found {sorted(paths)}")

    rows = []
    for case in cases:
        base = ROOT / "cases" / case["group"]
        definition = load_case(base / (case["case"] + ".json"))
        seq = definition["sequence"]
        mask = evaluate(definition, base, reference_only=True)
        if not mask["eligible"]:
            parser.error(f"{case['case']}: crystal contrasts do not meet the {mask['min_displacement_A']} Å benchmark cutoff.")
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
                    parser.error(f"{path.name} lacks Cα coordinates for mask positions {missing[:5]}...")
                model = aligned_pocket(coords, crystals["A"], core, pocket)
                dist = {s: rms(model, ref) for s, ref in refs.items()}
                confidence = json.loads(path.with_name("confidence_" + path.stem + ".json").read_text())
                if previous_confidence is not None and confidence["confidence_score"] > previous_confidence + 1e-12:
                    message = f"{job}: confidence_score rises from rank {rank - 1} to rank {rank}; Boltz ranks are not confidence-sorted."
                    if args.allow_unsorted:
                        print("WARNING " + message)
                    else:
                        parser.error(message + " Pass --allow-unsorted to proceed.")
                previous_confidence = confidence["confidence_score"]
                preference = pair_preference(dist["A"], dist["B"])
                nearer = {"own": "A", "other": "B", "tie": "tie"}[preference] if state != "apo" else ""
                rows.append(dict(protein=case["gene"], state=state, job=job, arm=args.arm, rank=rank,
                                 model_file=str(path.relative_to(run)), confidence_score=confidence["confidence_score"],
                                 ligand_iptm=confidence["ligand_iptm"] if state != "apo" else "",
                                 own_pocket_rmsd=round(dist[state], 5), wrong_pocket=int(dist[state] > args.cutoff),
                                 rmsd_to_apo=round(dist["apo"], 5), rmsd_to_A=round(dist["A"], 5),
                                 rmsd_to_B=round(dist["B"], 5), nearer_holo=nearer))
    with args.output.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Scored {len(rows)} samples from {len(cases)} proteins in {args.arm}.")


if __name__ == "__main__":
    main()
