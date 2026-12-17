"""Deterministically subsample 32-sequence MSAs (query + 31 random homologs) and Boltz YAML inputs.

Why pre-subsampled A3M files instead of ``boltz predict --max_msa_seqs 32``:
Boltz 2.2.1's ``parse_a3m`` truncates sequentially from the top of the A3M file, so passing
``--max_msa_seqs 32`` would keep only the 31 closest orthologs rather than a random subset.
Pre-subsampling into fixed 32-sequence A3M files ensures:
  1. The query sequence (index 0) is always retained.
  2. Exactly 31 unique homologous sequences are drawn uniformly without replacement from
     indices 1..255 using a reproducible NumPy SeedSequence ``[seed, protein_idx]``.
  3. The exact same 32-sequence subset is shared across all three states (apo, A, B) and
     both step scales (1.5 and 1.2) within a given random seed.
  4. Input directories are named ``inputs/`` so Boltz uniformly writes to ``boltz_results_inputs/``.

Vocabulary: an MSA (multiple sequence alignment) lists related protein sequences aligned to the
query protein; Boltz uses it to learn which residues co-vary. A3M is the text format of such a
file (one ``>header`` line then one aligned sequence per entry; lowercase letters are insertions).

Reads: sampling/msa/<protein>.a3m (256 sequences each), sampling/inputs/<job>.yaml,
data/cases.csv, data/cases/.
Writes: sampling/msa32_seed<N>/{msa/,inputs/,msa_manifest.csv} and the seed-0 vs seed-1
overlap table results/msa_grid/msa_subsample_overlap.csv.

Run (not part of ``make all``; the committed sampling/msa32_seed0 and msa32_seed1 were made by it,
and rerunning rewrites them with identical content)::

    PYTHONPATH=. python -m analysis.prepare_msa_subsamples [--seeds 0 1] [--n-seqs 32] [--overlap-out PATH]
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from analysis.checksums import sha256_bytes
from analysis.crystal_geometry import STATES

ROOT = Path(__file__).resolve().parents[1]


def parse_a3m_pairs(path: Path) -> List[Tuple[str, str]]:
    """Parse an A3M file into (header, sequence) pairs, preserving raw sequence lines."""
    pairs: List[Tuple[str, str]] = []
    header = None
    seq_chunks: List[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith(">"):
            if header is not None:
                pairs.append((header, "".join(seq_chunks)))
            header = line
            seq_chunks = []
        else:
            seq_chunks.append(line)
    if header is not None:
        pairs.append((header, "".join(seq_chunks)))
    return pairs


def a3m_aligned_columns(seq: str) -> str:
    """Strip lowercase A3M insertion characters, leaving match/gap columns aligned to the query."""
    return "".join(ch for ch in seq if not ch.islower())


def identity_to_query(query: str, aligned_seq: str) -> float:
    """Fraction of query positions at which ``aligned_seq`` has the same residue (0 to 1)."""
    cols = a3m_aligned_columns(aligned_seq)
    if len(cols) != len(query):
        raise ValueError(f"Aligned column length {len(cols)} != query length {len(query)}")
    matches = sum(1 for q, c in zip(query, cols) if c == q)
    return matches / len(query)


def generate_seed_bundle(seed: int, n_seqs: int = 32, out_root: Optional[Path] = None) -> List[Dict[str, object]]:
    """Generate subsampled A3M files, 45 YAML inputs, and a manifest for one random seed."""
    with (ROOT / "data" / "cases.csv").open() as fh:
        cases_by_gene = {row["gene"]: row for row in csv.DictReader(fh)}
    proteins = sorted(cases_by_gene.keys())
    if len(proteins) != 15:
        raise ValueError(f"Expected 15 proteins in cases.csv, found {len(proteins)}")

    if out_root is None:
        out_root = ROOT / "sampling" / f"msa{n_seqs}_seed{seed}"
    msa_out = out_root / "msa"
    inputs_out = out_root / "inputs"
    msa_out.mkdir(parents=True, exist_ok=True)
    inputs_out.mkdir(parents=True, exist_ok=True)

    manifest_rows: List[Dict[str, object]] = []
    for p_idx, protein in enumerate(proteins):
        case_row = cases_by_gene[protein]
        case_json = json.loads((ROOT / "data" / "cases" / case_row["group"] / f"{case_row['case']}.json").read_text())
        expected_seq = case_json["sequence"]

        src_a3m = ROOT / "sampling" / "msa" / f"{protein}.a3m"
        pairs = parse_a3m_pairs(src_a3m)
        if len(pairs) != 256:
            raise ValueError(f"{src_a3m}: expected 256 sequences, found {len(pairs)}")
        if pairs[0][1] != expected_seq:
            raise ValueError(f"{src_a3m}: query sequence at index 0 does not match {protein}.json")
        stripped_all = [seq.replace("-", "").upper() for _, seq in pairs]
        if len(set(stripped_all)) != 256:
            raise ValueError(f"{src_a3m}: expected 256 unique sequences, found {len(set(stripped_all))}")

        # Seeding with [seed, protein index] makes each protein's draw reproducible and independent of the others.
        rng = np.random.default_rng(np.random.SeedSequence([seed, p_idx]))
        sampled = sorted(int(i) for i in rng.choice(np.arange(1, len(pairs)), size=n_seqs - 1, replace=False))
        chosen = [0] + sampled

        sub_pairs = [pairs[i] for i in chosen]
        sub_stripped = [seq.replace("-", "").upper() for _, seq in sub_pairs]
        if len(set(sub_stripped)) != n_seqs:
            raise ValueError(f"{protein} seed {seed}: subsampled sequences are not all unique")

        a3m_text = "".join(f"{hdr}\n{seq}\n" for hdr, seq in sub_pairs)
        dst_a3m = msa_out / f"{protein}.a3m"
        dst_a3m.write_text(a3m_text, encoding="utf-8")
        digest = sha256_bytes(a3m_text.encode("utf-8"))

        full_identities = [identity_to_query(expected_seq, seq) for _, seq in pairs[1:]]
        sub_identities = [identity_to_query(expected_seq, seq) for _, seq in sub_pairs[1:]]

        rel_msa = f"sampling/msa{n_seqs}_seed{seed}/msa/{protein}.a3m"
        for state in STATES:
            job = case_row[f"{state}_job"]
            src_yaml = ROOT / "sampling" / "inputs" / f"{job}.yaml"
            record = json.loads(src_yaml.read_text(encoding="utf-8"))
            prot_entry = record["sequences"][0]["protein"]
            if prot_entry["sequence"] != expected_seq:
                raise ValueError(f"{src_yaml}: sequence mismatch for {job}")
            prot_entry["msa"] = rel_msa
            dst_yaml = inputs_out / f"{job}.yaml"
            dst_yaml.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

        manifest_rows.append({
            "protein": protein,
            "protein_idx": p_idx,
            "rng_seed": seed,
            "sequence_count": n_seqs,
            "source_sequence_count": len(pairs),
            "mean_homolog_identity_full255": round(float(np.mean(full_identities)), 5),
            "mean_homolog_identity_sub31": round(float(np.mean(sub_identities)), 5),
            "selected_0based_indices": ";".join(str(i) for i in chosen),
            "sha256": digest,
        })

    manifest_path = out_root / "msa_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(manifest_rows[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_rows)
    out_label = out_root.relative_to(ROOT) if out_root.is_relative_to(ROOT) else out_root
    print(f"Generated {len(manifest_rows)} MSAs and {len(manifest_rows) * 3} YAML inputs in {out_label}")
    return manifest_rows


def write_overlap_table(
    rows_a: Sequence[Dict[str, object]],
    rows_b: Sequence[Dict[str, object]],
    out_path: Path,
) -> None:
    """Summarize homolog index overlap between two independent MSA subsampling seeds."""
    by_prot_b = {str(r["protein"]): r for r in rows_b}
    out_rows = []
    for ra in rows_a:
        prot = str(ra["protein"])
        rb = by_prot_b[prot]
        idx_a = {int(x) for x in str(ra["selected_0based_indices"]).split(";")} - {0}
        idx_b = {int(x) for x in str(rb["selected_0based_indices"]).split(";")} - {0}
        inter = sorted(idx_a & idx_b)
        union = idx_a | idx_b
        out_rows.append({
            "protein": prot,
            "seed_a": ra["rng_seed"],
            "seed_b": rb["rng_seed"],
            "n_homologs_each": len(idx_a),
            "shared_homologs": len(inter),
            "shared_total_incl_query": len(inter) + 1,
            "homolog_jaccard": round(len(inter) / len(union), 4),
            "expected_random_overlap": round((len(idx_a) * len(idx_b)) / 255.0, 3),
            "mean_id_seed_a": ra["mean_homolog_identity_sub31"],
            "mean_id_seed_b": rb["mean_homolog_identity_sub31"],
        })
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)
    mean_ov = float(np.mean([r["shared_homologs"] for r in out_rows]))
    out_label = out_path.relative_to(ROOT) if out_path.is_relative_to(ROOT) else out_path
    print(f"Wrote {out_label} (mean homolog overlap={mean_ov:.2f}/31 vs expected 3.77/31)")


def main(argv: Sequence[str] | None = None) -> None:
    """Generate the subsampled MSA bundle for each seed, then the overlap table if seeds 0 and 1 are both present."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1], help="Random seeds to generate (default: 0 1)")
    parser.add_argument("--n-seqs", type=int, default=32, help="Total sequences per MSA including query (default: 32)")
    parser.add_argument(
        "--overlap-out",
        type=Path,
        default=ROOT / "results" / "msa_grid" / "msa_subsample_overlap.csv",
        help="Path for seed-0 vs seed-1 homolog overlap summary CSV",
    )
    args = parser.parse_args(argv)
    if args.n_seqs < 2 or args.n_seqs > 256:
        parser.error("--n-seqs must be between 2 and 256")

    manifests = {seed: generate_seed_bundle(seed=seed, n_seqs=args.n_seqs) for seed in args.seeds}
    if 0 in manifests and 1 in manifests:
        write_overlap_table(manifests[0], manifests[1], args.overlap_out)


if __name__ == "__main__":
    main()
