"""(i) Pairwise global sequence identity between the 15 benchmark constructs.

Section i of ``make supplementary``. Reads data/cases/moving/*.json. Writes i_pairwise_sequence_identity.csv to results/supplementary/.
Run one section alone: ``PYTHONPATH=. python -m analysis.supplementary.run_all --only i``.
"""
from __future__ import annotations

from itertools import combinations
from typing import Dict

import pandas as pd
from Bio import Align
from Bio.Align import substitution_matrices

from .common import PROTEINS, load_case_json, r4, write_csv


def run(out_dir) -> Dict:
    """Section i. Global pairwise alignment (BLOSUM62, gap open -10, extend -0.5) of every pair of the 15 proteins; reports
    identity three ways. Writes i_pairwise_sequence_identity.csv to ``out_dir``; returns summary statistics.
    """
    seqs = {p: load_case_json(p)["sequence"] for p in PROTEINS}
    aligner = Align.PairwiseAligner()
    aligner.mode = "global"
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -10.0
    aligner.extend_gap_score = -0.5
    rows = []
    for a, b in combinations(PROTEINS, 2):
        aln = aligner.align(seqs[a], seqs[b])[0]
        matches = sum(1 for x, y in zip(aln[0], aln[1]) if x == y and x != "-")
        aligned_cols = sum(1 for x, y in zip(aln[0], aln[1]) if x != "-" and y != "-")
        rows.append({"protein_a": a, "protein_b": b, "len_a": len(seqs[a]), "len_b": len(seqs[b]), "matches": matches,
                     "aligned_columns": aligned_cols, "alignment_length": len(aln[0]),
                     "identity_over_alignment_length": r4(matches / len(aln[0])),
                     "identity_over_aligned_columns": r4(matches / aligned_cols),
                     "identity_over_shorter_sequence": r4(matches / min(len(seqs[a]), len(seqs[b])))})
    df = pd.DataFrame(rows)
    write_csv(df, out_dir, "i_pairwise_sequence_identity.csv")
    top = df.sort_values("identity_over_aligned_columns", ascending=False).head(5)
    return {"method": "Biopython PairwiseAligner, global, BLOSUM62, gap open -10 / extend -0.5",
            "max_identity_over_alignment_length": {"value": r4(df.identity_over_alignment_length.max()),
                                                   "pair": df.loc[df.identity_over_alignment_length.idxmax(), ["protein_a", "protein_b"]].tolist()},
            "max_identity_over_aligned_columns": {"value": r4(df.identity_over_aligned_columns.max()),
                                                  "pair": df.loc[df.identity_over_aligned_columns.idxmax(), ["protein_a", "protein_b"]].tolist()},
            "max_identity_over_shorter_sequence": {"value": r4(df.identity_over_shorter_sequence.max()),
                                                   "pair": df.loc[df.identity_over_shorter_sequence.idxmax(), ["protein_a", "protein_b"]].tolist()},
            "top5_pairs_by_aligned_columns": top[["protein_a", "protein_b", "identity_over_aligned_columns", "identity_over_alignment_length"]].to_dict(orient="records")}
