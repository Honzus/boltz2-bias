"""Annotation check (Stage 1, Phase 4, Part 4 of the plan): do the residues a paper says move get flagged?

For the 12 literature targets (data/ref/literature_targets.csv, folders $IFIT/results/LIT_*) and 4 LIT-PCBA targets
(ESR1, MAPK1, IDH1, PPARG; folders EXP_*, all PDB entries). Default setting: core frame, 5 A union pocket, all-atom.

Per target:
- literature residues (UniProt numbering) from the spec strings of data/ref/curation/annotation_literature.json
  (with the states, the trigger, the known confounds and the paper's contrast). Literature targets: transcribed from the
  moving_residues_unp column of data/ref/literature_targets.csv. LIT-PCBA targets: motifs from the papers listed in
  SOURCES; residue ranges marked [approx] are the usual structural boundaries, not numbers taken from the paper text.
- numbering check: every residue letter named in the spec vs the UniProt sequence (data/ref/annotation_uniprot.fasta,
  rest.uniprot.org, fetched 2026-11-10) and vs the pipeline's consensus resname (per_residue_core_5.csv).
- pipeline flags: moved = excess >= 1.0 A (the go/no-go margin); the pipeline's own `moved` column (0.5 A margin) is
  reported alongside. Disorder: ligand_linked (disorder_5.csv). disorder_switch (observed in >= 1 unit and missing in
  >= 1) is reported but not counted as a flag, because one missing unit is enough to set it.
- recall = literature residues flagged (moved at 1.0 A or ligand-linked) / literature residues in the union pocket.
- confound evidence from units.csv: space groups, pocket mutations (and whether they hit literature residues),
  construct boundaries (n_outside_construct), covalent ligands, excipients; plus two restricted recomputations with
  the unchanged noise.moved_residues and each residue's full floor (fixed_floor = floor_p95): signal pairs limited to
  (i) the same space group and (ii) the same pocket-mutation string. If literature residues move only across
  crystal forms or only between differently mutated constructs, the motion is confounded.

Writes reports/tables/annotation_check.csv (one row per target) and reports/tables/annotation_check_residues.csv
(one row per target x literature residue, and per pipeline-flagged residue the paper does not name).

Run: uv run python scripts/annotation_check.py [--results $IFIT/results]
     (--results defaults to inducedfit.config.PATHS.results, i.e. $IFIT/results when IFIT is set)
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from inducedfit import annotation as an
from inducedfit import noise, rules
from inducedfit.config import PATHS, require

ROOT = PATHS.root
MARGIN = rules.MARGIN
MUT = re.compile(r"[A-Z](\d+)[A-Z]")
MIN_LIT_MOVED = 3  # literature residues moved at 1 A needed before the crystal-form / mutation split is judged

# --------------------------------------------------------------------------------------------- literature residues
# The curated literature facts live in data/ref/curation/annotation_literature.json (provenance in
# data/ref/SOURCES.md), not in this script: per target the literature residues (SPECS), the conformational states
# and the trigger the papers name (STATES, TRIGGER), the confounds earlier reports documented (KNOWN, cited and not
# re-measured here) and whether the paper's contrast can appear in the ensemble at all (CONTRAST). The file's target
# order is the row order of both tables below.
CURATION = ROOT / "data" / "ref" / "curation" / "annotation_literature.json"


def load_curation(path: Path = CURATION) -> dict[str, dict[str, str]]:
    """``{target: {field: text}}`` of the curation file, in its row order."""
    return json.loads(Path(path).read_text())["targets"]


LITERATURE = load_curation()
# Literature targets: transcribed from data/ref/literature_targets.csv (moving_residues_unp); anchors = residues the
# paper names that are not claimed to move (numbering check only).
SPECS: dict[str, str] = {n: d["literature_residues"] for n, d in LITERATURE.items()}
STATES = {n: d["states"] for n, d in LITERATURE.items()}
TRIGGER = {n: d["trigger"] for n, d in LITERATURE.items()}
KNOWN = {n: d["known_confound"] for n, d in LITERATURE.items() if "known_confound" in d}
CONTRAST = {n: d["contrast"] for n, d in LITERATURE.items() if "contrast" in d}
# Run folder and accession per target, from the two *input* tables the runs were launched from, never from
# reports/tables/stage1_verdicts.csv: this script is step 2 of the Stage 1 regeneration order and the verdicts file
# is written by step 4 (scripts/final_verdicts.py), so reading the registry here would be a backwards dependency.
# A literature target (data/ref/literature_targets.csv) ran as LIT_<name>, a LIT-PCBA target
# (data/ref/curation/litpcba_targets.csv) as EXP_<name>.
LITERATURE_CSV = ROOT / "data" / "ref" / "literature_targets.csv"
LITPCBA_CSV = ROOT / "data" / "ref" / "curation" / "litpcba_targets.csv"


def _accessions(path: Path) -> dict[str, str]:
    """``name`` -> ``uniprot`` of one curated input table."""
    return dict(zip(*(pd.read_csv(path, usecols=["name", "uniprot"])[c] for c in ("name", "uniprot"))))


LIT_ACCESSION = _accessions(LITERATURE_CSV)
LITPCBA_ACCESSION = _accessions(LITPCBA_CSV)
FOLDERS = {n: (f"LIT_{n}" if n in LIT_ACCESSION else f"EXP_{n}") for n in LITERATURE}
ACCESSION = {n: (LIT_ACCESSION.get(n) or LITPCBA_ACCESSION[n]) for n in LITERATURE}

SOURCES = {  # LIT-PCBA targets only; literature targets use the DOI in literature_targets.csv
    "ESR1": "10.1038/39645 (Brzozowski 1997); 10.1016/S0092-8674(00)81717-1 (Shiau 1998)",
    "MAPK1": "10.1038/nchembio.1629 (Chaikuad 2014)",
    "IDH1": "10.1016/j.str.2016.12.017 (Xie 2017)",
    "PPARG": "10.1038/25931 (Nolte 1998); 10.1016/j.str.2007.07.014 (Bruning 2007)",
}


def mut_positions(s) -> set[int]:
    return {int(m) for m in MUT.findall(s)} if isinstance(s, str) else set()


def restricted_moved(folder: Path, per: pd.DataFrame, units: pd.DataFrame, pairs: pd.DataFrame,
                     keep: np.ndarray) -> pd.DataFrame:
    """noise.moved_residues on signal pairs limited to ``keep``, with each residue's full floor."""
    rp = np.load(folder / "residue_pair_core_5.npy", mmap_mode="r")
    sub = an.restricted_pairs(pairs, keep)
    res = noise.moved_residues(np.asarray(rp), sub, residues=per["unp_num"].astype(int).tolist(),
                               fixed_floor=per["floor_p95"].to_numpy(float))
    return res[["unp_num", "n_signal", "excess"]]


def run_target(name: str, folder: Path, seqs: dict[str, str], lit_csv: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    per = pd.read_csv(folder / "per_residue_core_5.csv")
    dis = pd.read_csv(folder / "disorder_5.csv")
    units = pd.read_csv(folder / "units.csv")
    pairs = pd.read_csv(folder / "pairs.csv")
    lit = an.parse_spec(SPECS[name])
    uniprot = (lit_csv.set_index("name").at[name, "uniprot"] if name in lit_csv["name"].values
               else ACCESSION[name])
    resnames = dict(zip(per["unp_num"].astype(int), per["resname"]))
    chk = an.check_numbering(lit, seqs[uniprot], resnames, an.mutation_map(units["pocket_mutations"]))
    fl = an.flags(per, dis, margin=MARGIN)
    cmp_ = an.compare(an.moving_residues(lit), fl)
    motifs = an.motif_hits(lit, cmp_["flagged"], cmp_["in_pocket"])

    # ---- confound evidence
    sg = units["space_group"].astype(object).fillna("").to_numpy()
    mut = units["pocket_mutations"].astype(object).fillna("").to_numpy()
    i, j = pairs["i"].to_numpy(int), pairs["j"].to_numpy(int)
    is_sig = (pairs["pair_type"] == "diff_scaffold").to_numpy()
    same_sg, same_mut = sg[i] == sg[j], mut[i] == mut[j]
    r_sg = restricted_moved(folder, per, units, pairs, same_sg).set_index("unp_num")
    r_mut = restricted_moved(folder, per, units, pairs, same_mut).set_index("unp_num")
    lit_set = set(cmp_["in_pocket"])
    moved_all = set(cmp_["flagged_moved"])
    moved_sg = {r for r in lit_set if r_sg.at[r, "excess"] >= MARGIN}
    moved_mut = {r for r in lit_set if r_mut.at[r, "excess"] >= MARGIN}
    pocket_moved = {int(r) for r in fl.loc[fl["moved_margin"], "unp_num"]}
    pocket_moved_sg = {r for r in pocket_moved if r_sg.at[r, "excess"] >= MARGIN}
    pocket_moved_mut = {r for r in pocket_moved if r_mut.at[r, "excess"] >= MARGIN}
    lit_all = set(an.moving_residues(lit))
    mutated_lit: dict[int, int] = {}
    for s in units["pocket_mutations"]:
        for p in mut_positions(s) & lit_all:
            mutated_lit[p] = mutated_lit.get(p, 0) + 1
    outside_construct = {r: int(fl.set_index("unp_num").at[r, "n_outside_construct"]) for r in cmp_["in_pocket"]
                         if fl.set_index("unp_num").at[r, "n_outside_construct"] > 0}
    n_units = len(units)
    top_sg_share = units["space_group"].value_counts(normalize=True).iloc[0]
    frac_mut = float(units["pocket_mutations"].notna().mean())
    frac_cov = float(units["is_covalent"].mean())
    frac_exc = float(units["excipient_in_pocket"].mean())
    frac_sig_same_sg = float(same_sg[is_sig].mean()) if is_sig.any() else float("nan")

    # ---- confounded verdict (rules written out so the table can be audited)
    # strong: >= MIN_LIT_MOVED literature residues moved at 1 A and fewer than half of them still move when the
    #   signal is limited to one space group (crystal form) or to one pocket-mutation set (construct mutations);
    #   a mutation at a literature residue in >= 10% of units; a confound documented in earlier reports.
    # minor: mutations at literature residues in < 10% of units; literature residues outside some constructs.
    strong, minor = [], []
    # judged on the literature residues when >= MIN_LIT_MOVED of them moved, else on all moved pocket residues
    base, base_sg, base_mut, what = ((moved_all, moved_sg, moved_mut, "literature") if len(moved_all) >= MIN_LIT_MOVED
                                     else (pocket_moved, pocket_moved_sg, pocket_moved_mut, "pocket"))
    if len(base) >= MIN_LIT_MOVED and len(base_sg) < len(base) / 2:
        strong.append(f"crystal form ({what} residues moved at 1 A: {len(base)} with all signal pairs, "
                      f"{len(base_sg)} within one space group)")
    if len(base) >= MIN_LIT_MOVED and len(base_mut) < len(base) / 2:
        strong.append(f"construct mutations ({what} residues moved at 1 A: {len(base)} with all pairs, "
                      f"{len(base_mut)} within one mutation set)")
    big = {p: n for p, n in mutated_lit.items() if n >= 0.1 * n_units}
    small = {p: n for p, n in mutated_lit.items() if n < 0.1 * n_units}
    if big:
        strong.append("mutation at literature residue " + ",".join(f"{p} ({n}/{n_units} units)"
                                                                   for p, n in sorted(big.items())))
    if small:
        minor.append("rare mutation at literature residue " + ",".join(f"{p} ({n})" for p, n in sorted(small.items())))
    if outside_construct:
        minor.append(f"construct boundary ({len(outside_construct)} lit residues absent from some constructs, "
                     f"max {max(outside_construct.values())} units)")
    if name in ("ESR1", "PPARG"):  # documented in the PoC / pre-meeting analyses (commits bf20d54, b790736)
        strong.append("known: " + KNOWN[name])
    if strong:
        tags = {"crystal form": "crystal form", "construct mutations": "construct mutations",
                "mutation at literature residue": "mutation at a named residue", "known: ": "known from earlier report"}
        confounded = "yes (" + "; ".join(next(t for k, t in tags.items() if r.startswith(k)) for r in strong) + ")"
    elif not cmp_["flagged"] and not pocket_moved:
        confounded = "not testable (no literature residue flagged)"
    elif minor:
        confounded = "minor"
    else:
        confounded = "no evidence"
    reasons = strong + minor

    note_bits = [f"states: {STATES[name]}", "motifs: " + "; ".join(f"{m} {v}" for m, v in motifs.items())]
    if name in SOURCES:
        note_bits.append("sources: " + SOURCES[name])
    note_bits.append(f"covariates: {n_units} units, {units['space_group'].nunique()} space groups (largest "
                     f"{top_sg_share:.0%}), signal pairs in same space group {frac_sig_same_sg:.0%}, pocket mutations "
                     f"in {frac_mut:.0%} of units, covalent {frac_cov:.0%}, excipient in pocket {frac_exc:.0%}")
    if name in KNOWN and name not in ("ESR1", "PPARG"):
        note_bits.append("caveat: " + KNOWN[name])
    if name in CONTRAST:
        note_bits.append("design: " + CONTRAST[name])
    if reasons:
        note_bits.append("confound evidence: " + "; ".join(reasons))

    row = {
        "target": name, "folder": folder.name, "uniprot": uniprot,
        "literature_residues_unp": an.compress(an.moving_residues(lit)),
        "n_literature": cmp_["n_lit"], "n_pocket": cmp_["n_pocket"],
        "in_pocket": an.compress(cmp_["in_pocket"]), "n_in_pocket": len(cmp_["in_pocket"]),
        "outside_pocket": an.compress(cmp_["outside_pocket"]),
        "flagged_moved": an.compress(cmp_["flagged_moved"]), "flagged_moved_0p5": an.compress(cmp_["flagged_moved_0p5"]),
        "flagged_disorder": an.compress(cmp_["flagged_disorder"]),
        "disorder_switch_lit": an.compress(cmp_["disorder_switch"]),
        "n_flagged": len(cmp_["flagged"]), "recall": cmp_["recall"], "recall_0p5": cmp_["recall_0p5"],
        "extra_flagged": an.compress(cmp_["extra_flagged"]), "n_extra_flagged": len(cmp_["extra_flagged"]),
        "n_flagged_pocket": cmp_["n_flagged_pocket"],
        "flag_rate_other": (cmp_["n_flagged_pocket"] - len(cmp_["flagged"])) / max(cmp_["n_pocket"] - len(cmp_["in_pocket"]), 1),
        "n_moved_1p0_pocket": int(fl["moved_margin"].sum()), "n_ligand_linked_pocket": int(fl["ligand_linked"].sum()),
        "lit_moved_same_sg": len(moved_sg), "lit_moved_same_mutations": len(moved_mut),
        "pocket_moved_same_sg": len(pocket_moved_sg), "pocket_moved_same_mutations": len(pocket_moved_mut),
        "numbering_check": an.numbering_verdict(chk),
        "trigger": TRIGGER[name], "confounded": confounded, "note": " | ".join(note_bits),
    }

    # ---- residue detail
    f = fl.set_index("unp_num")
    pf = per.set_index("unp_num")
    named = {r.unp: r.expected for r in lit if r.expected}
    motif_of: dict[int, str] = {}
    for r in lit:
        if not r.is_anchor:
            motif_of.setdefault(r.unp, r.motif)
    rows = []
    for r in sorted(lit_all | set(cmp_["extra_flagged"])):
        inp = r in f.index
        rows.append({
            "target": name, "unp_num": r, "role": "literature" if r in lit_all else "pipeline_only",
            "motif": motif_of.get(r, ""), "paper_res": named.get(r, ""),
            "unp_res": seqs[uniprot][r - 1] if r <= len(seqs[uniprot]) else "",
            "pipeline_resname": f.at[r, "resname"] if inp else "", "in_pocket": inp,
            "floor_p95": pf.at[r, "floor_p95"] if inp else np.nan,
            "signal_p90": pf.at[r, "signal_p90"] if inp else np.nan,
            "excess": f.at[r, "excess"] if inp else np.nan,
            "moved_1p0": bool(f.at[r, "moved_margin"]) if inp else pd.NA,
            "moved_0p5": bool(f.at[r, "moved_col"]) if inp else pd.NA,
            "excess_same_sg": r_sg.at[r, "excess"] if inp else np.nan,
            "n_signal_same_sg": r_sg.at[r, "n_signal"] if inp else pd.NA,
            "excess_same_mutations": r_mut.at[r, "excess"] if inp else np.nan,
            "frac_missing": f.at[r, "frac_missing"] if inp else np.nan,
            "disorder_switch": bool(f.at[r, "disorder_switch"]) if inp else pd.NA,
            "ligand_linked": bool(f.at[r, "ligand_linked"]) if inp else pd.NA,
            "n_outside_construct": f.at[r, "n_outside_construct"] if inp else pd.NA,
            "n_units_mutated_here": mutated_lit.get(r, 0) if r in lit_all else pd.NA,
        })
    return row, pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", type=Path, default=PATHS.results, help=f"default: {PATHS.results}")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "tables")
    a = ap.parse_args()
    require(a.results, "results")
    seqs = an.read_fasta((ROOT / "data" / "ref" / "annotation_uniprot.fasta").read_text())
    lit_csv = pd.read_csv(ROOT / "data" / "ref" / "literature_targets.csv")
    lit_csv["source"] = lit_csv["doi"]
    rows, details = [], []
    for name, folder in FOLDERS.items():
        row, det = run_target(name, a.results / folder, seqs, lit_csv)
        if name in lit_csv["name"].values:
            row["note"] += " | source: " + lit_csv.set_index("name").at[name, "doi"]
        rows.append(row)
        details.append(det)
        print(f"{name:11s} lit {row['n_literature']:3d} in-pocket {row['n_in_pocket']:3d} flagged {row['n_flagged']:3d}"
              f" recall {row['recall']:.2f} extra {row['n_extra_flagged']:3d} | {row['numbering_check']} |"
              f" {row['confounded']}")
    pd.DataFrame(rows).to_csv(a.out / "annotation_check.csv", index=False)
    pd.concat(details, ignore_index=True).to_csv(a.out / "annotation_check_residues.csv", index=False)


if __name__ == "__main__":
    main()
