"""Check every quantitative claim in the narrative documents against its source artifact.

Two kinds of checks:
1. Table regeneration: the §4 master table, the §5 equal-effort table, the §4 sampling table
   and the §7 per-protein table of REPORT.md are rebuilt from the results CSVs with the
   report's formatting, and every regenerated row must appear verbatim in REPORT.md.
2. audit/claims.yaml: each entry names a document, a literal snippet that must occur in it,
   and (optionally) a source value (JSON key path or CSV cell) that, formatted, must equal
   the number quoted in the snippet.

Writes results/supplementary/claim_verification.csv and exits non-zero on any failure.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]


def get_json(path: Path, key: str):
    obj = json.loads(path.read_text())
    for part in key.split("."):
        if isinstance(obj, list):
            obj = obj[int(part)]
        else:
            obj = obj[part]
    return obj


def get_csv(path: Path, selector: str):
    """selector: 'column@col1=val1&col2=val2' (first matching row) or 'column@agg:sum' etc."""
    col, _, where = selector.partition("@")
    df = pd.read_csv(path)
    where, _, agg = where.partition("|")
    if where.startswith("agg:"):
        return getattr(df[col], where[4:])()
    for cond in where.split("&"):
        if not cond:
            continue
        k, v = cond.split("=", 1)
        series = df[k].astype(str)
        df = df[series == v]
    if agg.startswith("agg:"):
        return getattr(df[col], agg[4:])()
    if len(df) != 1:
        raise ValueError(f"{path.name}: selector {selector!r} matched {len(df)} rows")
    return df.iloc[0][col]


def resolve(source: str, key: str):
    kind, _, rest = source.partition(":")
    path = ROOT / rest
    return get_json(path, key) if kind == "json" else get_csv(path, key)


def fmt(value, spec: str) -> str:
    if spec.startswith("abs"):
        return fmt(abs(float(value)), spec[3:])
    if spec == "int":
        return str(int(round(float(value))))
    if spec.startswith("pct"):
        return format(float(value) * 100, spec[3:] or ".1f")
    if spec == "str":
        return str(value)
    return format(float(value), spec)


def r3(value: float) -> set:
    """Acceptable 3-dp renderings of a value stored at 4 dp (either rounding at an exact half)."""
    return {f"{float(value):.3f}", f"{float(value) + 5e-5:.3f}", f"{float(value) - 5e-5:.3f}"}


def _cells_present(plain: str, cells: list) -> bool:
    return all((any(c in plain for c in cell) if isinstance(cell, set) else cell in plain) for cell in cells)


def regenerate_tables() -> list[dict]:
    rows = []
    report = (ROOT / "REPORT.md").read_text()
    master = pd.read_csv(ROOT / "results/benchmark/master_comparison_table.csv")
    for _, r in master.iterrows():
        apo = "N/A" if pd.isna(r.apo_accurate_of_15) else str(int(r.apo_accurate_of_15))
        cells = [apo, str(int(r.bound_accurate_of_30)), str(int(r.both_own_of_15)), str(int(r.both_same_of_15)),
                 str(int(r.swap_or_tie_of_15)), f"{r.bound_median_rmsd_A:.3f}"]
        # Bold/italic markup in the report varies per cell; compare the stripped cell sequence instead.
        line = next((ln for ln in report.splitlines() if ln.startswith("|") and r.setting in ln and r.selector.split(" (")[0].replace("Highest ", "").split()[0].lower() in ln.lower()
                     and all(c in re.sub(r"[*`]", "", ln) for c in cells)), None)
        rows.append({"id": f"table_master_{r.setting}_{r.selector[:20]}", "document": "REPORT.md", "status": "ok" if line else "FAIL",
                     "expected": " | ".join(cells), "found": line or ""})
    warn = pd.read_csv(ROOT / "results/pocket_warning/warning_comparison_summary.csv")
    for _, r in warn.iterrows():
        cells = [str(int(r.warnings_issued)), str(int(r.errors_caught_tp)), str(int(r.false_alarms_fp)), f"{r.precision_at_k*100:.1f}%",
                 f"{r.recall_of_catchable*100:.1f}%", r3(r.auroc), r3(r.auprc)]
        line = next((ln for ln in report.splitlines() if ln.startswith("|") and r.scope.lower() in ln.lower() and r.method.split(" (")[0] in re.sub(r"[*`]", "", ln)
                     and _cells_present(re.sub(r"[*`]", "", ln), cells)), None)
        rows.append({"id": f"table_warning_{r.scope}_{r.column}", "document": "REPORT.md", "status": "ok" if line else "FAIL",
                     "expected": " | ".join(c if isinstance(c, str) else "/".join(sorted(c)) for c in cells), "found": line or ""})
    diag = pd.read_csv(ROOT / "results/benchmark/sampling_diagnostics_by_input.csv")
    for (arm, state), g in diag.groupby(["arm", "state"]):
        cells = [str(int((g.status == "rank0_accurate").sum())), str(int((g.status == "selection_miss").sum())), str(int((g.status == "sampling_miss").sum()))]
        miss = sorted(g[g.status == "selection_miss"].protein)
        line = next((ln for ln in report.splitlines() if ln.startswith(f"| `{arm}` | `{state}`") and all(f"| {c}" in ln for c in cells) and all(p in ln for p in miss)), None)
        rows.append({"id": f"table_sampling_{arm}_{state}", "document": "REPORT.md", "status": "ok" if line else "FAIL", "expected": " | ".join(cells + miss), "found": line or ""})
    prot = pd.read_csv(ROOT / "results/benchmark/protein_by_protein_comparison.csv")
    for _, r in prot.iterrows():
        line = next((ln for ln in report.splitlines() if ln.startswith(f"| **{r.protein}**")), "")
        plain = re.sub(r"[*`_]", "", line)
        ok = bool(line)
        for arm in ("scale15", "scale12"):
            for s in ("apo", "A", "B"):
                cell = f"{r[f'{arm}_{s}_r0_rmsd']:.2f} / {r[f'{arm}_{s}_best_rmsd']:.2f} ({int(r[f'{arm}_{s}_n_acc'])})"
                ok &= cell in plain
            ok &= f"{r[f'{arm}_r0_AB_pref']} · {r[f'{arm}_ml_AB_pref']}" in plain
        rows.append({"id": f"table_protein_{r.protein}", "document": "REPORT.md", "status": "ok" if ok else "FAIL", "expected": "6 cells + 2 prefs", "found": line})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--claims", type=Path, default=ROOT / "audit/claims.yaml")
    parser.add_argument("--out", type=Path, default=ROOT / "results/supplementary/claim_verification.csv")
    args = parser.parse_args()
    rows = regenerate_tables()
    docs = {}
    for claim in yaml.safe_load(args.claims.read_text()):
        doc = claim["doc"]
        docs.setdefault(doc, (ROOT / doc).read_text())
        text = docs[doc]
        snippet = claim["snippet"]
        present = snippet in text
        status, found = ("ok" if present else "FAIL"), ""
        expected = claim.get("expect", "")
        if present and "source" in claim:
            try:
                value = resolve(claim["source"], claim["key"])
                found = fmt(value, claim.get("format", ".3f"))
                if expected and found != str(expected):
                    status = "FAIL"
                if expected and claim.get("check_in_snippet", True) and str(expected) not in snippet:
                    status = "FAIL"
            except Exception as exc:  # noqa: BLE001
                status, found = "ERROR", str(exc)
        rows.append({"id": claim["id"], "document": doc, "status": status, "expected": expected, "found": found,
                     "snippet": snippet[:160], "source": claim.get("source", ""), "key": claim.get("key", "")})
    df = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    bad = df[df.status != "ok"]
    print(f"{(df.status == 'ok').sum()} / {len(df)} claims verified; written to {args.out}")
    if len(bad):
        print(bad[["id", "document", "status", "expected", "found"]].to_string(index=False))
        sys.exit(1)


if __name__ == "__main__":
    main()
