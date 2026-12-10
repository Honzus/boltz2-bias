"""Check numbers quoted in the documents and typed into the code against the tables they come from.

What it does
    README.md, docs/GLOSSARY.md and REPORT.md quote many numbers, and figures.py and
    cross_study_tables.py contain numbers that were typed by hand into figure texts and table
    notes. Nothing in the pipeline stops such a number from drifting away from the table it was
    copied from. This script closes that gap for a list of "claims" (claims.yaml). Each claim names
      doc       a text file: README.md, docs/GLOSSARY.md, REPORT.md, data/cohort_a/SOURCE.md, a
                Python source file, or a written result file (a CSV table or an SVG figure under
                results/) for a number that the code fills into a hand-written note or figure text
      snippet   a piece of text that must occur in that file exactly as written
      source    a CSV table, by the short name it is given in the `tables:` list at the top
                of claims.yaml (for example t7, or stage4_phase3_decoys for a Cohort B input, or
                grid for the upstream summary of all 8 Cohort A arms)
      key       which cell of the table, or a count / sum / mean / ... over some of its rows
      format    how the document prints the value, for example ".3f" for three decimals
      expect    the value as the document prints it
    A claim is verified when all three of these hold:
      1. the snippet is still in the document,
      2. the table value, printed with `format`, equals `expect`,
      3. `expect` stands in the snippet as a number of its own (not as part of a longer number).
    So if somebody changes the document, the claim fails at 1 or 3; if the table changes, at 2.

    This is a partial check. It covers the numbers listed in claims.yaml, not every number in
    the documents, and it says nothing about wording or interpretation.

The three shapes of a claim (the header of claims.yaml has an example of each)
    one cell        key: "column@other_column=value&third_column=value"
                    The conditions after "@" must select exactly one row. Add "|agg:sum" (or
                    count, mean, median, min, max, nunique) to summarise the selected rows instead,
                    e.g. "wrong_pocket@arm=scale15|agg:sum". "column@agg:count" uses all rows.
                    A condition with "=" compares the cell as text. A condition with "<", "<=",
                    ">" or ">=" compares it as a number, e.g. "case@apo_B_A<=1.1|agg:count".
    two cells       key: [first key, second key]  and  combine: sum, diff, ratio, product or
                    pct_change. For numbers the document derives from two cells, such as "+38%".
                    `source` may then be a list of two tables, one per key.
    one table row   row: "column=value&..."  and  cells: [[column, format, expect], ...]
                    For one line of a Markdown table. The expected values must stand in the
                    snippet in the order given.

Other fields
    check_in_snippet: false    skip condition 3. For numbers the document prints differently
                               from the table, e.g. "1/256" for 0.0039, or a word for a count.
    before: "text"             the number must stand directly after this text in the snippet.
                               Use it when the snippet holds the same number twice, or two
                               numbers whose order matters ("13/150 vs. 15/150"). Not for a
                               claim with `cells`, whose values are already checked in order.
    allow_empty: true          the key may select no rows. Without it, a count or sum over no
                               rows is an error, because a mistyped row condition also selects
                               no rows and would silently give 0.
    known_difference: "why"    the document and the table disagree, and this is recorded instead
                               of hidden. `expect` then holds the TABLE value, and
    document_says: "value"     (required with known_difference) holds the number the DOCUMENT
                               prints, which must stand in the snippet. The claim is reported as
                               "known difference" on every run and does not fail, as long as
                               the snippet still says `document_says` and the table still gives
                               `expect`. Correcting the document makes the claim fail, which is
                               the reminder to turn it into a normal claim.

Details
    - A minus sign typed as the Unicode character U+2212 in the document equals "-".
    - A table value that is zero or positive is not found behind a minus sign: "fell by -0.811"
      does not verify a table value of 0.811. A hyphen after a digit or a letter ("0.44-0.50",
      "rank-0") is not read as a minus sign.
    - A table value that sits exactly on a rounding boundary may be printed either way
      (0.3675 as 0.367 or 0.368): the tables are themselves rounded, so both are consistent.
    - The known differences are open points for the authors. `--strict` makes them fail too;
      `make verify-strict` uses it and is meant for a release. tests/test_claims.py pins their
      number, so a new one shows up as a change of that test.

Reads   combined_study/claims.yaml, and the documents and CSV files named in it
        (the CSV files under results/ exist after `make all`)
Writes  nothing; with `--out FILE` one CSV row per claim (do not put FILE inside results/)
Run     make verify        (runs the unit tests first, then this check)
        = python -m combined_study.check_report_claims
        Exit status is 1 if any claim fails (with --strict also if a known difference is
        left). The last line printed is a one-line summary.
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import pandas as pd
import yaml

from combined_study.config import StudyPaths

ROOT = StudyPaths.resolve().combined_root
DEFAULT_CLAIMS = ROOT / "combined_study" / "claims.yaml"

# Every field a claim may have. Anything else is reported as an error, so a typo cannot
# silently switch a check off.
ALLOWED_FIELDS = {"id", "doc", "snippet", "source", "key", "format", "expect", "combine",
                  "row", "cells", "check_in_snippet", "known_difference", "document_says",
                  "before", "allow_empty"}

# What may follow "agg:" in a key: how to summarise a column over the selected rows.
AGGREGATES: Dict[str, Callable[[pd.Series], object]] = {
    "count": len,
    "sum": lambda column: column.sum(),
    "mean": lambda column: column.mean(),
    "median": lambda column: column.median(),
    "min": lambda column: column.min(),
    "max": lambda column: column.max(),
    "nunique": lambda column: column.nunique(),
}

# The comparisons a row condition may use besides "=": both sides are read as numbers.
NUMBER_COMPARISONS: Dict[str, Callable[[pd.Series, float], pd.Series]] = {
    "<=": lambda column, limit: column <= limit,
    ">=": lambda column, limit: column >= limit,
    "<": lambda column, limit: column < limit,
    ">": lambda column, limit: column > limit,
}
# One row condition: a column name, then "=", "<", "<=", ">" or ">=", then the value.
CONDITION_PATTERN = re.compile(r"(\w+)(<=|>=|<|>|=)(.*)", re.DOTALL)

# What `combine` may be: how to turn two table values (first key, second key) into one number.
COMBINE: Dict[str, Callable[[float, float], float]] = {
    "sum": lambda first, second: first + second,
    "diff": lambda first, second: first - second,
    "ratio": lambda first, second: first / second,
    "product": lambda first, second: first * second,
    "pct_change": lambda first, second: (second / first - 1) * 100,  # from first to second, in percent
}

# The format used when a claim names none.
DEFAULT_FORMAT = ".3f"
# Documents often use this character for a minus sign; it is treated as "-".
UNICODE_MINUS = "\u2212"
# A value is also printed after moving it up and down by this fraction of itself. That changes
# the printed text only when the value sits exactly on a rounding boundary.
TIE_NUDGE = 1e-9

# The three results a claim can have.
OK, KNOWN_DIFFERENCE, FAIL = "ok", "known difference", "FAIL"


# --- Reading a value from a table -------------------------------------------------------------------

@lru_cache(maxsize=None)
def read_table(relative_path: str) -> pd.DataFrame:
    """Read one CSV file (path relative to the repository); each file is read only once."""
    return pd.read_csv(ROOT / relative_path)


def matching_rows(table: pd.DataFrame, conditions: str) -> pd.DataFrame:
    """The rows that meet every condition (joined by "&").

    "column=value" compares the cell as text; "column<value" (also <=, >, >=) compares it as a number.
    """
    for condition in filter(None, conditions.split("&")):
        parsed = CONDITION_PATTERN.fullmatch(condition)
        if parsed is None:
            raise ValueError(f"cannot read the row condition {condition!r}")
        column, comparison, wanted = parsed.groups()
        if comparison == "=":
            keep = table[column].astype(str) == wanted
        else:
            keep = NUMBER_COMPARISONS[comparison](table[column].astype(float), float(wanted))
        table = table[keep]
    return table


def lookup(tables: Dict[str, str], source: str, key: str, allow_empty: bool = False):
    """The table value a key points at: one cell, or an aggregate over the selected rows.

    `tables` maps the short table names of claims.yaml to file paths; `source` is one of those names.
    An aggregate over no rows is an error unless `allow_empty` is set: a mistyped row condition
    selects no rows too, and its count or sum would be a silent 0.
    """
    if source not in tables:
        raise ValueError(f"source {source!r} is not in the `tables:` list of the claims file")
    column, _, rest = key.partition("@")
    conditions, _, aggregate = rest.partition("|")
    if conditions.startswith("agg:"):  # "column@agg:sum": no conditions, all rows
        conditions, aggregate = "", conditions
    rows = matching_rows(read_table(tables[source]), conditions)
    if aggregate:
        if rows.empty and not allow_empty:
            raise ValueError(f"key {key!r} selects no rows of {source}; if that is intended, add `allow_empty: true`")
        return AGGREGATES[aggregate.removeprefix("agg:")](rows[column])
    if len(rows) != 1:
        raise ValueError(f"key {key!r} selects {len(rows)} rows of {source}, expected exactly 1")
    return rows.iloc[0][column]


# --- Printing a value the way the document does ----------------------------------------------------

def format_value(value, spec: str) -> str:
    """Print a table value: "int", "str", "pct<spec>" (times 100), "abs<spec>" (drop the sign), or a Python format such as ".3f"."""
    if spec == "str":
        return str(value)
    if spec == "int":
        return str(int(round(float(value))))
    if spec.startswith("abs"):
        return format_value(abs(float(value)), spec[3:])
    if spec.startswith("pct"):
        return format(float(value) * 100, spec[3:] or ".1f")
    return format(float(value), spec)


def printed_forms(value, spec: str) -> List[str]:
    """Every acceptable way to print the value: one text, or two if it sits on a rounding boundary."""
    if spec == "str":
        return [str(value)]
    number = float(value)
    return sorted({format_value(number * factor, spec) for factor in (1 - TIE_NUDGE, 1.0, 1 + TIE_NUDGE)})


def has_minus_sign_before(text: str, position: int) -> bool:
    """True if the number that starts at `position` has a minus sign in front of it.

    A "-" directly after a digit or a letter is a range or a compound word ("0.44-0.50",
    "rank-0"), not a minus sign.
    """
    if position == 0 or text[position - 1] != "-":
        return False
    return position == 1 or not text[position - 2].isalnum()


def find_number(expected: str, text: str, start: int = 0, before: str = "", reject_minus: bool = False) -> int:
    """Where `expected` ends in `text`, searching from `start`; -1 if it is not there.

    It must stand as a number of its own: "0.81" is not found inside "0.811", nor "5" inside "1.5".
    With `before`, it must stand directly after that text. With `reject_minus`, an occurrence
    that has a minus sign in front of it does not count.
    """
    not_inside_a_number_before = r"(?<![0-9.])(?<![0-9],)"
    not_inside_a_number_after = r"(?![0-9])(?![.,][0-9])"
    # With `before`, the text in front of the number is given, so the first check is not needed.
    in_front = f"(?:{re.escape(before)})" if before else not_inside_a_number_before
    pattern = re.compile(in_front + "(" + re.escape(expected) + ")" + not_inside_a_number_after)
    for match in pattern.finditer(text, start):
        if reject_minus and has_minus_sign_before(text, match.start(1)):
            continue
        return match.end()
    return -1


def is_zero_or_positive(value) -> bool:
    """True for a table value that is a number and not negative (text such as "12/15" gives False)."""
    try:
        return float(value) >= 0
    except (TypeError, ValueError):
        return False


# --- Checking one claim -----------------------------------------------------------------------------

def table_values(claim: dict, tables: Dict[str, str]) -> List[Tuple[object, str, str]]:
    """What a claim takes from its table(s): a list of (table value, format, expected text)."""
    allow_empty = bool(claim.get("allow_empty", False))
    if "cells" in claim:  # several cells of one table row
        return [(lookup(tables, claim["source"], f"{column}@{claim['row']}"), spec, str(expect))
                for column, spec, expect in claim["cells"]]
    if "combine" in claim:  # one number derived from two cells
        first_key, second_key = claim["key"]
        sources = claim["source"] if isinstance(claim["source"], list) else [claim["source"]] * 2
        first = float(lookup(tables, sources[0], first_key, allow_empty))
        second = float(lookup(tables, sources[1], second_key, allow_empty))
        value = COMBINE[claim["combine"]](first, second)
    else:
        value = lookup(tables, claim["source"], claim["key"], allow_empty)
    return [(value, claim.get("format", DEFAULT_FORMAT), str(claim["expect"]))]


def check_claim(claim: dict, document: str, tables: Dict[str, str]) -> Tuple[str, str, str]:
    """Check one claim against its document text. Returns (status, what the table gives, reasons for a failure)."""
    snippet = claim["snippet"]
    if snippet not in document:
        return FAIL, "", "the snippet is not in the document"
    searchable = snippet.replace(UNICODE_MINUS, "-")
    before = str(claim.get("before", "")).replace(UNICODE_MINUS, "-")
    is_known_difference = "known_difference" in claim
    look_in_snippet = claim.get("check_in_snippet", True) and not is_known_difference
    found: List[str] = []
    reasons: List[str] = []
    if is_known_difference:
        # Record what the document says, so that a third value cannot hide behind the difference.
        if "document_says" not in claim:
            reasons.append("a claim with known_difference needs document_says (the number the document prints)")
        elif find_number(str(claim["document_says"]).replace(UNICODE_MINUS, "-"), searchable, before=before) < 0:
            reasons.append(f"the snippet does not contain document_says = {claim['document_says']}")
    elif "document_says" in claim:
        reasons.append("document_says belongs to a claim with known_difference")
    if before and "cells" in claim:
        reasons.append("`before` cannot be used together with `cells`")
    position = 0  # the cells of a table row must follow each other in the snippet
    for value, spec, expect in table_values(claim, tables):
        forms = printed_forms(value, spec)
        found.append(" or ".join(forms))
        if expect not in forms:
            reasons.append(f"the table gives {' or '.join(forms)}, the claim expects {expect}")
        if look_in_snippet:
            # A value that is not negative must not be read off a number with a minus sign.
            end = find_number(expect, searchable, position, before, reject_minus=is_zero_or_positive(value))
            if end < 0:
                where = (f" directly after {before!r}" if before else "") + (" after the previous cell" if position else "")
                reasons.append(f"{expect} is not in the snippet{where} (as a number of its own, without a minus sign in front)"
                               if is_zero_or_positive(value) else f"{expect} is not in the snippet{where}")
            position = max(position, end)
        if is_known_difference and find_number(expect, searchable, before=before) >= 0:
            reasons.append(f"the snippet now contains {expect}: the difference is gone, make this a normal claim")
    if reasons:
        return FAIL, "; ".join(found), "; ".join(reasons)
    return (KNOWN_DIFFERENCE if is_known_difference else OK), "; ".join(found), ""


def expected_text(claim: dict) -> str:
    """The expected value(s) of a claim as one text, for the printed lines and the --out file."""
    if "cells" in claim:
        return "; ".join(str(expect) for _, _, expect in claim["cells"])
    return str(claim.get("expect", ""))


def check_all(claims: List[dict], tables: Dict[str, str]) -> pd.DataFrame:
    """Check every claim. One row per claim: id, document, status, expected, found, note, snippet."""
    documents: Dict[str, str] = {}
    rows = []
    for claim in claims:
        doc = claim.get("doc", "")
        try:
            unknown = set(claim) - ALLOWED_FIELDS
            if unknown:
                raise ValueError(f"unknown field(s) {sorted(unknown)}")
            if doc not in documents:
                documents[doc] = (ROOT / doc).read_text(encoding="utf-8")
            status, found, note = check_claim(claim, documents[doc], tables)
        except Exception as error:  # noqa: BLE001  a broken claim must be reported, not stop the run
            status, found, note = FAIL, "", f"{type(error).__name__}: {error}"
        if status == KNOWN_DIFFERENCE:
            note = str(claim["known_difference"])
        rows.append({"id": claim.get("id", "?"), "document": doc, "status": status,
                     "expected": expected_text(claim), "found": found, "note": note,
                     "snippet": str(claim.get("snippet", ""))})
    return pd.DataFrame(rows)


def load_claims(path: Path) -> Tuple[List[dict], Dict[str, str]]:
    """Read claims.yaml: the list of claims and the short table names. Every claim needs its own id."""
    content = yaml.safe_load(path.read_text(encoding="utf-8"))
    claims, tables = content["claims"], content["tables"]
    repeated = [name for name, count in Counter(claim.get("id") for claim in claims).items() if count > 1]
    if repeated:
        raise SystemExit(f"{path}: these claim ids are used more than once: {repeated}")
    return claims, tables


# --- Reporting ------------------------------------------------------------------------------------

def print_results(results: pd.DataFrame, verbose: bool) -> None:
    """Print the failed claims and the known differences (with --verbose, every claim), then the summary line."""
    for _, row in results.iterrows():
        if row["status"] == OK and not verbose:
            continue
        print(f"{row['status']:<16} {row['id']}  [{row['document']}]")
        if row["status"] == FAIL:
            print(f"    snippet : {row['snippet'][:150]}")
            print(f"    table   : {row['found']}")
        if row["status"] != OK:
            print(f"    note    : {row['note']}")
    counts = results["status"].value_counts()
    per_document = ", ".join(f"{doc} {count}" for doc, count in results["document"].value_counts(sort=False).items())
    print(f"claims: {len(results)} checked, {counts.get(OK, 0)} verified, "
          f"{counts.get(KNOWN_DIFFERENCE, 0)} known differences, {counts.get(FAIL, 0)} failed  ({per_document})")


def main() -> None:
    """Check all claims, print the result, and exit with status 1 if any claim failed (--strict: or is a known difference)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--claims", type=Path, default=DEFAULT_CLAIMS, help="the list of claims (default: combined_study/claims.yaml)")
    parser.add_argument("--out", type=Path, default=None, metavar="FILE", help="also write one CSV row per claim to FILE")
    parser.add_argument("--verbose", action="store_true", help="print every claim, not only failures and known differences")
    parser.add_argument("--strict", action="store_true", help="also exit with status 1 if any known difference is left (for a release)")
    args = parser.parse_args()

    claims, tables = load_claims(args.claims)
    results = check_all(claims, tables)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        results.to_csv(args.out, index=False)
    print_results(results, args.verbose)
    if (results["status"] == FAIL).any():
        sys.exit(1)
    n_known_differences = int((results["status"] == KNOWN_DIFFERENCE).sum())
    if args.strict and n_known_differences:
        sys.exit(f"--strict: {n_known_differences} known differences between a document and its table are still open")


if __name__ == "__main__":
    main()
