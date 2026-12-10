"""Tests of the claim checker (combined_study/check_report_claims.py) and of the list of claims.

`make verify` runs the claim checker itself. The tests here do two other things:
- they pin the number of "known differences" (places where a document and its table disagree,
  recorded in claims.yaml), so that a new one cannot be added without changing this file;
- they try the ways in which a wrong claim could pass, on small made-up documents: a row
  condition that selects nothing, two numbers in swapped order, a minus sign in front of the
  number, and a document value that nobody recorded.

Run with `make test` (after `make all`, because the made-up claims read results/tables/).
"""

from __future__ import annotations

import unittest

from combined_study.check_report_claims import (
    DEFAULT_CLAIMS,
    FAIL,
    KNOWN_DIFFERENCE,
    OK,
    check_claim,
    load_claims,
    lookup,
)

# The number of claims marked known_difference in claims.yaml. Each one is an open disagreement
# between a document and its table. Lower this number when one is resolved. Raising it means a
# new disagreement was accepted instead of fixed, which should be a deliberate decision.
# None is left. The last 8 were in texts typed by hand into the code (figures.py: 3,
# cross_study_tables.py: 5) and written into the figures fig1 and fig6 and the tables t3 and t4.
# They were corrected in one deliberate change of those result files and of
# results/MANIFEST.sha256; where possible the code now fills the number in from the table.
N_KNOWN_DIFFERENCES = 0
# The only files in which a known difference may stand. The set is empty: a new known difference
# has to be added here as well as counted above.
DOCUMENTS_WITH_KNOWN_DIFFERENCES: set[str] = set()


class TestClaims(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.claims, cls.tables = load_claims(DEFAULT_CLAIMS)

    def status(self, document: str, **claim: object) -> str:
        """Check one made-up claim against a made-up document text and return its status."""
        return check_claim({"id": "probe", "doc": "probe", **claim}, document, self.tables)[0]

    def test_known_differences_are_pinned(self) -> None:
        """claims.yaml has exactly N_KNOWN_DIFFERENCES known differences, each with the document's own number, and none in a document."""
        known = [claim for claim in self.claims if "known_difference" in claim]
        self.assertEqual(len(known), N_KNOWN_DIFFERENCES)
        for claim in known:
            self.assertIn("document_says", claim, claim["id"])
            self.assertIn(claim["doc"], DOCUMENTS_WITH_KNOWN_DIFFERENCES, claim["id"])

    def test_empty_selection_is_an_error(self) -> None:
        """A count or sum over no rows fails unless the claim says allow_empty: a mistyped value must not pass as 0."""
        with self.assertRaises(ValueError):
            lookup(self.tables, "cases", "case@group=no_such_group|agg:count")
        self.assertEqual(lookup(self.tables, "cases", "case@group=no_such_group|agg:count", allow_empty=True), 0)
        text = "there are 0 such cases"
        probe = dict(snippet=text, source="cases", key="case@group=no_such_group|agg:count", format="int", expect="0")
        with self.assertRaises(ValueError):  # check_all reports such an error as a failed claim
            self.status(text, **probe)
        self.assertEqual(self.status(text, allow_empty=True, **probe), OK)

    def test_before_pins_the_position_of_a_number(self) -> None:
        """With `before`, two numbers in swapped order no longer pass (t2: 13 clashes at scale15, 15 at scale12)."""
        scale12 = dict(source="t2", format="int", expect="15",
                       key="arm_posebusters_clashes_of_150@setting=scale12&selector=Highest Boltz confidence (rank 0)")
        right, swapped = "(`13/150` vs. `15/150` clashes)", "(`15/150` vs. `13/150` clashes)"
        self.assertEqual(self.status(right, snippet=right, before="vs. `", **scale12), OK)
        self.assertEqual(self.status(swapped, snippet=swapped, before="vs. `", **scale12), FAIL)
        self.assertEqual(self.status(swapped, snippet=swapped, **scale12), OK)  # without `before` the swap is not seen
        # `before` is for a claim with one value; a table-row claim (cells) checks the order itself.
        row = dict(source="t2", row="setting=scale12&selector=Highest Boltz confidence (rank 0)",
                   cells=[["arm_posebusters_clashes_of_150", "int", "15"]])
        self.assertEqual(self.status(right, snippet=right, **row), OK)
        self.assertEqual(self.status(right, snippet=right, before="vs. `", **row), FAIL)

    def test_minus_sign_is_not_ignored(self) -> None:
        """A table value of 0.811 is not verified by "-0.811"; a hyphen in a range is not a minus sign."""
        auroc = dict(source="t7", key="pooled_auroc@score_col=risk_neg_conf", format=".3f", expect="0.811")
        for text, expected_status in (
            ("AUROC is `0.811`", OK),
            ("AUROC fell by `-0.811`", FAIL),
            ("AUROC fell by `−0.811`", FAIL),  # U+2212, the typographic minus sign
            ("AUROC 0.527-0.811 across scores", OK),
        ):
            self.assertEqual(self.status(text, snippet=text, **auroc), expected_status, text)

    def test_known_difference_records_the_document_value(self) -> None:
        """A known difference holds only while the snippet prints `document_says`; any other number fails."""
        difference = dict(source="t7", key="pooled_auroc@score_col=risk_neg_conf", format=".3f", expect="0.811",
                          known_difference="made up for this test")
        text = "the pooled AUROC of confidence is 0.900"
        self.assertEqual(self.status(text, snippet=text, document_says="0.900", **difference), KNOWN_DIFFERENCE)
        self.assertEqual(self.status(text, snippet=text, document_says="0.999", **difference), FAIL)
        self.assertEqual(self.status(text, snippet=text, **difference), FAIL)  # document_says is required


if __name__ == "__main__":
    unittest.main()
