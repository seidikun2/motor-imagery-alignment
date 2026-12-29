"""Aggregate-only regression tests for window imports."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import window_evidence as w
from questions import rule_version


class WindowImportTests(unittest.TestCase):
    def test_partial_or_identifying_source_is_rejected(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "aggregate.xlsx"
            pd.DataFrame({"n": [1]}).to_excel(path, sheet_name="Audit", index=False)
            with self.assertRaisesRegex(ValueError, "complete six-task"):
                w.read_windows(path)
        frame = pd.DataFrame(
            {"dataset": w.TASKS, "status": "tested_blocks", "count": 4}
        )
        w.check_schema("Audit", frame)
        with self.assertRaisesRegex(ValueError, "columns"):
            w.check_schema("Audit", frame.assign(participant_id="example"))

    def test_holm_keeps_missing_slots_and_preserves_input_order(self):
        raw = pd.Series([0.02, np.nan, 0.001], index=[3, 1, 7])
        pd.testing.assert_series_equal(
            w.adjusted(raw), pd.Series([0.04, np.nan, 0.003], index=raw.index)
        )
        with self.assertRaisesRegex(ValueError, "invalid probability"):
            w.adjusted(pd.Series([1.01]))

    def test_missing_and_invalid_tests(self):
        row = {
            "test": "paired_sign_flip",
            "unit": "mean rho",
            "n": 0,
            "reason": "n_below_3",
            "seed": 731125,
            "contrast": "cosine",
            "estimate": np.nan,
            "lo": np.nan,
            "hi": np.nan,
            "p": np.nan,
            "p_holm": np.nan,
            "boot_valid": np.nan,
            "exact": np.nan,
            "permutations": np.nan,
        }
        frame = pd.DataFrame([row])
        w.check_test("W Longitudinal", frame)
        for changes in ({"n": 4}, {"unit": "dB"}, {"p": 0.01}, {"reason": None}):
            with self.assertRaises(ValueError):
                w.check_test("W Longitudinal", frame.assign(**changes))

    def test_equal_coverage_but_different_mean_or_denominator_fails(self):
        scores = pd.DataFrame(
            [
                {
                    "dataset": "a",
                    "model": "middle",
                    "blocks": 7,
                    "people": 3,
                    "bacc": 56.0,
                }
            ]
        )
        match = pd.DataFrame(
            [
                {
                    "dataset": "a",
                    "contrast": "middle",
                    "reference": "chance",
                    "n": 3,
                    "blocks": 7,
                    "bacc": 56.0,
                    "reference_bacc": 50.0,
                }
            ]
        )
        w.check_scores(match, scores, ["dataset"])
        w.check_scores(match.assign(blocks=5, bacc=51.0), scores, ["dataset"])
        for changes in (
            {"n": 4},
            {"bacc": 55.0},
            {"reference_bacc": 52.0},
            {"contrast": "late"},
        ):
            with self.assertRaises(ValueError):
                w.check_scores(match.assign(**changes), scores, ["dataset"])

    def test_roster_gap_uses_native_count_before_duplicate_removal(self):
        frame = pd.DataFrame(
            {
                "dataset": "a",
                "status": [
                    "round4_roster_blocks",
                    "native_blocks",
                    "duplicate_blocks",
                    "invalid_round4_blocks",
                ],
                "count": [9, 6, 1, 1],
            }
        )
        self.assertEqual(w.unexplained_blocks(frame, "a"), 2)
        frame.loc[len(frame)] = ["a", "no_unrepaired_trials_blocks", 2]
        self.assertEqual(w.unexplained_blocks(frame, "a"), 0)

    def test_original_rules_still_apply_to_older_packages(self):
        self.assertEqual(rule_version({"Questions": None}), "MI9-1")
        self.assertEqual(rule_version({"W Comparisons": None}), "MI9-2")


if __name__ == "__main__":
    unittest.main()
