"""Synthetic longitudinal checks for the descriptive review and exclusions."""

import unittest

import numpy as np
import pandas as pd

from mi_alignment.mi12.screen import evaluate


def sample():
    visits, tests, people = [], [], []
    for person, days in [("P_demo", 7), ("P_other", 3)]:
        for task in ("BarTrn1", "Trn1"):
            for day in range(1, days + 1):
                key = {"person": person, "day": day * 2, "task": task}
                tests.append(
                    {
                        **key,
                        "target10": day != 2,
                        "fixed_pct": 75,
                        "fixed_cos": 0.5,
                        "fixed_cue_pct": 50,
                        "hf_pct": 45,
                    }
                )
                visits.append({**key, "mu_db": -1.0, "beta_db": 1.0})
            delta = 10 if person == "P_demo" else -4
            people.append(
                {
                    "person": person,
                    "task": task,
                    "visits": days,
                    "fixed_pct": 60,
                    "recent_pct": 60 + delta,
                    "aligned_pct": 61 + delta,
                    "update_pp": delta,
                    "center_pp": 1,
                }
            )
    return {
        "Visits": pd.DataFrame(visits[::-1]),
        "Transfer": pd.DataFrame(tests).sample(frac=1, random_state=12),
        "People": pd.DataFrame(people),
    }


def review(tables, flags=()):
    evaluate(tables, set(flags))
    return tables["Review"].set_index("person").loc["P_demo"]


class ReviewTests(unittest.TestCase):
    def test_frozen_window_ignores_later_days_short_visits_and_other_tasks(self):
        tables = sample()
        before = review(tables)
        self.assertEqual((before.n, before.first_day, before.cutoff_day), (5, 2, 12))
        self.assertEqual(before.status, "Manual review")
        self.assertNotIn("Without flags", tables)
        for table, column in [("Transfer", "fixed_pct"), ("Visits", "mu_db")]:
            frame = tables[table]
            ignore = frame.task.eq("BarTrn1") | frame.day.isin([4, 14])
            frame.loc[ignore, column] = 0
        pd.testing.assert_series_equal(review(tables), before)
        other = tables["Review"].set_index("person").loc["P_other"]
        self.assertTrue(other.pending)
        self.assertTrue(pd.isna(other.cutoff_day))

    def test_missing_controls_or_cosine_cannot_use_a_later_replacement(self):
        for column in ("fixed_pct", "fixed_cue_pct", "hf_pct", "fixed_cos"):
            tables = sample()
            frame = tables["Transfer"]
            frame[column] = frame[column].astype(float)
            frame.loc[frame.day == 2, column] = np.nan
            row = review(tables)
            self.assertEqual(row.status, "Pending data")
            self.assertEqual(row.cutoff_day, 12)
        tables = sample()
        tables["Transfer"] = tables["Transfer"].drop(columns="hf_pct")
        self.assertEqual(review(tables).n_hf, 0)

    def test_suppression_must_recur_in_one_band(self):
        tables = sample()
        v = tables["Visits"]
        v.loc[v.day.isin([2, 6]), ["mu_db", "beta_db"]] = [0, -1]
        row = review(tables)
        self.assertEqual((row.mu_suppressed, row.beta_suppressed), (3, 2))
        self.assertEqual(row.status, "Criteria unmet")
        v.loc[:, ["mu_db", "beta_db"]] = np.nan
        self.assertTrue(review(tables).pending)
        v.loc[v.day.between(6, 12), "beta_db"] = -1
        row = review(tables)
        self.assertEqual((row.n_beta, row.status), (4, "Manual review"))

    def test_strict_thresholds_and_hf_warning(self):
        for column, chance in [("fixed_pct", 50), ("fixed_cos", 0)]:
            tables = sample()
            frame = tables["Transfer"]
            frame.loc[frame.day.isin([2, 6]), column] = chance
            self.assertEqual(review(tables).status, "Criteria unmet")
        tables = sample()
        frame = tables["Transfer"]
        frame["fixed_cue_pct"] = 75
        self.assertFalse(review(tables).above_controls)
        frame.loc[frame.day.between(6, 12), "hf_pct"] = 51
        row = review(tables)
        self.assertTrue(row.hf_review)
        self.assertEqual(row.status, "Check HF")
        self.assertEqual(review(tables, ["P_demo"]).status, "Flagged exclusion")

    def test_sensitivity_counts_people_and_preserves_original_data(self):
        tables = sample()
        originals = {name: table.copy() for name, table in tables.items()}
        row = review(tables, ["P_demo"])
        self.assertTrue(row.flagged)
        self.assertEqual(row.status, "Flagged exclusion")
        sensitivity = tables["Without flags"]
        for _, task in sensitivity.groupby("task"):
            self.assertEqual(task.n.tolist(), [2, 1])
            self.assertEqual(task.update_pp.tolist(), [3, -4])
            self.assertEqual(task.update_gains10.tolist(), [1, 0])
        for key, original in originals.items():
            pd.testing.assert_frame_equal(tables[key], original)
        review(tables, ["P_demo", "P_other"])
        self.assertTrue(
            tables["Without flags"]
            .query("sample == 'Unflagged'")
            .fixed_pct.isna()
            .all()
        )
        self.assertEqual(review(tables).status, "Manual review")
        self.assertNotIn("Without flags", tables)

    def test_no_eligible_targets_and_duplicate_days(self):
        tables = sample()
        empty = {name: frame.iloc[:0] for name, frame in tables.items()}
        evaluate(empty, {"P_demo"})
        self.assertTrue(empty["Review"].status.empty)
        self.assertTrue(empty["Without flags"].n.empty)
        t = tables["Transfer"]
        tables["Transfer"] = t.iloc[:0]
        self.assertEqual(review(tables).status, "Pending data")
        tables["Transfer"] = pd.concat([t, t])
        with self.assertRaises(ValueError):
            review(tables)
