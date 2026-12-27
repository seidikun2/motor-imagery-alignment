"""Synthetic audits of cost-matched calibration and history-only decisions."""

import unittest
from collections import defaultdict
from unittest.mock import patch

import numpy as np
import pandas as pd

from mi_alignment.comparison import decoding, features
from mi_alignment.comparison.learning import selection as sel


def sample(day, person="P1", per_leg=6, flagged=False):
    rng = np.random.default_rng(day)
    v, _ = features.prepare(
        person,
        day,
        {
            "eeg": rng.normal(size=(4 * per_leg, 3, 200)),
            "y": np.arange(4 * per_leg) % 2,
            "channels": ["C3", "CZ", "C4"],
            "first": np.arange(4 * per_leg) < 2 * per_leg,
            "reported": flagged,
            "report_known": True,
        },
    )
    v.markers.update(mu_lateral_db=0, beta_lateral_db=4 if day == 2 else 0)
    return v


def rows_for(visits):
    return [decoding.participant([v], {}, {}, ())[0] for v in visits]


class Selection(unittest.TestCase):
    def test_equal_budgets_and_fixed_current_cost(self):
        old, new = sample(1), sample(2)
        calls = []

        def check(v, feature, sources):
            self.assertIs(v, new)
            labels = []
            for block, idx in sources:
                self.assertIn(block.day, [1, 2])
                if block is v:
                    self.assertFalse(np.intersect1d(v.test, idx).size)
                n = np.bincount(block.y[idx])
                self.assertEqual(n[0], n[1])
                labels.append((block.day, len(idx)))
            calls.append(labels)
            return {"bacc": 60}

        with patch.object(decoding, "fit", check):
            rows = list(sel._budgets(new, old, {f: {"bacc": 50} for f in sel.FEATURES}))
        self.assertEqual(len(rows), 15)
        self.assertEqual(calls.count([(2, 4), (1, 2)]), 3)
        self.assertEqual(calls.count([(2, 6), (1, 6)]), 3)
        self.assertEqual(calls.count([(2, 12)]), 3)
        self.assertEqual(calls.count([(1, 12)]), 3)
        self.assertIn(
            {
                "feature": "power",
                "budget": 12,
                "contrast": "mixed",
                "reference": "current6",
                "sample": "all",
                "bacc": 60,
                "reference_bacc": 50,
            },
            rows,
        )

    def test_short_half_and_missing_networks(self):
        visits = [sample(d, p, per_leg=3) for p in ("p1", "p2", "p3") for d in (1, 2)]
        rows = rows_for(visits)
        tables, _ = sel.summarize(visits[::-1], rows)
        budget = tables["label_budget"]
        self.assertEqual(set(budget[budget.budget == 12].reference), {"current6"})
        self.assertEqual(set(budget.family_size), {15})
        panel = tables["decoder_selection"]
        self.assertEqual(set(panel.panel), {"six"})
        self.assertTrue(panel.profile_visits.eq(0).all())
        self.assertTrue(panel.switch_pct.dropna().eq(0).all())

    def test_decision_is_chronological_and_profile_is_early_only(self):
        records = []
        history = defaultdict(list)
        for day, y in enumerate([(90, 50), (20, 90), (1, 99)], start=1):
            v = sample(day)
            v.markers["split_cosine"] = np.inf
            v.x["_epochs"] = sample(1).x["_epochs"]
            scores = {
                m: {"bacc": b} for m, b in zip(sel.FEATURES, (*y, 20), strict=True)
            }
            records.append(list(sel._policies(v, scores, history)))
        self.assertFalse(records[0])

        def result(i):
            return next(
                row
                for row in records[i]
                if row["contrast"] == "physiology" and row["reference"] == "quality"
            )

        self.assertFalse(result(1)["used"])
        self.assertEqual((result(2)["bacc"], result(2)["reference_bacc"]), (1, 99))
        self.assertTrue(result(2)["switch"])
        # Unavailable markers should not silently turn into 0 dB.
        h = history["six"]
        choices, used = sel._choose(h, (h[1][0][0], np.array([0, np.nan])))
        self.assertEqual(choices["physiology"], choices["quality"])
        self.assertFalse(used["physiology"])

    def test_quality_can_change_choices_without_a_valid_baseline(self):
        missing = np.array([np.nan, np.nan])
        profile = (np.zeros(2), missing)
        history = [(profile, [90, 50]), ((np.array([12, 12]), missing), [20, 90])]
        choices, used = sel._choose(history, profile)
        self.assertEqual(choices, {"history": 1, "quality": 0, "physiology": 0})
        self.assertEqual(used, {"quality": True, "physiology": False})

    def test_quality_uses_only_calibration_epochs(self):
        v = sample(1)
        original = sel._profiles(v)[0]
        v.x["_epochs"][v.test] *= 100
        np.testing.assert_array_equal(original, sel._profiles(v)[0])
        v.x["_epochs"][v.train] *= 2
        diff = sel._profiles(v)[0] - original
        np.testing.assert_allclose(diff, [20 * np.log10(2), 0], atol=1e-6)

    def test_parity_and_standard_bacc_share_eligible_dates(self):
        visits = [sample(d, p) for p in ("p1", "p2", "p3") for d in (1, 2, 3)]
        for v in visits:
            v.x["order"] = np.column_stack((np.arange(len(v.y)), v.y))
            if v.day == 2:
                v.cells = 2 * v.y + (np.arange(len(v.y)) // 2) % 2
        tables, _ = sel.summarize(visits, rows_for(visits))
        t = tables["label_budget"]
        for name, n in (("order_matched", 3), ("order_balanced", 3), ("all", 6)):
            self.assertEqual(len(t[t["sample"] == name]), 15)
            self.assertTrue(t[t["sample"] == name].visits.eq(n).all())
            panel = tables["decoder_selection"].query("panel == 'six'")
            supported = panel[panel["sample"] == name]
            self.assertFalse(supported.empty)
            self.assertTrue(supported.visits.eq(n).all())
        # The pooled panel needs at least 24 labels. Its first decision comes a visit later.
        self.assertEqual(
            tables["private_choices"].groupby("panel").size().to_dict(),
            {"six": 6, "pool": 3},
        )
        self.assertTrue(tables["choices"].groupby("rule").visits.sum().eq(9).all())

    def test_saved_networks_use_common_visits_and_no_refitting(self):
        visits = [sample(i) for i in (1, 2, 3)]
        rows = rows_for(visits)
        for row in rows:
            for model in (*sel.PANELS["pool_net"], "cbramod"):
                row["scores"][model] = {"bacc": 61.0}
        del rows[1]["scores"]["conformer"]
        tables, _ = sel.summarize(visits, rows[::-1])
        panel = tables["decoder_selection"].query('sample == "all"')
        self.assertEqual(
            panel.groupby("panel").visits.min().to_dict(),
            {"six": 2, "six_net": 2, "pool": 2, "pool_net": 1},
        )
        self.assertEqual(
            len(panel.query('contrast=="cbramod" and reference=="oas"')), 1
        )

    def test_subject_weights_and_muscle_sensitivity(self):
        records = [
            {
                "person": p,
                "day": i,
                "sample": "all",
                "quality": False,
                "bacc": b,
                "reference_bacc": 50,
                "used": False,
                "switch": False,
                "feature": "power",
                "budget": 6,
                "contrast": "mixed",
                "reference": "current",
                "unflagged": p != "c",
            }
            for i, (p, b) in enumerate([("a", 80), ("a", 60), ("b", 50), ("c", 30)])
        ]
        rows, people = sel._aggregate(records, sel.KEYS["label_budget"])
        result = rows.set_index("sample")
        self.assertEqual(len(people), 5)
        self.assertEqual(result.at["all", "estimate"], 0)
        self.assertAlmostEqual(result.at["all", "gain_10_pct"], 100 / 3)
        self.assertEqual(result.at["no_report", "n"], 2)
        self.assertTrue(pd.isna(result.at["no_report", "estimate"]))
        self.assertTrue(pd.isna(result.at["no_report", "p"]))

    def test_reject_stale_scores_and_mixed_people(self):
        visits = [sample(1, person) for person in ("a", "b")]
        rows = rows_for(visits)
        tables, _ = sel.summarize(visits, rows)
        self.assertTrue(all(x.empty for x in tables.values()))
        with self.assertRaises(ValueError):
            sel.summarize(visits, [rows[0], rows[0]])
        rows[0]["scores"]["power"]["train_n"] = 20
        with self.assertRaisesRegex(ValueError, "budget"):
            sel.summarize(visits, rows)
        rows[0]["scores"]["power"]["train_n"] = 6
        rows[1]["ids"].reverse()
        with self.assertRaises(ValueError):
            sel.summarize(visits, rows)
