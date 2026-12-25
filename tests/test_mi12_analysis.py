"""Synthetic MI-12 replay checks. No recordings or network access required."""

import unittest
from dataclasses import replace

import numpy as np
import pandas as pd

from mi_alignment.mi12.analysis import Visit, analyse


def visit(day, task="Trn1", *, person="P1", sign=1, shift=0, labels=None):
    y = np.asarray(labels) if labels is not None else np.tile([0, 1], 12)
    x = np.zeros((len(y), 105))
    x[:, 0] = shift + sign * (2 * y - 1)
    x[:, 1] = np.resize([0.1, 0.1, -0.1, -0.1], len(y))
    cue = np.zeros_like(x)
    cue[:, 2] = 2 * y - 1
    erd = np.array([[-3.0, -6.0], [-1.0, -2.0]])[y]
    return Visit(person, day, task, x, y, cue, erd)


class ReplayTests(unittest.TestCase):
    def test_empty_or_unpaired_data_keep_the_four_prespecified_contrasts(self):
        for data in ([], [visit(0), visit(1, "BarTrn1"), visit(2, person="P2")]):
            result = analyse(data)
            self.assertEqual(len(result["Visits"]), len(data))
            self.assertTrue(result["Transfer"].empty and result["People"].empty)
            effects = result["Effects"]
            self.assertEqual(len(effects), 4)
            self.assertTrue((effects.n == 0).all())
            self.assertTrue(
                effects[["estimate", "lo", "hi", "p_holm"]].isna().all().all()
            )

    def test_strictly_earlier_days_only_and_personal_sources(self):
        data = [
            visit(0),
            visit(6),
            visit(6, "BarTrn1"),
            visit(8, "BarTrn1"),
            visit(9, person="P2"),
            visit(10),
            visit(10, "BarTrn1"),
            visit(17),
        ]
        result = analyse(reversed(data))
        rows = result["Transfer"]
        self.assertEqual(rows.day.tolist(), [8, 10, 10, 17])
        self.assertEqual(rows.recent_day.tolist(), [6, 6, 6, 10])
        self.assertEqual(rows.fixed_day.tolist(), [0] * 4)
        self.assertTrue((rows.person == "P1").all())
        earlier = analyse(data[:4])["Transfer"]
        pd.testing.assert_frame_equal(earlier, rows.iloc[:1])

    def test_short_sources_and_unevaluable_visits(self):
        six = [0, 1, 0, 1, 0, 1, 1, 1] + [0, 1] * 3
        result = analyse(
            [
                visit(0),
                visit(1),
                visit(2, labels=six),
                visit(3, "BarTrn1", labels=six),
                visit(4, labels=[0, 1] * 5),
                visit(5, "BarTrn1", labels=[0] * 10 + [1] * 10),
                visit(6, "BarTrn1"),
            ]
        )
        rows = result["Transfer"]
        self.assertEqual(rows.day.tolist(), [2, 3, 6])
        self.assertEqual(rows.recent_day.tolist(), [1] * 3)
        self.assertEqual(rows.target10.tolist(), [False, False, True])
        self.assertEqual(rows.left_test.tolist(), [3, 3, 8])
        self.assertEqual(rows.right_test.tolist(), [3, 3, 8])
        self.assertEqual((result["Visits"].status == "OK").sum(), 3)

    def test_equal_training_budget_and_no_target_labels_in_calibration(self):
        data = [visit(0, sign=-1), visit(1), visit(2, "BarTrn1")]
        before = analyse(data)["Transfer"]
        for src in data[:2]:
            src.x[20:] = 1e5
            src.cue[20:] = -1e5
        data[2].y[:8] = 1 - data[2].y[:8]
        after = analyse(data)["Transfer"]
        pd.testing.assert_frame_equal(before, after)
        self.assertEqual(after.fixed_pct.item(), 0)
        self.assertEqual(after.recent_pct.item(), 100)
        self.assertAlmostEqual(after.fixed_cos.item(), -1)
        self.assertAlmostEqual(after.recent_cos.item(), 1)

    def test_translation_uses_only_the_unlabelled_prefix_and_source_mean(self):
        target = visit(2, shift=-5, labels=[0, 1] * 10 + [1] * 6)
        target.cue[8:] *= -1
        data = [visit(0, shift=7), visit(1, shift=7), target]
        row = analyse(data)["Transfer"].iloc[0]
        self.assertEqual((row.left_test, row.right_test), (6, 12))
        self.assertEqual(
            (row.fixed_pct, row.recent_pct, row.aligned_pct), (50, 50, 100)
        )
        self.assertEqual((row.cue_pct, row.update_pp, row.center_pp), (0, 0, 50))
        target.x[:8, 0] += 12
        raw = analyse(data)["Transfer"].iloc[0]
        self.assertEqual((raw.fixed_pct, raw.recent_pct, raw.aligned_pct), (50, 50, 50))

    def test_balanced_physiology_and_temporal_agreement(self):
        a = visit(0, labels=[0, 1] * 10 + [1] * 6)
        b = visit(1)
        b.erd[:] = np.nan
        b.x[12:, 0] *= -1
        c = visit(2)
        c.x[:] = 0
        rows = analyse([a, b, c])["Visits"]
        self.assertEqual((rows.mu_db[0], rows.beta_db[0]), (-2, -4))
        self.assertTrue(np.isnan(rows.beta_db[1]))
        self.assertAlmostEqual(rows.agreement[1], -1)
        self.assertTrue(np.isnan(rows.agreement[2]) and np.isnan(rows.separation[2]))

    def test_correlations_use_disjoint_prefixes_and_require_five_valid_days(self):
        targets = [visit(day, "BarTrn1") for day in range(2, 7)]
        for i, v in enumerate(targets):
            v.erd[:8, 0] = -i
            v.erd[:8, 1] = i
            v.x[:8, 0] *= 1 + i
            v.x[8 : 8 + 2 * i, 0] *= -1
        targets[0].erd[:8, 1] = np.nan
        row = analyse([visit(0), visit(1), *targets])["People"].iloc[0]
        self.assertAlmostEqual(row.rho_mu, 1)
        self.assertAlmostEqual(row.rho_separation, -1)
        self.assertEqual(row.rho_beta_n, 4)
        self.assertTrue(np.isnan(row.rho_beta))

    def test_effects_weight_people_equally_and_adjust_all_four_tests(self):
        data = []
        for person, sign, n in [("P1", 1, 4), ("P2", -1, 1), ("P3", 1, 1)]:
            data.extend(
                [
                    visit(0, person=person, sign=-sign),
                    visit(1, person=person, sign=sign),
                ]
            )
            data.extend(visit(i + 2, "BarTrn1", person=person) for i in range(n))
        effects = analyse(data)["Effects"]
        row = effects.query("task == 'BarTrn1' and contrast == 'update_pp'").iloc[0]
        self.assertAlmostEqual(row.estimate, 100 / 3)
        self.assertEqual((row.n, row.gains10, row.losses10), (3, 2, 1))
        self.assertTrue((effects.family_size == 4).all())
        self.assertEqual(row.p_holm, 1)

    def test_single_person_is_descriptive_and_missing_tasks_stay_in_holm(self):
        visits = [visit(0, sign=-1), visit(1), visit(2, "BarTrn1")]
        single = analyse(visits)["Effects"].iloc[0]
        self.assertEqual(single.estimate, 100)
        self.assertTrue(pd.isna(single.p_holm))
        cohort = [replace(v, person=f"P{i}") for i in range(8) for v in visits]
        row = analyse(cohort)["Effects"].iloc[0]
        self.assertEqual(row.p, 2 / 256)
        self.assertEqual(row.p_holm, 8 / 256)

    def test_inconsistent_inputs_fail_closed(self):
        v = visit(1)
        with self.assertRaisesRegex(ValueError, "Multiple"):
            analyse([v, v])
        for changes in (
            {"day": -1},
            {"task": "unknown"},
            {"x": v.x[:, :7]},
            {"y": v.y + 1},
            {"cue": v.cue[1:]},
            {"erd": v.erd[:, 0]},
            {"x": np.full_like(v.x, np.nan)},
        ):
            with self.assertRaises(ValueError):
                replace(v, **changes)
