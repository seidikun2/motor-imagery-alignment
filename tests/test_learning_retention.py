"""Synthetic controls for visit persistence and its sampling unit."""

import unittest

import numpy as np
import pandas as pd

from mi_alignment.comparison.features import Visit
from mi_alignment.comparison.learning import retention


def visit(person, day, early, late=None, *, shift=0.0, noise=0.0):
    """Two halves, each containing three trials per class and one excluded row."""
    late = early if late is None else late
    labels = np.tile([0, 0, 0, 1, 1, 1, 0], 2)
    x = np.repeat(np.array([early, late], float), 7, axis=0)
    x *= (0.5 - labels)[:, None]
    x += shift + noise * np.tile([-1, 0, 1, -1, 0, 1, 0], 2)[:, None]
    x[6::7] = np.nan
    return Visit(
        person=person,
        day=day,
        y=labels,
        early=np.arange(6),
        test=np.arange(7, 13),
        train=np.array([]),
        cells=labels,
        cov=None,
        clean=None,
        markers={},
        x={"beta": x * np.log(10) / 10, "mu": np.zeros_like(x)},
        qc={"report_known": True, "reported": False},
    )


class Persistence(unittest.TestCase):
    def test_amplitude_change_and_later_return(self):
        data = [visit("A", i, [x, 0]) for i, x in enumerate([1, 1, 3, 3, 1])]
        table, local = retention.summarize(data[::-1])
        beta = local.query("band == 'beta'").set_index("day")
        self.assertTrue(beta.h4.iloc[:3].isna().all())
        np.testing.assert_allclose(beta.h4.iloc[3:], [2, 0], atol=1e-12)
        np.testing.assert_allclose(beta.h4_axis.iloc[3:], 0, atol=1e-12)
        self.assertAlmostEqual(beta.change.iloc[2], 2)
        self.assertAlmostEqual(beta.separation.iloc[2], 4.5)
        self.assertEqual(local.query("band == 'mu'").h4.sum(), 0)
        self.assertTrue(table["retention"].estimate.isna().all())

    def test_single_unusual_day_and_independent_baselines(self):
        data = [visit("A", i, [v, 0]) for i, v in enumerate([3, 1, 1, 1])]
        _, local = retention.summarize(data)
        end = local.query("band == 'beta'").iloc[-1]
        self.assertAlmostEqual(end.h3, 2)
        self.assertAlmostEqual(end.h4, 0)
        data[0] = visit("A", 0, [3, 0], [-1, 0])
        _, local = retention.summarize(data)
        self.assertAlmostEqual(local.iloc[2].h3, -2)
        self.assertLess(local.iloc[0].separation, 0)

    def test_repeated_new_direction_and_common_drift(self):
        data = [
            visit("A", i, [2, 0] if i < 2 else [0, 3], shift=i, noise=2)
            for i in range(4)
        ]
        _, local = retention.summarize(data)
        end = local.query("band == 'beta'").iloc[-1]
        self.assertAlmostEqual(end.h4, 6.5)
        self.assertAlmostEqual(end.h4_axis, 9)
        self.assertAlmostEqual(end.drift, 1)
        self.assertAlmostEqual(end.dispersion, 4)
        self.assertAlmostEqual(end.change, 0)

    def test_participant_weighting_exclusions_and_support(self):
        visits = []
        for person in range(4):
            for i in range(4 + person):
                v = visit(person, i, [1 + (i >= 2) * person, 0])
                v.qc["reported"] = person == 3
                visits.append(v)
        data = retention.summarize(visits)[0]["retention"]
        rows = data.query("band == 'beta' and contrast == 'h4'").set_index("sample")
        self.assertAlmostEqual(rows.loc["all", "estimate"], (0 + 1 + 4 + 9) / 8)
        self.assertAlmostEqual(rows.loc["no_report", "estimate"], (0 + 1 + 4) / 6)
        self.assertEqual(rows.loc["all", "visits"], 10)
        self.assertEqual(rows.loc["all", "n"], 4)
        self.assertEqual(rows.loc["all", "family_size"], 4)
        self.assertTrue(rows.p_holm.ge(rows.p).all())
        short = retention.summarize([visit(i, 1, [1, 0]) for i in range(3)])[0]
        empty = short["retention"].query("contrast == 'h4'")
        self.assertTrue(empty.n.eq(0).all() and empty.estimate.isna().all())

    def test_parity_sensitivity_keeps_same_four_dates(self):
        visits = []
        for person in range(3):
            for day in range(7):
                v = visit(person, day, [0, 0])
                parity = np.arange(len(v.y)) % 2
                if day == 4:
                    parity[v.early] = v.y[v.early]
                v.cells = 2 * v.y + parity
                if day >= 2:
                    v.x["beta"] = (
                        (1 - 2 * parity[:, None]) * np.ones((1, 2)) * np.log(10) / 10
                    )
                visits.append(v)
        tables, local = retention.summarize(visits)
        rows = (
            tables["retention"]
            .query("band == 'beta' and contrast == 'h4'")
            .set_index("sample")
        )
        self.assertEqual(rows.at["all", "visits"], 12)
        for sample in ("order_matched", "order_balanced"):
            self.assertEqual(rows.at[sample, "visits"], 6)
        self.assertAlmostEqual(rows.at["order_matched", "estimate"], 4 / 9)
        self.assertAlmostEqual(rows.at["order_balanced", "estimate"], 0)
        valid = local.query("person == 0 and band == 'beta'").dropna(
            subset=["order_balanced"]
        )
        self.assertEqual(valid.day.tolist(), [3, 6])

    def test_scores_shift_only_within_person(self):
        visits = [visit(p, i, [i, 1]) for p in (1, 2) for i in range(3)]
        matrix = pd.DataFrame(
            {"power": [51, 52, 53, 61, 62, 63]},
            index=pd.MultiIndex.from_product(
                [[1, 2], range(3)], names=["person", "day"]
            ),
        )
        _, local = retention.summarize(visits, matrix.iloc[::-1])
        np.testing.assert_allclose(
            local.query("band == 'beta'").next_power, [52, 53, np.nan, 62, 63, np.nan]
        )

    def test_fixed_axis_with_noise(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(4, 20000, 5))
        x[:, :, 0] += np.array([1, 2, 3, 4])[:, None]
        fixed = retention._axis_control(*x)
        self.assertLess(abs(fixed.mean()), 4 * fixed.std() / np.sqrt(len(fixed)))

    def test_reject_overlap_duplicate_dates_and_invalid_power(self):
        v = visit(1, 0, [1, 2])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            retention.summarize([v, v])
        v.test[0] = 5
        with self.assertRaisesRegex(ValueError, "split"):
            retention.summarize([v])
        v.test[0] = 6
        with self.assertRaisesRegex(ValueError, "powers"):
            retention.summarize([v])
        v.test = v.test[:3]
        tables, local = retention.summarize([v])
        self.assertTrue(local.empty)
        self.assertTrue(tables["retention"].n.eq(0).all())
