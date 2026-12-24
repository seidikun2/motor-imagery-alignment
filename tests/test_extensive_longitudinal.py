"""Longitudinal safeguards for repeated EEG and out-of-person forecasts."""

import json
import unittest

import numpy as np

from mi_alignment.extensive.longitudinal import analyse


def find(rows, **keys):
    return next(r for r in rows if all(r[k] == v for k, v in keys.items()))


def forecast_rows(n):
    rng = np.random.default_rng(314)
    for pid in range(n):
        marker, level = rng.normal(size=2)
        for session in (1, 2):
            yield {
                "dataset": "openbmi",
                "participant": f"P{pid}",
                "session": session,
                "source": 1,
                "agreement": rng.uniform(),
                "participation_ratio": 5 + abs(marker) if session == 1 else None,
                "split_bacc": 65 + 4 * level,
                "beta_db": marker,
                "mu_db": rng.normal(),
                "beta_snr_db": rng.normal(),
                "mu_snr_db": rng.normal(),
                "bacc": 60 + 6 * marker + level if session == 2 else None,
            }


class PracticeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(714)
        rows = []
        for pid in range(18):
            level = (pid - 9) / 4
            slope = rng.normal(0, 0.2)
            for s in (1, 3, 5, 7, 9, 11):
                if pid % 2 and s == 3:
                    continue
                change, snr, early, noise = rng.normal(size=4)
                y = (
                    60
                    - 7 * level
                    + (slope + pid % 2) * s
                    + 3 * change
                    + 2 * snr
                    + early
                    + noise / 10
                )
                rows.append(
                    {
                        "dataset": "stieger",
                        "participant": f"P{pid}",
                        "session": s,
                        "source": 5,
                        "beta_db": level + change,
                        "beta_snr_db": snr,
                        "beta_clean_db": level + change if s != 3 else np.nan,
                        "distance": 3 + y / 100,
                        "right_scatter": 4 - y / 100,
                        "left_scatter": 4 + y / 100,
                        "participation_ratio": 5 + y / 10,
                        "late_cursor_pct": y,
                        "early_cursor_pct": 50 + early,
                        "group": "MBSR" if pid % 2 else "Waitlist",
                    }
                )
        cls.tables = analyse(rows[::-1])

    def test_unbalanced_mixed_slopes_keep_observed_timing(self):
        curves = self.tables["C Curves"]
        r = find(curves, outcome="late_cursor_pct", term="Session")
        self.assertEqual((r["visits"], r["n"]), (99, 18))
        self.assertGreater(r["slope_sd"], 0)
        interaction = find(curves, outcome="late_cursor_pct", term="MBSR x session")
        self.assertGreater(interaction["estimate"], 0)
        profile = find(
            self.tables["C Trajectories"], participant="P1", outcome="late_cursor_pct"
        )
        self.assertEqual(
            (profile["first"], profile["last"], profile["visits"]), (1, 11, 5)
        )
        self.assertAlmostEqual(
            profile["fitted_last"] - profile["fitted_first"], 10 * profile["slope"]
        )

    def test_separate_geometry_and_clean_marker_families(self):
        curves = self.tables["C Curves"]
        for field in (
            "distance",
            "right_scatter",
            "left_scatter",
            "participation_ratio",
        ):
            r = find(curves, term="Session", outcome=field)
            self.assertEqual(r["family"], "C Geometry / Session")
            self.assertEqual(r["family_size"], 4)
        cleaned = find(self.tables["C Associations"], analysis="Clean first half")
        self.assertTrue(cleaned["snr_adjusted"])
        self.assertEqual(cleaned["family"], "C Within / Clean first half")
        self.assertEqual(cleaned["marker"], "beta_clean_db")
        self.assertEqual(cleaned["visits"], 90)
        json.dumps(self.tables, allow_nan=False)

    def test_distinct_between_and_within_effects_and_sensitivity(self):
        rows = self.tables["C Associations"]
        base = {"marker": "beta_db", "outcome": "late_cursor_pct"}
        between = find(rows, **base, level="Between", analysis="All visits")
        self.assertLess(between["estimate"], 0)
        within = find(rows, **base, level="Within", analysis="No S5 + early PVC")
        self.assertTrue(within["group_adjusted"] and within["snr_adjusted"])
        self.assertEqual(within["visits"], 81)
        self.assertAlmostEqual(within["estimate"], 3, delta=0.1)
        self.assertLess(within["lo"], within["estimate"])
        self.assertGreaterEqual(within["p_holm"], within["p"])


class ForecastTests(unittest.TestCase):
    def test_no_held_target_or_future_covariate_in_prediction(self):
        data = list(forecast_rows(12))
        before = analyse(data)
        data[1].update(
            bacc=99, agreement=1, beta_db=1000, split_bacc=100, participation_ratio=25
        )
        after = analyse(data)
        a = find(before["C Held out"], participant="P0")
        b = find(after["C Held out"], participant="P0")
        self.assertNotEqual(a["observed"], b["observed"])
        for k in ("base", "agreement", "mu", "beta", "dimension", "all"):
            self.assertAlmostEqual(a[k], b[k])
        self.assertFalse(before["C Trajectories"])
        cv = find(before["C Prediction"], model="Beta")
        self.assertGreater(cv["gain_pp"], 0)
        self.assertIsNotNone(cv["p_holm"])
        self.assertEqual(cv["family_size"], 5)
        json.dumps(before, allow_nan=False)

    def test_all_forecasts_require_the_same_source_dimension(self):
        rows = list(forecast_rows(12))
        rows[0]["participation_ratio"] = float("inf")
        partial = analyse(rows)
        self.assertEqual(len(partial["C Held out"]), 11)
        for arm in partial["C Prediction"]:
            self.assertEqual((arm["n"], arm["missing_dimension"]), (11, 1))
        for row in rows:
            row.pop("participation_ratio")
        missing = analyse(rows)
        self.assertFalse(missing["C Held out"])
        for arm in missing["C Prediction"]:
            self.assertEqual(arm["status"], "Source participation ratio unavailable")
        json.dumps(missing, allow_nan=False)

    def test_missing_snr_is_not_imputed_and_no_profiles_for_two_visits(self):
        rows = list(forecast_rows(9))
        rows[0]["beta_snr_db"] = None
        tables = analyse(rows)
        self.assertFalse(tables["C Trajectories"])
        self.assertEqual(len(tables["C Held out"]), 8)
        for r in tables["C Prediction"]:
            self.assertEqual(r["n"], 8)
            self.assertIsNone(r["p"])
        self.assertTrue(all(not rows for rows in analyse([]).values()))

    def test_reject_duplicates_and_changing_group(self):
        a, b = list(forecast_rows(1))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            analyse([a, a])
        with self.assertRaisesRegex(ValueError, "group"):
            analyse([dict(a, group="MBSR"), dict(b, group="Waitlist")])
